"""
Shared models for the PHOTONLOCK MZI-mesh readout study.

The blueprint (PHOTONLOCK_MZI_Mesh_Readout_Notes_v2.pdf) reads a contra-DC
(CDC) PUF drop spectrum with a 4x4 MZI mesh used as a programmable splitter:

    tunable laser -> CDC drop port -> mesh (1 in, 2 out) -> 2 PDs -> integrators
    y = (O1 - O2) / (O1 + O2) = sum_i w_i x_i / sum_i x_i = w . x_hat

Temperature: stage 1 tracks the two band edges and moves the 64 readout
wavelengths with the band; stage 2 builds weight rows orthogonal to the drift
patterns learned at enrollment (plus the population mean and a row of ones).

This module holds everything the step scripts share:

- ToyPUF:     the toy spectrum described in Section 7 of the notes
- ThermalCDC: the repo's coupled-mode ContraDCPUF with a per-section thermal
              profile (gradient), per-guide dn/dT and thermal expansion
- CDCDevice:  cached physics spectra (disk + spline) for the readout engine
- find_edges, enroll_population, readout, quantize ...: the readout chain
- MeshModel, Laser: reader non-idealities (weights, laser power, wavelength)

All wavelengths in this module are in nm, temperatures in degC, powers are
relative to the launched power (CDC) or to the plateau (toy).
"""

from __future__ import annotations

import os

# Small batched 4x4 algebra: BLAS threading only adds contention (measured 4x
# slower with 4 threads). Must be set before numpy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from puf.puf_model import C_LIGHT, DN_DT, ContraDCPUF  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CACHE = OUT / "cache"
OUT.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

T0 = 20.0  # enrollment temperature, degC
SHIFT_NM_PER_K = 0.08  # nominal thermal slide of the CDC band


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class ReadoutConfig:
    """Every knob of the blueprint readout. Defaults = the notes' baseline."""

    # Readout geometry
    n_read: int = 64  # readout wavelengths per sweep
    n_rows: int = 8  # sweeps (numbers) per challenge
    n_chal: int = 6  # challenges per test (6 x 8 x 3 = 144 bits)
    n_levels: int = 8  # quantization levels per number (3 bits)
    half_step_sigma: float = 0.25  # half quantization step, units of sigma_dev
    w_max: float = 0.9
    q: int = 3  # drift patterns removed
    margin_nm: float = 0.3  # readout window beyond each band edge
    # Edge tracking (23 readings: 9 plateau + 7 per edge)
    n_plateau: int = 9
    n_edge: int = 7
    edge_step_pm: float = 40.0
    coarse_step_pm: float = 20.0
    coarse_window: tuple = (1544.0, 1560.0)
    # Noise (fractions of the plateau power unless noted)
    sigma_det: float = 0.002  # per reading per detector
    sigma_w: float = 0.002  # random weight error per step
    cal_err: float = 0.01  # repeatable weight error (rms)
    cal_known: bool = True  # reader knows the repeatable error (t = w~ . m)
    laser_pm: float = 1.0  # random laser wavelength error per step, pm
    laser_bias_pm: float = 0.0  # common laser offset during a readout, pm
    laser_rin: float = 0.0  # step-to-step relative laser power noise
    laser_ripple: float = 0.0  # laser power vs wavelength (rms), fixed shape
    laser_ripple_nm: float = 0.4  # correlation length of that profile (0.4 = fine ripple, 5 = slow tilt)
    gain_mismatch: float = 0.0  # uncorrected PD2/PD1 gain error
    table_follows_wl: bool = True  # heater table vs wavelength (Sec. 2)
    lambda_cal_nm: float = 1550.0  # wavelength of a single-wavelength table
    drift_pm: float = 0.0  # spectrum slide during one challenge (linear ramp), pm
    # Stage-1 method: "edges" = the notes' 23 readings (half-plateau crossings);
    # "centroid" = fixed point of the windowed centroid, measured ON THE MESH with
    # ramp weights while the laser sweeps (continuous integration), then the
    # multiplicative lambda scaling a uniform index change produces (stretch = c/c0).
    track_method: str = "edges"
    track_H: float = 3.0  # centroid window half width, nm: reaches past the fringe shoulders (scan: 2.0 -> 9 pm, 3.0 -> 1.4 pm rms)
    track_bin_pm: float = 20.0  # weight-update bin while sweeping
    track_iter: int = 2  # iterations per readout (starting near the last estimate)
    # Procedure switches
    tracking: bool = True  # stage 1
    nulling: bool = True  # stage 2 (drift patterns in the projector)
    differential: bool = False  # chop each row with +w and -w
    mode: str = "mesh"  # "mesh" (blueprint) or "digital" (1 PD + FPGA weights)
    smooth: tuple = (0.25, 0.5, 0.25)
    n_enroll_rep: int = 3
    enroll_temps: tuple = (20.0, 30.0, 40.0, 50.0, 60.0, 70.0)

    def noiseless(self) -> "ReadoutConfig":
        return replace(
            self, sigma_det=0.0, sigma_w=0.0, laser_pm=0.0, laser_rin=0.0,
            drift_pm=0.0, laser_bias_pm=0.0, gain_mismatch=0.0,
        )


# =============================================================================
# Toy PUF (Section 7 of the notes)
# =============================================================================


@dataclass
class ToyParams:
    width_nm: float = 3.0
    edge_nm: float = 0.07  # tanh edge scale (10-90 % in ~0.15 nm)
    ripple_rms: float = 0.08
    feature_nm: float = 0.1  # FWHM of the ripple features
    center_sigma_nm: float = 0.15  # "about +-0.3 nm" device to device
    sidelobe: float = 0.05
    # Non-rigid temperature effects (over 50 K), as in the notes
    stretch_per_K: float = 3.0e-5  # 1.00074 at +25 K
    ripple_loss_50K: float = 0.03
    tilt_50K: float = 0.02


class ToyPUF:
    """Flat band, steep edges, device ripple, side lobes, mild non-rigid drift."""

    kind = "toy"
    plateau_nominal = 1.0

    def __init__(self, device_id: int, p: ToyParams | None = None, ripple=None,
                 center=None, lobes=None):
        self.p = p or ToyParams()
        self.device_id = int(device_id)
        rng = np.random.default_rng([self.device_id, 0x70F])
        self.u = np.arange(-6.0, 6.0, 0.001)  # band-frame coordinate, nm
        sig = self.p.feature_nm / 2.355 / 0.001
        r = gaussian_filter1d(rng.normal(size=self.u.size), sig, mode="wrap")
        r /= r.std()
        self.ripple = r if ripple is None else ripple
        self.c0 = 1550.0 + rng.normal(0.0, self.p.center_sigma_nm) if center is None else center
        self.w0 = self.p.width_nm * (1.0 + 0.003 * rng.normal())
        lb = gaussian_filter1d(rng.normal(size=self.u.size), 0.05 / 0.001, mode="wrap")
        self.lobe_rand = lb / lb.std() if lobes is None else lobes

    # Variants for the tamper / clone cases (placeholders, like the notes)
    def variant(self, kind: str, rng: np.random.Generator) -> "ToyPUF":
        sig = self.p.feature_nm / 2.355 / 0.001
        fresh = gaussian_filter1d(rng.normal(size=self.u.size), sig, mode="wrap")
        fresh /= fresh.std()
        r = self.ripple
        if kind == "slide":  # whole spectrum slid by 0.3 nm, nothing else
            return ToyPUF(self.device_id, self.p, r, self.c0 + 0.3, self.lobe_rand)
        if kind == "heat":  # mild global change
            nr = 0.93 * r + np.sqrt(1 - 0.93**2) * fresh
        elif kind == "overlay":  # stronger global change
            nr = 0.80 * r + np.sqrt(1 - 0.80**2) * fresh
        elif kind == "scratch":  # local destruction of 40 % of the band
            nr = r.copy()
            lo = rng.uniform(-1.5, 0.3)
            m = (self.u > lo) & (self.u < lo + 1.2)
            nr[m] = fresh[m]
        elif kind == "clone":  # close copy, ripple 65 % the same
            nr = 0.65 * r + np.sqrt(1 - 0.65**2) * fresh
        else:
            raise ValueError(kind)
        out = ToyPUF(self.device_id, self.p, nr, self.c0, self.lobe_rand)
        out.w0 = self.w0
        return out

    def center(self, T: float) -> float:
        return self.c0 + SHIFT_NM_PER_K * (T - T0)

    def power(self, wl_nm, T: float) -> np.ndarray:
        p = self.p
        dT = T - T0
        s = 1.0 + p.stretch_per_K * dT
        u = (np.asarray(wl_nm, dtype=float) - self.center(T)) / s
        hw = self.w0 / 2.0
        env = 0.5 * (np.tanh((u + hw) / p.edge_nm) - np.tanh((u - hw) / p.edge_nm))
        a = 1.0 - p.ripple_loss_50K * dT / 50.0
        tilt = p.tilt_50K * dT / 50.0
        rip = np.interp(u, self.u, self.ripple)
        lob = np.interp(u, self.u, self.lobe_rand)
        d = np.clip(np.abs(u) - hw, 0.0, None)
        lobes = p.sidelobe * (1 - env) * np.exp(-d / 0.5) * (0.6 + 0.4 * np.cos(2 * np.pi * d / 0.35)) * (1 + 0.3 * lob)
        body = env * (1.0 + p.ripple_rms * a * rip) * (1.0 + tilt * u / hw)
        return np.clip(body + lobes, 0.0, None)


# =============================================================================
# Physics contra-DC (repo CMT model + thermal extensions)
# =============================================================================

# Baseline geometry: the repo's L = 2 mm readout device with the coupling
# lowered so that the drop band is ~3 nm wide, as in the notes.
CDC_CFGS: dict[str, dict] = {
    "base": dict(L=2e-3, n_sect=400, kappa_mult=0.3),
}
EXPANSION_PER_K = 2.6e-6  # silicon linear thermal expansion (grating period)


def batched_expm(A: np.ndarray, order: int = 10) -> np.ndarray:
    """exp(A) for a stack of small matrices: Taylor + scaling and squaring.

    5x faster than scipy.linalg.expm on (n_wl, n_sect, 4, 4) stacks; max
    deviation ~5e-13 on the CDC section matrices (checked against the repo).
    """
    nrm = np.abs(A).sum(-1).max()
    s = max(0, int(np.ceil(np.log2(max(nrm, 1e-300) / 0.5))))
    B = A / (2.0**s)
    E = np.eye(A.shape[-1], dtype=complex) + B
    T = B.copy()
    for k in range(2, order + 1):
        T = T @ B / k
        E = E + T
    for _ in range(s):
        E = E @ E
    return E


class ThermalCDC(ContraDCPUF):
    """ContraDCPUF with a per-section temperature profile.

    temperature_offset_K is the mean offset from T0. grad_K is the end-to-end
    temperature difference along the grating (linear). dndt_ratio2 lets the
    two guides have different thermo-optic response; expansion scales the
    grating period. reverse=True launches from the other end of the grating.
    """

    _BATCH_BYTES = 12 << 20  # keep workers small: the host may be shared

    def __init__(self, *a, grad_K: float = 0.0, dndt_ratio2: float = 1.0,
                 expansion: float = EXPANSION_PER_K, reverse: bool = False,
                 hot_spot=None, **kw):
        super().__init__(*a, **kw)
        if not self.use_legacy_4x4:
            raise ValueError("ThermalCDC supports the single-mode 4x4 path only")
        self.grad_K = float(grad_K)
        self.dndt_ratio2 = float(dndt_ratio2)
        self.expansion = float(expansion)
        self.hot_spot = hot_spot  # optional (center_frac, width_frac, dK)
        if reverse:
            for name in ("dn1", "dn2", "dkappa", "dLambda", "k12_arr", "lam_arr"):
                setattr(self, name, getattr(self, name)[::-1].copy())

    def section_dT(self) -> np.ndarray:
        zn = self._z / self.L - 0.5
        dT = self.temperature_offset_K + self.grad_K * zn
        if self.hot_spot is not None:
            c, w, k = self.hot_spot
            dT = dT + k * np.exp(-0.5 * ((self._z / self.L - c) / w) ** 2)
        return dT

    def _section_matrices(self, wl: np.ndarray, dn_th) -> np.ndarray:  # noqa: ARG002
        w = wl[:, None]
        dT = self.section_dT()[None, :]
        n1 = (self.n1_0 - (self.ng1 - self.n1_0) / self.wl0 * (w - self.wl0)
              + DN_DT * dT + self.dn1[None, :])
        n2 = (self.n2_0 - (self.ng2 - self.n2_0) / self.wl0 * (w - self.wl0)
              + DN_DT * self.dndt_ratio2 * dT + self.dn2[None, :])
        lam = self.lam_arr[None, :] * (1.0 + self.expansion * dT)
        pL = np.pi / lam
        d1 = 2.0 * np.pi * n1 / w - pL
        d2 = 2.0 * np.pi * n2 / w - pL
        k12 = np.broadcast_to(self.k12_arr[None, :], d1.shape)
        alpha = self._alpha()
        S = np.zeros(d1.shape + (4, 4), dtype=complex)
        S[..., 0, 0] = 1j * d1 - alpha
        S[..., 0, 2] = 1j * self.kappa11
        S[..., 0, 3] = 1j * k12
        S[..., 1, 1] = 1j * d2 - alpha
        S[..., 1, 2] = 1j * k12
        S[..., 1, 3] = 1j * self.kappa22
        S[..., 2, 0] = -1j * self.kappa11
        S[..., 2, 1] = -1j * k12
        S[..., 2, 2] = -1j * d1 + alpha
        S[..., 3, 0] = -1j * k12
        S[..., 3, 1] = -1j * self.kappa22
        S[..., 3, 3] = -1j * d2 + alpha
        return batched_expm(S * self.dz)


def _cdc_key(cfg: str, dev: int, T: float, variant: dict | None) -> str:
    v = "" if not variant else "_" + "_".join(f"{k}{variant[k]}" for k in sorted(variant))
    return f"cdc_{cfg}_d{dev}_T{T:.2f}{v}".replace(".", "p").replace("-", "m")


def _cdc_job(args):
    cfg, dev, T, variant, window, step_pm = args
    path = CACHE / (_cdc_key(cfg, dev, T, variant) + ".npz")
    if path.exists():
        return str(path)
    kw = dict(CDC_CFGS[cfg]) if isinstance(cfg, str) and cfg in CDC_CFGS else dict(cfg_from_name(cfg))
    var = dict(variant or {})
    puf = ThermalCDC(device_id=dev, temperature_offset_K=T - T0, **kw, **var)
    if window is None:  # band (~3 nm) + readout margin + edge scans, around the slid band
        c = 1550.3 + SHIFT_NM_PER_K * (T - T0)
        window = (c - 4.5, c + 4.5)  # whole band incl. fringe shoulders (+-3 truncated them)
    wl = np.arange(window[0], window[1], step_pm * 1e-3)
    ports = puf._transfer_spectrum(wl * 1e-9, return_ports=True)
    np.savez_compressed(path, wl=wl, B2=ports["B2_0"], F1=ports["F1_L"],
                        B1=ports["B1_0"], F2=ports["F2_L"])
    return str(path)


def cfg_from_name(name: str) -> dict:
    """Parse ad-hoc configs like 'L2.0_k0.30_s1.0' (mm, kappa_mult, disorder x)."""
    parts = dict((p[0], float(p[1:])) for p in name.split("_"))
    s = parts.get("s", 1.0)
    pf = parts.get("p", s)  # period-disorder scale (lithographic period: often much smaller)
    return dict(L=parts["L"] * 1e-3, n_sect=int(round(parts["L"] * 200)),
                kappa_mult=parts["k"], sigma_dn=2e-3 * s,
                sigma_kappa_rel=0.05 * s, sigma_dLambda=0.5e-9 * pf)


def ensure_cdc(jobs: list[tuple], nproc: int | None = None, log=print) -> None:
    """jobs: (cfg, dev, T, variant, window, step_pm). Computes missing spectra."""
    todo = [j for j in jobs if not (CACHE / (_cdc_key(j[0], j[1], j[2], j[3]) + ".npz")).exists()]
    if not todo:
        return
    nproc = nproc or int(os.environ.get("PL_NPROC", "2"))
    log(f"  computing {len(todo)} CMT spectra on {nproc} processes ...")
    with ProcessPoolExecutor(nproc) as ex:
        for i, _ in enumerate(ex.map(_cdc_job, todo, chunksize=1)):
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                log(f"    {i + 1}/{len(todo)}")


def load_cdc(cfg: str, dev: int, T: float, variant: dict | None = None) -> dict:
    d = np.load(CACHE / (_cdc_key(cfg, dev, T, variant) + ".npz"))
    return {k: d[k] for k in d.files}


class CDCDevice:
    """Physics device for the readout engine: cached spectra per temperature.

    port: 'drop' (|B2|^2, the blueprint) or 'thru' (|F1|^2).
    """

    kind = "cdc"
    plateau_nominal = 1.0

    def __init__(self, cfg: str, dev: int, temps, variant: dict | None = None,
                 port: str = "drop"):
        self.cfg, self.device_id, self.variant, self.port = cfg, dev, variant, port
        self._spl = {}
        self._rng = {}
        for T in temps:
            d = load_cdc(cfg, dev, float(T), variant)
            p = np.abs(d["B2"] if port == "drop" else d["F1"]) ** 2
            self._spl[round(float(T), 3)] = CubicSpline(d["wl"], p)
            self._rng[round(float(T), 3)] = (d["wl"][0], d["wl"][-1])

    def power(self, wl_nm, T: float) -> np.ndarray:
        key = round(float(T), 3)
        s = self._spl[key]
        lo, hi = self._rng[key]
        wl = np.asarray(wl_nm, dtype=float)
        out = s(np.clip(wl, lo, hi))
        if self.port == "drop":
            out = np.where((wl < lo) | (wl > hi), 0.0, out)
        return np.clip(out, 0.0, None)


# =============================================================================
# Reader non-idealities
# =============================================================================


class MeshModel:
    """What the last MZI really applies: w~ = w + e(w, lambda) + noise.

    e is repeatable (calibration residue). With table_follows_wl=False the
    heater phase is set from a single-wavelength table: theta scales as 1/lambda.
    """

    def __init__(self, cfg: ReadoutConfig, seed: int = 0):
        self.cfg = cfg
        rng = np.random.default_rng([seed, 0x3E5])
        self.k = np.array([1.0, 2.0, 3.0])
        self.amp = rng.normal(size=3)
        self.ph = rng.uniform(0, 2 * np.pi, size=3)
        self.lam_ph = rng.uniform(0, 2 * np.pi)
        ww = np.linspace(-1, 1, 2001)[:, None]
        base = (self.amp * np.sin(self.k * np.pi * ww + self.ph)).sum(-1)
        self.norm = 1.0 / base.std()

    def repeatable(self, W, lam, cfg=None) -> np.ndarray:
        cfg = cfg or self.cfg
        W = np.asarray(W, dtype=float)
        base = (self.amp * np.sin(self.k * np.pi * W[..., None] + self.ph)).sum(-1)
        mod = 1.0 + 0.3 * np.sin(2 * np.pi * np.asarray(lam) / 3.0 + self.lam_ph)
        return cfg.cal_err * self.norm * base * mod

    def actual(self, W, lam, rng, cfg=None) -> np.ndarray:
        c = cfg or self.cfg
        w = np.asarray(W, dtype=float)
        if not c.table_follows_wl:
            th = np.arccos(np.clip(w, -1, 1))
            w = np.cos(th * c.lambda_cal_nm / np.asarray(lam))
        w = w + self.repeatable(W, lam, c)
        if c.sigma_w:
            w = w + c.sigma_w * rng.normal(size=w.shape)
        return np.clip(w, -1.0, 1.0)

    def known(self, W, lam, cfg=None) -> np.ndarray:
        """The reader's belief about the applied weights (for t = w~ . m)."""
        c = cfg or self.cfg
        if not c.cal_known:
            return np.asarray(W, dtype=float)
        return np.asarray(W, dtype=float) + self.repeatable(W, lam, c)


class Laser:
    """Laser power profile vs wavelength (fixed per laser unit) and RIN."""

    def __init__(self, cfg: ReadoutConfig, seed: int = 0):
        self.cfg = cfg
        rng = np.random.default_rng([seed, 0x1A5E])
        self.grid = np.arange(1530.0, 1575.0, 0.005)
        r = gaussian_filter1d(rng.normal(size=self.grid.size), cfg.laser_ripple_nm / 0.005)
        self.shape = r / r.std()

    def power(self, lam, rng, cfg=None) -> np.ndarray:
        c = cfg or self.cfg
        p = 1.0 + c.laser_ripple * np.interp(lam, self.grid, self.shape)
        if c.laser_rin:
            p = p * (1.0 + c.laser_rin * rng.normal(size=np.shape(lam)))
        return p


# =============================================================================
# Band-edge tracking (stage 1)
# =============================================================================


def _crossing(lam: np.ndarray, p: np.ndarray, h: float, rising: bool) -> float | None:
    """Half-level crossing from a short scan: interpolate the bracketing pair.

    (A 4-point line fit or a cubic over the 7 readings was tested in step 1:
    their curvature bias is 2.5-4.9 pm rms; the bracketing pair gives 0.6.)"""
    sgn = 1.0 if rising else -1.0
    s = sgn * (p - h)
    idx = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    if idx.size == 0:
        return None
    j = idx[0] if rising else idx[-1]
    p0, p1 = p[j], p[j + 1]
    if p1 == p0:
        return None
    return float(lam[j] + (h - p0) * (lam[j + 1] - lam[j]) / (p1 - p0))


def coarse_edges(dev, T, cfg: ReadoutConfig, rng) -> tuple[float, float]:
    lam = np.arange(cfg.coarse_window[0], cfg.coarse_window[1], cfg.coarse_step_pm * 1e-3)
    p = dev.power(lam + cfg.laser_pm * 1e-3 * rng.normal(size=lam.size), T)
    p = p + cfg.sigma_det * np.sqrt(2) * rng.normal(size=lam.size)
    h = 0.5 * np.percentile(p, 99)
    above = p > h
    # longest contiguous run above half level = the stop band
    d = np.diff(np.r_[0, above.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = np.argmax(ends - starts)
    return float(lam[starts[k]]), float(lam[ends[k] - 1])


def centroid_track(dev, T, cfg: ReadoutConfig, rng, g: float, n_iter: int, mesh=None, laser=None) -> float:
    """Windowed-centroid fixed point: c = centroid of P over [c-H, c+H].

    Shift-equivariant for any spectrum shape (no clean edge needed). One
    iteration = one sweep of 2H with ramp weights u = (lam - g)/H on the mesh;
    the integrators give y = sum u x / sum x and g <- g + H y. The sweep sees
    the same reader errors as the readout: laser power profile and RIN, random
    weight error, detector-gain mismatch, and (if the reader does not know it)
    the repeatable weight error. A known repeatable error is pre-compensated in
    the heater table. With cfg.differential the ramp is chopped (+u, -u).
    """
    nb = int(round(2 * cfg.track_H / (cfg.track_bin_pm * 1e-3)))
    sub = 8  # dense samples per bin: the sweep is continuous, not point-sampled
    signs = (1.0, -1.0) if cfg.differential else (1.0,)
    for _ in range(n_iter):
        # A uniform index change scales the spectrum about lambda = 0, so the window
        # scales with its center: the fixed point is then exactly equivariant.
        H = cfg.track_H * g / 1550.3
        edges = g - H + (2 * H / nb) * np.arange(nb + 1)
        lam = (edges[:-1, None] + (2 * H / nb) * (np.arange(sub) + 0.5) / sub)
        lb = 0.5 * (edges[:-1] + edges[1:])
        u = (lb - g) / H
        ys = []
        for sgn in signs:
            dl = 1e-3 * (cfg.laser_bias_pm + cfg.laser_pm * rng.normal(size=(nb, 1)))
            xb = dev.power(lam + dl, T).mean(1)
            if laser is not None:
                xb = xb * laser.power(lb, rng, cfg)
            uu = sgn * u
            if cfg.sigma_w:
                uu = uu + cfg.sigma_w * rng.normal(size=nb)
            if mesh is not None and not cfg.cal_known:
                uu = uu + mesh.repeatable(sgn * u, lb, cfg)
            a, b = (1 + uu) / 2, (1 - uu) / 2
            sd = cfg.sigma_det * np.sqrt(nb)
            O1 = (a * xb).sum() + sd * rng.normal()
            O2 = ((b * xb).sum() + sd * rng.normal()) * (1.0 + cfg.gain_mismatch)
            ys.append(sgn * (O1 - O2) / (O1 + O2))
        g = g + H * float(np.mean(ys))
    return float(g)


def find_edges(dev, T, cfg: ReadoutConfig, rng, guess=None, mesh=None, laser=None) -> tuple[float, float, float]:
    """Stage-1 measurement. 'edges': the notes' 23 readings (9 plateau + 7 per
    edge). 'centroid': see centroid_track; returns c -+ 1.5 nm as pseudo-edges."""
    if guess is None:
        guess = coarse_edges(dev, T, cfg, rng)
    if cfg.track_method == "centroid":
        g = 0.5 * (guess[0] + guess[1])
        # power-up lock from the coarse sweep (noisy, not timed); a running node
        # starts from its last lock instead
        g = centroid_track(dev, T, cfg, rng, g, 6, mesh, laser)
        c = centroid_track(dev, T, cfg, rng, g, cfg.track_iter, mesh, laser)
        return c - 1.5, c + 1.5, float("nan")
    gL, gR = guess
    noise_pd = cfg.sigma_det * np.sqrt(2)  # sum of the two detectors

    def meas(lam):
        lam = np.asarray(lam, dtype=float)
        lam_true = lam + 1e-3 * (cfg.laser_bias_pm + cfg.laser_pm * rng.normal(size=lam.shape))
        p = dev.power(lam_true, T)
        if laser is not None:
            p = p * laser.power(lam, rng, cfg)
        return p + noise_pd * rng.normal(size=lam.shape)

    lp = np.linspace(gL + 0.2 * (gR - gL), gR - 0.2 * (gR - gL), cfg.n_plateau)
    plat = float(np.mean(meas(lp)))
    h = 0.5 * plat
    off = (np.arange(cfg.n_edge) - (cfg.n_edge - 1) / 2) * cfg.edge_step_pm * 1e-3
    out = []
    for g, rising in ((gL, True), (gR, False)):
        lam = g + off
        e = _crossing(lam, meas(lam), h, rising)
        out.append(g if e is None else e)
    return out[0], out[1], plat


# =============================================================================
# Enrollment, weights, readout
# =============================================================================


@dataclass
class Record:
    """What is stored for one device (none of it is the key)."""

    device_id: int
    eL0: float
    eR0: float
    pos: np.ndarray  # readout positions relative to the band center (nm)
    Xenr: dict  # T -> normalized spectrum at the tracked positions
    Q: np.ndarray | None = None  # N x (q+2) orthonormal "ignore" basis
    W: np.ndarray | None = None  # (n_chal, n_rows, N) weights (rebuilt from nonce)
    offsets: np.ndarray | None = None  # (n_chal, n_rows)
    y_enr: np.ndarray | None = None
    drift_s: np.ndarray | None = None  # singular values of the drift matrix

    @property
    def c0(self):
        return 0.5 * (self.eL0 + self.eR0)

    @property
    def w0(self):
        return self.eR0 - self.eL0


def fine_edges(dev, T, cfg: ReadoutConfig, rng, step_pm: float = 2.0) -> tuple[float, float]:
    """Enrollment: fine sweep across the band, half-plateau crossings."""
    gL, gR = coarse_edges(dev, T, cfg, rng)
    lam = np.arange(gL - 0.5, gR + 0.5, step_pm * 1e-3)
    p = dev.power(lam, T) + cfg.sigma_det * rng.normal(size=lam.size)
    core = (lam > gL + 0.2 * (gR - gL)) & (lam < gR - 0.2 * (gR - gL))
    h = 0.5 * p[core].mean()
    mid = lam.size // 2
    eL = _crossing(lam[: mid], p[: mid], h, True)
    eR = _crossing(lam[mid:], p[mid:], h, False)
    return (eL if eL is not None else gL), (eR if eR is not None else gR)


def tracked_positions(rec: Record, eL: float, eR: float, cfg: ReadoutConfig | None = None) -> np.ndarray:
    c = 0.5 * (eL + eR)
    if cfg is not None and cfg.track_method == "centroid":
        return c + rec.pos * (c / rec.c0)  # uniform index change scales all wavelengths
    s = (eR - eL) / rec.w0
    return c + rec.pos * s


def enroll_spectra(dev, cfg: ReadoutConfig, rng, temps=None, mesh=None, laser=None) -> Record:
    """Steps 1-3 of enrollment: reference edges, positions, spectra vs T.

    The raw spectra are read with the node's own laser (its power profile is
    included); the lab's digitized reading is the plain sum of both detectors."""
    temps = cfg.enroll_temps if temps is None else temps
    if cfg.track_method == "centroid":
        eL0, eR0 = np.mean([find_edges(dev, T0, cfg, rng, mesh=mesh, laser=laser)[:2]
                            for _ in range(cfg.n_enroll_rep)], axis=0)
    else:
        eL0, eR0 = np.mean([fine_edges(dev, T0, cfg, rng) for _ in range(cfg.n_enroll_rep)], axis=0)
    c0 = 0.5 * (eL0 + eR0)
    pos = np.linspace(eL0 - cfg.margin_nm, eR0 + cfg.margin_nm, cfg.n_read) - c0
    rec = Record(dev.device_id, float(eL0), float(eR0), pos, {})
    for T in temps:
        xs = []
        for _ in range(cfg.n_enroll_rep):
            if cfg.tracking:
                eL, eR, _ = find_edges(dev, T, cfg, rng, mesh=mesh, laser=laser)
                lam = tracked_positions(rec, eL, eR, cfg)
            else:
                lam = c0 + pos
            lam_t = lam + 1e-3 * cfg.laser_pm * rng.normal(size=lam.size)
            x = dev.power(lam_t, T)
            if laser is not None:
                x = x * laser.power(lam, rng, cfg)
            x = x + cfg.sigma_det * rng.normal(size=lam.size)
            xs.append(x / x.sum())
        rec.Xenr[float(T)] = np.mean(xs, axis=0)
    return rec


def build_projector(rec: Record, m: np.ndarray, q: int, nulling: bool = True) -> None:
    temps = sorted(rec.Xenr)
    X = np.array([rec.Xenr[T] for T in temps])
    rows = []
    if nulling and q > 0 and len(temps) > 1:
        D = X[1:] - X[0]
        _, s, Vt = np.linalg.svd(D, full_matrices=False)
        rec.drift_s = s
        rows.append(Vt[:q])
    rows += [m[None, :], np.ones((1, X.shape[1]))]
    C = np.vstack(rows)
    rec.Q = np.linalg.qr(C.T)[0]


def nonce_rows(rec: Record, cfg: ReadoutConfig, nonce: int) -> np.ndarray:
    N = cfg.n_read
    G = np.random.default_rng([nonce, 0xC4A1]).normal(size=(cfg.n_rows, N))
    if cfg.smooth:
        k = np.asarray(cfg.smooth)
        G = np.array([np.convolve(g, k, mode="same") for g in G])
    U = G - (G @ rec.Q) @ rec.Q.T
    return cfg.w_max * U / np.abs(U).max(axis=1, keepdims=True)


def build_weights(rec: Record, cfg: ReadoutConfig, nonces) -> None:
    rec.W = np.array([nonce_rows(rec, cfg, n) for n in nonces])


def readout(dev, T, rec: Record, cfg: ReadoutConfig, mesh: MeshModel, laser: Laser,
            rng, m: np.ndarray | None = None, W=None, return_lam=False):
    """One challenge set at temperature T. Returns y with shape W.shape[:-1]."""
    W = rec.W if W is None else W
    shp = W.shape[:-1]
    Wf = W.reshape(-1, W.shape[-1])
    R, N = Wf.shape
    if cfg.tracking:
        eL, eR, _ = find_edges(dev, T, cfg, rng, mesh=mesh, laser=laser)
        lam = tracked_positions(rec, eL, eR, cfg)
    else:
        lam = rec.c0 + rec.pos
    signs = (1.0, -1.0) if (cfg.differential and cfg.mode == "mesh") else (1.0,)
    ys = []
    for sgn in signs:
        Ws = sgn * Wf
        # Spectrum slide during the challenge (ramp over all steps) + laser error
        k = np.arange(R * N).reshape(R, N) / (R * N)
        # (a band that slid by +d is seen at lam as the enrolled band at lam - d)
        dl = 1e-3 * (-cfg.drift_pm * k + cfg.laser_bias_pm + cfg.laser_pm * rng.normal(size=(R, N)))
        x = dev.power(lam[None, :] + dl, T)
        p = laser.power(np.broadcast_to(lam, (R, N)), rng, cfg)
        xp = x * p
        if cfg.mode == "digital":
            xm = xp + cfg.sigma_det * rng.normal(size=xp.shape)
            y = (Ws * xm).sum(1) / xm.sum(1)
        else:
            wt = mesh.actual(Ws, lam[None, :], rng, cfg)
            a, b = (1 + wt) / 2, (1 - wt) / 2
            sd = cfg.sigma_det * np.sqrt(N)
            O1 = (a * xp).sum(1) + sd * rng.normal(size=R)
            O2 = ((b * xp).sum(1) + sd * rng.normal(size=R)) * (1.0 + cfg.gain_mismatch)
            y = (O1 - O2) / (O1 + O2)
            if m is not None:
                y = y - mesh.known(Ws, lam[None, :], cfg) @ m
        ys.append(sgn * y)
    y = np.mean(ys, axis=0).reshape(shp)
    return (y, lam) if return_lam else y


# =============================================================================
# Quantization
# =============================================================================


def gray_bits(levels: np.ndarray, nbits: int = 3) -> np.ndarray:
    g = levels ^ (levels >> 1)
    return ((g[..., None] >> np.arange(nbits)[::-1]) & 1).astype(np.uint8)


def quantize(y, offsets, delta, n_levels=8) -> np.ndarray:
    lv = np.floor((np.asarray(y) - offsets) / delta).astype(np.int64) % n_levels
    return gray_bits(lv, int(np.log2(n_levels))).reshape(*np.shape(y)[:-1], -1)


def center_offsets(y_enr: np.ndarray, delta: float) -> np.ndarray:
    return y_enr - delta * (np.floor(y_enr / delta) + 0.5)


def frac_hd(a, b) -> float:
    return float(np.mean(np.asarray(a) != np.asarray(b)))


# =============================================================================
# Population enrollment driver
# =============================================================================


@dataclass
class Population:
    devices: list
    records: list
    m: np.ndarray
    sigma_dev: float
    delta: float
    cfg: ReadoutConfig
    mesh: MeshModel
    laser: Laser
    nonces: tuple = tuple(range(1, 7))
    extras: dict = field(default_factory=dict)


def enroll_population(devices, cfg: ReadoutConfig, seed: int = 0, mesh=None, laser=None,
                      nonces=None, offsets=True) -> Population:
    rng = np.random.default_rng([seed, 0xE11])
    mesh = mesh or MeshModel(cfg, seed)
    laser = laser or Laser(cfg, seed)
    nonces = tuple(range(1, cfg.n_chal + 1)) if nonces is None else tuple(nonces)
    recs = [enroll_spectra(d, cfg, rng, mesh=mesh, laser=laser) for d in devices]
    m = np.mean([r.Xenr[T0] for r in recs], axis=0)
    for r in recs:
        build_projector(r, m, cfg.q, cfg.nulling)
        build_weights(r, cfg, nonces)
    # sigma_dev: spread of y over the population for each record's weights
    X0 = np.array([r.Xenr[T0] for r in recs])
    sd = [np.std(X0 @ r.W.reshape(-1, cfg.n_read).T, axis=0) for r in recs]
    sigma_dev = float(np.median(np.concatenate(sd)))
    delta = 2 * cfg.half_step_sigma * sigma_dev
    pop = Population(devices, recs, m, sigma_dev, delta, cfg, mesh, laser, nonces)
    if offsets:
        for d, r in zip(devices, recs):
            ys = [readout(d, T0, r, cfg, mesh, laser, rng, m) for _ in range(cfg.n_enroll_rep)]
            r.y_enr = np.mean(ys, axis=0)
            r.offsets = center_offsets(r.y_enr, delta)
    return pop


def bits_of(pop: Population, rec: Record, y) -> np.ndarray:
    return quantize(y, rec.offsets, pop.delta, pop.cfg.n_levels).ravel()


# =============================================================================
# Plot style (shared)
# =============================================================================

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
C1, C2, C3, C4, C5, C6 = "#2a78d6", "#eb6834", "#2e9e5b", "#8a55c9", "#c43d3d", "#b08a1e"


def style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 140, "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })


class Log:
    """Print and keep a copy for out/<step>_log.txt."""

    def __init__(self, name: str):
        self.path = OUT / f"{name}_log.txt"
        self.lines: list[str] = []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n")
