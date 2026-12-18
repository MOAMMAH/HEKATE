"""
Pre-link-training key generation: slow MRM probe -> contra-DC -> MZI mesh.

Idea
----
Before link training there is no CDR lock and no equalizer, but the MRMs can
already be driven slowly (kHz to MHz). That is enough to probe the contra-DC
PUF with lock-in detection and derive a session key, so the link that is then
trained can be authenticated from its first frame.

Physics consequence that shapes the design
------------------------------------------
At a 1 MHz chip rate the symbol is 1 us. The readout grating rings for about
tau_max = 48 ps. T / tau_max ~ 2e4, so the grating is fully settled in every
chip: the received power is exactly P_i(t) * T_i, a static gain per carrier.
The MRM bit pattern therefore carries *no* challenge information here (that
needs T ~ tau_max, see Docs/state_briefing.md). In this regime the MRM codes
are a measurement tool: orthogonal Walsh codes let one photodiode per mesh
output separate all WDM carriers by correlation, with no demux.

Challenge diversity comes from slow knobs instead:

- the mesh phase settings (6 MZIs x 2 shifters for a 4 x 4 Clements mesh)
- a heater setpoint on the contra-DC (dn/dT moves the spectrum ~10 GHz/K)

Optical chain at the authenticating node (per carrier lambda_i)
---------------------------------------------------------------
    MRM_i (Walsh code) -> mux -> tap -> contra-DC -> ports [drop B2, thru F1, cross F2]
                                  \\-> reference arm -----------------------------\\
    [ref, B2, F1, F2] -> 4x4 Clements mesh (theta, phi from nonce) -> 4 PDs -> lock-in

The mesh interferes the contra-DC port fields with each other and with a
reference tap. Square-law detection of a single port only sees |r|^2; the
interference makes output powers depend on the relative *phases* of the ports,
which the existing readout chain throws away. The mesh's own fabrication
disorder (coupler errors, uncalibrated phase offsets) is a second secret, so a
clone needs both layers.

What this script does
---------------------
1. Checks the quasi-static claim against the existing time-domain path
   (Modulator -> send_to_puf.send_challenge) at the slowest rate the FFT
   grid can hold (1 GBd).
2. Builds a population of nodes (contra-DC + mesh, independent disorder),
   derives the mesh challenge from a nonce, simulates the Walsh lock-in readout,
   and turns output-power comparisons into response bits.
3. Reports inter-device, inter-challenge, partial-clone, and intra-device
   (noise, temperature, laser drift) Hamming distances.
4. Runs a code-offset fuzzy extractor (dark-bit mask + repetition code,
   a placeholder for BCH) and an HKDF session-key exchange with key
   confirmation.
5. Compares against the PUF-only low-rate baseline (|r|^2 lock-in over the
   heater sweep) and reports a PCA dimension of the raw responses.

Security note: the PUF + mesh is still a linear optical system with a few
dozen hidden parameters per wavelength set. It is learnable from enough raw
challenge-response pairs. Raw responses must stay inside the node; only
HKDF outputs leave it. The mesh enlarges the challenge space and adds a
second disorder source. It does not make the system model-resistant.

Assumed numbers (not PDK / not measured): received power per carrier, TIA
noise density, heater phase noise, mesh disorder sigmas, reference tap ratio.
They are collected in SystemConfig.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import hadamard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modulator.modulator_model import C_LIGHT, Modulator, WDMGrid  # noqa: E402
from modulator.send_to_puf import send_challenge  # noqa: E402
from prelink.mzi_mesh import ClementsMesh  # noqa: E402
from puf.puf_model import ContraDCPUF, SimGrid  # noqa: E402

Q_E = 1.602176634e-19

# Readout geometry from modulator/send_to_puf.py (2 mm, band-edge period).
_L_PUF = 2.0e-3
_LAMBDA0_EDGE = 312.5e-9


@dataclass
class SystemConfig:
    """System parameters. Values marked (assumed) are placeholders."""

    # Pre-link probe
    chip_rate: float = 1e6  # Hz, MRM drive rate before link training
    code_len: int = 64  # Walsh code length (chips); rows 1..N used
    extinction_ratio_dB: float = 6.0  # same as Modulator default
    p_ch_rx: float = 0.1e-3  # W per carrier at the auth node (assumed: 1 mW, -10 dB)
    settle_s: float = 50e-6  # thermal phase-shifter settle per config (assumed)
    # Receiver (assumed)
    responsivity: float = 1.0  # A/W
    tia_noise_A_rtHz: float = 10e-12
    # Optical front end
    ref_tap: float = 0.2  # power fraction to the reference arm (assumed)
    balanced_ref: bool = True  # ref arm length-matched to the contra-DC path
    # Challenge space
    n_cfg: int = 256  # mesh configurations per challenge set
    heater_levels_K: tuple = tuple(np.arange(8) * 0.5)  # contra-DC heater setpoints
    dac_bits: int = 8  # phase-shifter DAC resolution
    # Per-measurement analog noise (assumed)
    sigma_phase_rad: float = 0.005  # shifter drift per measurement
    # Contra-DC discretization (dz = 1 um, under the 2 um disorder corr length)
    n_sect: int = 2000
    # Mesh disorder (assumed)
    mesh_sigma_split_rad: float = 0.03
    mesh_sigma_arm_dL: float = 2e-6
    mesh_sigma_route_dL: float = 5e-6
    mesh_disorder: bool = True

    @property
    def p_off(self) -> float:
        return 10.0 ** (-self.extinction_ratio_dB / 10.0)

    @property
    def probe_time_s(self) -> float:
        return self.n_cfg * (self.settle_s + self.code_len / self.chip_rate)


# ---------------------------------------------------------------------------
# Crypto helpers (stdlib only)
# ---------------------------------------------------------------------------


def hkdf(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """HKDF-SHA256 (RFC 5869)."""
    prk = hmac.new(salt or b"\x00" * 32, ikm, hashlib.sha256).digest()
    out, block, i = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([i]), hashlib.sha256).digest()
        out += block
        i += 1
    return out[:length]


def expand_bytes(seed: bytes, n: int) -> np.ndarray:
    """SHA-256 counter-mode byte stream, deterministic in seed."""
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out += hashlib.sha256(seed + ctr.to_bytes(4, "big")).digest()
        ctr += 1
    return np.frombuffer(bytes(out[:n]), dtype=np.uint8)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


# ---------------------------------------------------------------------------
# Challenge
# ---------------------------------------------------------------------------


@dataclass
class Challenge:
    nonce: bytes
    theta: np.ndarray  # (n_cfg, n_mzi) rad
    phi: np.ndarray  # (n_cfg, n_mzi) rad
    heater_idx: np.ndarray  # (n_cfg,) index into heater_levels_K


def make_challenge(nonce: bytes, sysc: SystemConfig, n_mzi: int) -> Challenge:
    """Nonce -> DAC codes for every shifter and a heater setpoint per config."""
    n = sysc.n_cfg
    raw = expand_bytes(b"prelink-challenge" + nonce, n * (2 * n_mzi + 1))
    raw = raw.reshape(n, 2 * n_mzi + 1).astype(float)
    step = 2 * np.pi / (1 << sysc.dac_bits)
    codes = np.floor(raw[:, : 2 * n_mzi] * (1 << sysc.dac_bits) / 256.0)
    theta = codes[:, :n_mzi] * step
    phi = codes[:, n_mzi:] * step
    heater_idx = raw[:, -1].astype(int) % len(sysc.heater_levels_K)
    return Challenge(nonce, theta, phi, heater_idx)


# ---------------------------------------------------------------------------
# Node = contra-DC + mesh
# ---------------------------------------------------------------------------


@dataclass
class Node:
    puf: ContraDCPUF
    mesh: ClementsMesh
    _port_cache: dict = field(default_factory=dict)

    def ports(self, f_abs: np.ndarray, levels_K, dT: float) -> np.ndarray:
        """Contra-DC port fields [B2, F1, F2]; shape (n_heat, n_ch, 3)."""
        key = (f_abs.tobytes(), tuple(levels_K), float(dT))
        if key in self._port_cache:
            return self._port_cache[key]
        out = np.empty((len(levels_K), f_abs.size, 3), dtype=complex)
        t0 = self.puf.temperature_offset_K
        try:
            for h, lvl in enumerate(levels_K):
                self.puf.temperature_offset_K = float(lvl) + dT
                p = self.puf.port_amplitudes(f_abs)
                out[h] = np.stack([p["B2_0"], p["F1_L"], p["F2_L"]], axis=-1)
        finally:
            self.puf.temperature_offset_K = t0
        self._port_cache[key] = out
        return out


def build_puf(device_id: int, sysc: SystemConfig) -> ContraDCPUF:
    return ContraDCPUF(
        device_id=device_id, L=_L_PUF, n_sect=sysc.n_sect, Lambda0=_LAMBDA0_EDGE
    )


def build_mesh(device_id: int, sysc: SystemConfig, f_ref: float) -> ClementsMesh:
    # Inputs: [ref, drop B2, thru F1, cross F2]. The drop port leaves on the
    # launch side of the grating, so it needs an extra ~L of routing to reach a
    # mesh at the far end. A balanced reference arm is length-matched to the
    # grating; an unbalanced one is a short bypass (2 mm mismatch).
    ref_len = _L_PUF if sysc.balanced_ref else 0.0
    routes = np.array([ref_len, _L_PUF, 0.0, 0.0])
    return ClementsMesh(
        n_ports=4,
        device_id=device_id,
        f_ref=f_ref,
        sigma_split_rad=sysc.mesh_sigma_split_rad,
        sigma_arm_dL=sysc.mesh_sigma_arm_dL,
        route_lengths=routes,
        sigma_route_dL=sysc.mesh_sigma_route_dL,
        disorder=sysc.mesh_disorder,
    )


def build_node(puf_id: int, mesh_id: int, sysc: SystemConfig, f_ref: float) -> Node:
    return Node(build_puf(puf_id, sysc), build_mesh(mesh_id, sysc, f_ref))


# ---------------------------------------------------------------------------
# Lock-in readout
# ---------------------------------------------------------------------------


def walsh_codes(n_ch: int, code_len: int) -> np.ndarray:
    """Rows 1..n_ch of a Sylvester Hadamard matrix (zero-mean, orthogonal), +/-1."""
    if code_len & (code_len - 1) or code_len <= n_ch:
        raise ValueError("code_len must be a power of two > n_channels")
    return hadamard(code_len)[1 : n_ch + 1].astype(float)


def mrm_levels(codes: np.ndarray, mod: Modulator) -> np.ndarray:
    """Walsh chips -> normalized optical power via the existing Modulator map."""
    bits = ((codes + 1) // 2).astype(int)
    return np.stack([mod._symbols_to_power(b) for b in bits])


def lockin(
    T: np.ndarray, sysc: SystemConfig, mod: Modulator, rng: np.random.Generator
) -> np.ndarray:
    """
    Simulate the chip-rate photocurrents and despread them.

    T : (n_cfg, n_ch, n_out) power transfer, carrier input -> mesh output.
    Returns the estimated T with lock-in noise, same shape.
    """
    n_ch = T.shape[1]
    w = walsh_codes(n_ch, sysc.code_len)
    lvl = mrm_levels(w, mod)  # (n_ch, L) in [1/ER, 1]
    R = sysc.responsivity
    i_sig = R * sysc.p_ch_rx * np.einsum("cik,in->ckn", T, lvl)
    bw = sysc.chip_rate
    sigma = np.sqrt((2 * Q_E * i_sig + sysc.tia_noise_A_rtHz**2) * bw)
    i_pd = i_sig + sigma * rng.standard_normal(i_sig.shape)
    gain = sysc.code_len * R * sysc.p_ch_rx * (1.0 - sysc.p_off) / 2.0
    return np.einsum("ckn,in->cik", i_pd, w) / gain


def measure(
    node: Node,
    chal: Challenge,
    sysc: SystemConfig,
    grid: WDMGrid,
    mod: Modulator,
    rng: np.random.Generator,
    dT: float = 0.0,
    laser_df: float = 0.0,
) -> np.ndarray:
    """Normalized mesh output powers G, shape (n_cfg, n_ch, 4)."""
    f = grid.frequencies() + laser_df
    ports = node.ports(f, sysc.heater_levels_K, dT)  # (n_heat, n_ch, 3)
    a = np.empty(ports.shape[:2] + (4,), dtype=complex)
    a[..., 0] = np.sqrt(sysc.ref_tap)
    a[..., 1:] = np.sqrt(1.0 - sysc.ref_tap) * ports
    a = a * node.mesh.input_phasors(f, dT)[None]
    a_cfg = a[chal.heater_idx]  # (n_cfg, n_ch, 4)

    noise = rng.normal(0.0, sysc.sigma_phase_rad, (sysc.n_cfg, node.mesh.n_mzi, 2))
    U = node.mesh.transfer(f, chal.theta, chal.phi, dT=dT, phase_noise=noise)
    out = np.einsum("cfij,cfj->cfi", U, a_cfg)
    T_est = lockin(np.abs(out) ** 2, sysc, mod, rng)
    return T_est / T_est.sum(axis=-1, keepdims=True)


def response_bits(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two pairwise comparisons per (config, carrier): out0 vs out1, out2 vs out3."""
    d = np.stack([G[..., 0] - G[..., 1], G[..., 2] - G[..., 3]], axis=-1).ravel()
    return (d > 0).astype(np.uint8), d


def baseline_puf_only(
    node: Node,
    sysc: SystemConfig,
    grid: WDMGrid,
    dT: float = 0.0,
    laser_df: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Low-rate PUF alone: drop |r|^2 per carrier over the heater sweep.

    Bits are the sign of |r|^2 between neighbouring heater setpoints. Lock-in
    noise is negligible at these powers, so it is left out.
    """
    f = grid.frequencies() + laser_df
    r2 = np.abs(node.ports(f, sysc.heater_levels_K, dT)[..., 0]) ** 2
    d = np.diff(r2, axis=0).ravel()
    return (d > 0).astype(np.uint8), r2.ravel()


# ---------------------------------------------------------------------------
# Fuzzy extractor (code offset, repetition code + dark-bit mask)
# ---------------------------------------------------------------------------


@dataclass
class Helper:
    """Public helper data. Stored by the verifier, sent with the challenge."""

    mask: np.ndarray  # indices of kept raw bits
    offset: np.ndarray  # kept_bits XOR repeat(secret)
    n_rep: int


def fe_enroll(
    bits: np.ndarray,
    margins: np.ndarray,
    rng: np.random.Generator,
    keep_frac: float = 0.6,
    n_rep: int = 5,
) -> tuple[bytes, Helper, int]:
    """Returns (K, helper, secret_bits). K = SHA-256 of the secret."""
    n_keep = int(keep_frac * bits.size) // n_rep * n_rep
    mask = np.sort(np.argsort(-np.abs(margins))[:n_keep])
    secret = rng.integers(0, 2, n_keep // n_rep, dtype=np.uint8)
    offset = bits[mask] ^ np.repeat(secret, n_rep)
    key = hashlib.sha256(b"prelink-K" + bits_to_bytes(secret)).digest()
    return key, Helper(mask, offset, n_rep), secret.size


def fe_reproduce(bits: np.ndarray, helper: Helper) -> bytes:
    noisy = (bits[helper.mask] ^ helper.offset).reshape(-1, helper.n_rep)
    secret = (noisy.sum(axis=1) * 2 > helper.n_rep).astype(np.uint8)
    return hashlib.sha256(b"prelink-K" + bits_to_bytes(secret)).digest()


# ---------------------------------------------------------------------------
# Validation against the existing time-domain chain
# ---------------------------------------------------------------------------


def validate_quasi_static(grid: WDMGrid, f0: float) -> float:
    """
    Run each carrier alone through Modulator -> send_challenge at 0.5 GBd
    (T = 2 ns, ~40 x tau_max) and compare the mid-symbol drop power to
    P_tx * |r(f_i)|^2. Returns the worst relative error.

    Mid-symbol, because at this rate the Gaussian-filtered MRM edge and its
    chirp (~GHz excursion) still move near the symbol ends; both scale as
    1/T and vanish at a MHz chip rate.

    H is conj(r): puf_model defines r so that fft(r) is the causal h(t), so
    under numpy's ifft(X * H) the causal transfer is conj(r(f0 + f)).
    send_to_puf.reflect_field uses r(f0 + f) directly, which is the
    time-reversed response (same |H|, so CW / steady-state are unaffected).
    """
    puf = ContraDCPUF(device_id=0, L=_L_PUF, n_sect=200, Lambda0=_LAMBDA0_EDGE)
    sim = SimGrid(fs=1e12, n=8192)
    H = np.conj(puf.reflection_spectrum(f0 + sim.f))
    r2 = np.abs(puf.reflection_spectrum(grid.frequencies())) ** 2
    worst = 0.0
    for i, wl in enumerate(grid.wavelengths()):
        g1 = WDMGrid(float(wl), grid.delta_lambda, 1)
        mod = Modulator(g1, symbol_rate=0.5e9, p_launch=1e-3)
        tx, rx = send_challenge(puf, mod, np.array([[1, 0, 1]]), sim, f0, H=H)
        sps = int(round(mod.symbol_period_s * sim.fs))
        idx = tx.symbol_edges + int(0.5 * sps)
        p_rx = np.abs(rx[idx]) ** 2
        p_qs = np.abs(tx.field[idx]) ** 2 * r2[i]
        worst = max(worst, float(np.max(np.abs(p_rx / p_qs - 1.0))))
    return worst


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def hd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a != b))


def pca_dims(X: np.ndarray, levels=(0.95, 0.99)) -> list[int]:
    Xc = X - X.mean(axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    cum = np.cumsum(s**2) / np.sum(s**2)
    return [int(np.searchsorted(cum, lv) + 1) for lv in levels]


def run(args) -> None:
    t_start = time.time()
    sysc = SystemConfig(n_cfg=args.n_cfg, n_sect=args.n_sect)
    grid = WDMGrid()
    f0 = C_LIGHT / 1550e-9
    mod = Modulator(
        grid,
        symbol_rate=sysc.chip_rate,
        extinction_ratio_dB=sysc.extinction_ratio_dB,
    )
    rng = np.random.default_rng(args.seed)

    print("=== pre-link probe ===")
    print(f"carriers / nm      = {np.round(grid.wavelengths() * 1e9, 2)}")
    print(f"chip rate          = {sysc.chip_rate / 1e6:.2f} MHz, Walsh length {sysc.code_len}")
    print(f"configs / session  = {sysc.n_cfg}, heater setpoints {list(map(float, sysc.heater_levels_K))} K")
    print(f"probe time         = {sysc.probe_time_s * 1e3:.1f} ms (incl. {sysc.settle_s * 1e6:.0f} us settle/config)")
    tau = 2 * 0.5 * (3.65 + 3.55) * _L_PUF / C_LIGHT
    print(f"T_chip / tau_max   = {1 / sysc.chip_rate / tau:.2e}  (grating settled: quasi-static)")

    if not args.skip_validate:
        err = validate_quasi_static(grid, f0)
        print(f"quasi-static vs time-domain path at 0.5 GBd, mid-symbol: worst rel. error {err:.2e}")

    n_mzi = ClementsMesh(4).n_mzi
    chal_a = make_challenge(b"nonce-A", sysc, n_mzi)
    chal_b = make_challenge(b"nonce-B", sysc, n_mzi)

    # --- population -------------------------------------------------------
    print(f"\n=== population: {args.n_dev} nodes ===")
    nodes = [build_node(d, d, sysc, f0) for d in range(args.n_dev)]
    bits_a, G_a, base_bits, base_raw = [], [], [], []
    for d, node in enumerate(nodes):
        G = measure(node, chal_a, sysc, grid, mod, rng)
        G_a.append(G.ravel())
        bits_a.append(response_bits(G)[0])
        bb, br = baseline_puf_only(node, sysc, grid)
        base_bits.append(bb)
        base_raw.append(br)
    bits_a = np.array(bits_a)
    base_bits = np.array(base_bits)
    iu = np.triu_indices(args.n_dev, 1)
    inter = np.array([hd(bits_a[i], bits_a[j]) for i, j in zip(*iu)])
    inter_base = np.array([hd(base_bits[i], base_bits[j]) for i, j in zip(*iu)])
    uniform = bits_a.mean(axis=0)
    print(f"raw response bits / challenge set = {bits_a.shape[1]}")
    print(f"inter-device HD   mean {inter.mean():.3f}  std {inter.std():.3f}  min {inter.min():.3f}")
    print(f"bit uniformity    mean {uniform.mean():.3f}  (|p-0.5| mean {np.abs(uniform - 0.5).mean():.3f})")
    print(f"PUF-only baseline: {base_bits.shape[1]} bits, inter-device HD mean {inter_base.mean():.3f}")

    # inter-challenge, partial clones
    n_sub = min(args.n_dev, 16)
    inter_chal, clone_mesh, clone_puf, ideal_mesh = [], [], [], []
    ideal_cfg = SystemConfig(n_cfg=sysc.n_cfg, n_sect=sysc.n_sect, mesh_disorder=False)
    for d in range(n_sub):
        node = nodes[d]
        ref_bits = bits_a[d]
        inter_chal.append(hd(ref_bits, response_bits(measure(node, chal_b, sysc, grid, mod, rng))[0]))
        # same contra-DC, different mesh die
        n1 = Node(node.puf, build_mesh(10_000 + d, sysc, f0), node._port_cache)
        clone_mesh.append(hd(ref_bits, response_bits(measure(n1, chal_a, sysc, grid, mod, rng))[0]))
        # same mesh die, different contra-DC
        other = nodes[(d + 1) % args.n_dev]
        n2 = Node(other.puf, node.mesh, other._port_cache)
        clone_puf.append(hd(ref_bits, response_bits(measure(n2, chal_a, sysc, grid, mod, rng))[0]))
        # ideal (disorder-free) mesh on both: does the PUF alone still separate?
        ma = Node(node.puf, build_mesh(d, ideal_cfg, f0), node._port_cache)
        mb = Node(other.puf, build_mesh(d, ideal_cfg, f0), other._port_cache)
        ideal_mesh.append(
            hd(
                response_bits(measure(ma, chal_a, sysc, grid, mod, rng))[0],
                response_bits(measure(mb, chal_a, sysc, grid, mod, rng))[0],
            )
        )
    print(f"inter-challenge HD (same node, nonce A vs B)  {np.mean(inter_chal):.3f}")
    print(f"clone with right contra-DC, wrong mesh        {np.mean(clone_mesh):.3f}")
    print(f"clone with right mesh, wrong contra-DC        {np.mean(clone_puf):.3f}")
    print(f"two contra-DCs behind an ideal (no-disorder) mesh  {np.mean(ideal_mesh):.3f}")

    # PCA dimension of raw analog responses
    pca_full = pca_dims(np.array(G_a))
    pca_base = pca_dims(np.array(base_raw))
    print(
        f"PCA comps for 95/99% variance: PUF+mesh {pca_full}, PUF-only {pca_base} "
        f"(capped at n_dev-1 = {args.n_dev - 1})"
    )

    # --- reliability -------------------------------------------------------
    print(f"\n=== reliability: {n_sub} nodes, enroll = mean of 4 reads ===")
    dTs = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]
    dfs = [0.0, 0.25e9, 0.5e9, 1e9, 2e9]
    n_rep_meas = 3
    rel = {}
    for balanced in (True, False):
        sc = SystemConfig(n_cfg=sysc.n_cfg, n_sect=sysc.n_sect, balanced_ref=balanced)
        tag = "balanced" if balanced else "unbalanced"
        res = {"dT": [], "df": []}
        enrolled = []
        for d in range(n_sub):
            node = Node(nodes[d].puf, build_mesh(d, sc, f0), nodes[d]._port_cache)
            G0 = np.mean([measure(node, chal_a, sc, grid, mod, rng) for _ in range(4)], axis=0)
            b0, m0 = response_bits(G0)
            K, helper, k_bits = fe_enroll(b0, m0, rng)
            enrolled.append((node, b0, K, helper))
        for axis, values in (("dT", dTs), ("df", dfs)):
            for v in values:
                hds_raw, hds_mask, ok = [], [], 0
                for node, b0, K, helper in enrolled:
                    for _ in range(n_rep_meas):
                        kw = {"dT": v} if axis == "dT" else {"laser_df": v}
                        b1 = response_bits(measure(node, chal_a, sc, grid, mod, rng, **kw))[0]
                        hds_raw.append(hd(b0, b1))
                        hds_mask.append(hd(b0[helper.mask], b1[helper.mask]))
                        ok += fe_reproduce(b1, helper) == K
                n = len(hds_raw)
                res[axis].append((v, np.mean(hds_raw), np.mean(hds_mask), ok / n))
        rel[tag] = res
        print(f"[{tag} reference arm]  secret bits after FE = {k_bits}")
        for v, h_raw, h_mask, okr in res["dT"]:
            print(f"  dT = {v:5.2f} K : intra HD raw {h_raw:.3f}  masked {h_mask:.3f}  key OK {okr:.2f}")
        if balanced:
            for v, h_raw, h_mask, okr in res["df"]:
                print(f"  laser df = {v / 1e9:4.2f} GHz : intra HD raw {h_raw:.3f}  masked {h_mask:.3f}  key OK {okr:.2f}")

    # PUF-only baseline vs temperature
    base_dT = []
    for v in dTs:
        base_dT.append(np.mean([hd(base_bits[d], baseline_puf_only(nodes[d], sysc, grid, dT=v)[0]) for d in range(n_sub)]))
    print("PUF-only baseline intra HD vs dT: " + ", ".join(f"{v}K:{h:.3f}" for v, h in zip(dTs, base_dT)))

    # --- session key -------------------------------------------------------
    print("\n=== session key (node 0, CRP mode) ===")
    session_demo(nodes[0], sysc, grid, mod, f0, rng)

    # --- figure -----------------------------------------------------------
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(exist_ok=True)
    intra_noise = [r[2] for r in rel["balanced"]["dT"]][0]
    fig_path = out_dir / "prelink_keygen_summary.png"
    summary_figure(
        fig_path, inter, inter_base, np.mean(inter_chal), np.mean(clone_mesh),
        np.mean(clone_puf), rel, dTs, dfs, base_dT, np.array(G_a), np.array(base_raw),
        intra_noise,
    )
    print(f"\nwrote {fig_path}")
    print(f"runtime {time.time() - t_start:.0f} s")


def session_demo(node, sysc, grid, mod, f0, rng) -> None:
    """Enrollment stores (nonce_j, helper_j, K_j); each session spends one."""
    n_mzi = node.mesh.n_mzi
    # Enrollment (trusted environment, done once, several CRP sets)
    db = []
    for j in range(3):
        nonce_j = hashlib.sha256(b"enroll" + bytes([j])).digest()[:16]
        ch = make_challenge(nonce_j, sysc, n_mzi)
        G = np.mean([measure(node, ch, sysc, grid, mod, rng) for _ in range(4)], axis=0)
        K, helper, k_bits = fe_enroll(*response_bits(G), rng)
        db.append((nonce_j, helper, K))
    print(f"verifier DB: {len(db)} CRP sets, {k_bits} secret bits each (repetition-code FE)")

    # Session: verifier picks unused set j and a fresh session nonce.
    nonce_j, helper, K_v = db[0]
    n_s = rng.bytes(16)
    # -> sent to the node over the same slow optical channel (OOK at chip rate)
    msg_bits = 8 * (len(nonce_j) + len(n_s)) + helper.mask.size + helper.offset.size
    print(f"downlink: nonce_j + session nonce + helper = {msg_bits} bits "
          f"= {msg_bits / sysc.chip_rate * 1e3:.2f} ms at {sysc.chip_rate / 1e6:.0f} Mb/s OOK")

    # Node side: re-measure under small drift, recover K, derive session key.
    ch = make_challenge(nonce_j, sysc, n_mzi)
    b = response_bits(measure(node, ch, sysc, grid, mod, rng, dT=0.02))[0]
    K_n = fe_reproduce(b, helper)
    info = b"HEKATE prelink session v0"
    sk_n = hkdf(K_n, nonce_j + n_s, info)
    tag_n = hmac.new(sk_n, b"key-confirm" + n_s, hashlib.sha256).digest()

    sk_v = hkdf(K_v, nonce_j + n_s, info)
    ok = hmac.compare_digest(tag_n, hmac.new(sk_v, b"key-confirm" + n_s, hashlib.sha256).digest())
    print(f"node K == enrolled K : {K_n == K_v}")
    print(f"key confirmation     : {'PASS' if ok else 'FAIL'}  session key {sk_v.hex()[:16]}...")
    print("set j is now burned; link training frames can be MACed with the session key")


def summary_figure(path, inter, inter_base, h_chal, h_clone_mesh, h_clone_puf,
                   rel, dTs, dfs, base_dT, G_full, G_base, intra_noise) -> None:
    c1, c2, c3 = "#2a78d6", "#eb6834", "#1baf7a"
    ink, ink2, surf = "#0b0b0b", "#52514e", "#fcfcfb"
    plt.rcParams.update({
        "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
        "ytick.color": ink2, "text.color": ink, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9,
    })
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), facecolor=surf)
    for a in ax.ravel():
        a.set_facecolor(surf)
        a.grid(alpha=0.25, lw=0.6)

    a = ax[0, 0]
    bins = np.linspace(0, 1, 51)
    a.hist(inter, bins=bins, color=c1, alpha=0.85, label="PUF + mesh, inter-device")
    a.hist(inter_base, bins=bins, color=c2, alpha=0.7, label="PUF only (low rate), inter-device")
    rows = (("intra-device, noise only (masked)", intra_noise),
            ("inter-challenge, same node", h_chal),
            ("clone: right contra-DC, wrong mesh", h_clone_mesh),
            ("clone: right mesh, wrong contra-DC", h_clone_puf))
    a.text(0.02, 0.97, "\n".join(f"{lab:<36s}{v:.3f}" for lab, v in rows),
           transform=a.transAxes, va="top", fontsize=7, family="monospace", color=ink2)
    a.set_xlabel("fractional Hamming distance")
    a.set_ylabel("node pairs")
    a.set_title("Uniqueness and partial clones (mean HD)", loc="left")
    a.legend(frameon=False, fontsize=7, loc="center right")

    a = ax[0, 1]
    for tag, col in (("balanced", c1), ("unbalanced", c2)):
        r = np.array(rel[tag]["dT"])
        a.plot(r[:, 0], r[:, 2], "-o", color=col, lw=2, ms=5, label=f"PUF + mesh, {tag} ref arm")
    a.plot(dTs, base_dT, "-s", color=c3, lw=2, ms=5, label="PUF only (all bits)")
    a.set_xscale("symlog", linthresh=0.02)
    a.set_xlabel("die temperature change since enrollment, K")
    a.set_ylabel("intra-device HD (masked bits)")
    a.set_title("Temperature reliability", loc="left")
    a.legend(frameon=False, fontsize=7)

    a = ax[1, 0]
    r = np.array(rel["balanced"]["df"])
    a.plot(r[:, 0] / 1e9, r[:, 2], "-o", color=c1, lw=2, ms=5, label="masked bits")
    a.plot(r[:, 0] / 1e9, r[:, 1], "-o", color=c2, lw=2, ms=5, label="all raw bits")
    a.set_xlabel("remote laser frequency offset since enrollment, GHz")
    a.set_ylabel("intra-device HD")
    ok_txt = ", ".join(f"{okr:.0%}" for okr in r[:, 3])
    a.set_title(f"Laser drift (balanced ref arm); key OK: {ok_txt}", loc="left")
    a.legend(frameon=False, fontsize=7)

    a = ax[1, 1]
    for X, col, lab in ((G_full, c1, "PUF + mesh"), (G_base, c2, "PUF only")):
        Xc = X - X.mean(axis=0)
        s = np.linalg.svd(Xc, compute_uv=False)
        cum = np.cumsum(s**2) / np.sum(s**2)
        a.plot(np.arange(1, cum.size + 1), cum, color=col, lw=2, label=lab)
    a.axhline(0.99, color=ink2, lw=1, ls="--")
    a.set_xscale("log")
    a.set_xlabel("principal components (across nodes)")
    a.set_ylabel("cumulative variance")
    a.set_title("Linear dimension of raw responses", loc="left")
    a.legend(frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=surf)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--n-dev", type=int, default=128)
    p.add_argument("--n-cfg", type=int, default=256)
    p.add_argument("--n-sect", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--skip-validate", action="store_true")
    run(p.parse_args())
