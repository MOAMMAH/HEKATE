"""
Step 2 - The weight that the real mesh applies (Section 2 of the notes).

Uses the repo's disordered 4x4 Clements mesh (prelink/mzi_mesh.py: coupler
splitting errors, uncalibrated fab phase offsets, arm-length mismatch) and adds
what a real chip adds on top:

  * heater phase proportional to 1/lambda (the notes' 0.26 % over 4 nm)
  * directional-coupler dispersion (split error drifts with wavelength)
  * mesh-chip temperature change after calibration
  * phase-shifter noise, DAC quantization, thermal memory between steps

Procedure, as in the notes: (1) route input 0 to the last MZI (5) by tuning the
fixed MZIs, (2) measure the split curve of MZI 5 vs heater phase at K
calibration wavelengths, (3) set weights from the interpolated table and
measure what the mesh really does at arbitrary wavelengths in 1546-1558 nm.

Output: a weight-error budget split into repeatable (cancels with the
enrollment offsets) and non-repeatable (eats the noise margin) parts, compared
with the 0.2 % random-weight requirement from the notes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import C1, C2, C3, C4, C5, INK2, OUT, Log, style

from prelink.mzi_mesh import C_LIGHT, ClementsMesh

log = Log("step02")
LAM_REF = 1550.0
BETA_DC = 0.004  # coupler split-angle drift, rad/nm (assumed; ~0.4 %/nm in power)
PATH = (0, 2, 3, 5)  # MZIs on the path: col0 (0,1), col1 (1,2), col2 (0,1), col3 (1,2)
W_MZI = 5  # the weight MZI; its outputs are mesh ports 1 and 2
TH = np.linspace(0, 4 * np.pi, 4097)  # real heater sweep (no 2*pi wrap: phase ~ 1/lambda)


def outputs(mesh, theta, phi, lam_nm, dT=0.0, beta=BETA_DC, dtheta=None):
    """Output powers for unit power into port 0. theta: (n_cfg, 6) programmed.

    The programmed (heater) phase scales as LAM_REF / lambda. Coupler split
    angles drift by beta * (lambda - LAM_REF).
    """
    theta = np.atleast_2d(theta)
    phi = np.atleast_2d(phi)
    lam_nm = np.atleast_1d(lam_nm)
    base = mesh.split_err.copy()
    P = np.empty((theta.shape[0], lam_nm.size, 4))
    try:
        for k, lam in enumerate(lam_nm):
            mesh.split_err = base + beta * (lam - LAM_REF)
            th = theta * (LAM_REF / lam)
            if dtheta is not None:
                th = th + dtheta
            U = mesh.transfer(np.array([C_LIGHT / (lam * 1e-9)]), th, phi * (LAM_REF / lam), dT)
            P[:, k, :] = np.abs(U[:, 0, :, 0]) ** 2
    finally:
        mesh.split_err = base
    return P


def route(mesh, criterion="extinction"):
    """Step 1 of mesh setup: tune the fixed MZIs (0, 2, 3, 4).

    criterion="power": the notes' rule - the used outputs carry all the light
    and the unused ones are dark. This is degenerate: any split of the light
    between the two INPUTS of MZI 5 satisfies it.
    criterion="extinction": maximize the swing of w while MZI 5 is swept,
    which forces all the light into one input of MZI 5.
    """
    theta = np.zeros(6)
    phi = np.zeros(6)
    theta[W_MZI] = np.pi / 2
    grid = np.linspace(0, 2 * np.pi, 91)[:-1]
    th5 = np.linspace(0, 2 * np.pi, 48)[:-1]
    rng = np.random.default_rng(mesh.device_id)
    theta[[0, 2, 3, 4]] = rng.uniform(0, 2 * np.pi, 4)  # arbitrary power-up state
    for _ in range(5):
        for k in (0, 2, 3, 4):
            if criterion == "power":
                cand = np.repeat(theta[None], grid.size, 0)
                cand[:, k] = grid
                P = outputs(mesh, cand, np.repeat(phi[None], grid.size, 0), LAM_REF)[:, 0]
                theta[k] = grid[np.argmax(P[:, 1] + P[:, 2])]
            else:
                cand = np.repeat(theta[None], grid.size * th5.size, 0)
                cand[:, k] = np.repeat(grid, th5.size)
                cand[:, W_MZI] = np.tile(th5, grid.size)
                P = outputs(mesh, cand, np.zeros_like(cand), LAM_REF)[:, 0]
                w = ((P[:, 1] - P[:, 2]) / (P[:, 1] + P[:, 2])).reshape(grid.size, th5.size)
                score = w.max(1) - w.min(1) + 0.2 * (P[:, 1] + P[:, 2]).reshape(grid.size, th5.size).min(1)
                theta[k] = grid[np.argmax(score)]
    return theta, phi


def weight_curve(mesh, theta, phi, lam_nm, dT=0.0, beta=BETA_DC):
    cand = np.repeat(theta[None], TH.size, 0)
    cand[:, W_MZI] = TH
    P = outputs(mesh, cand, np.repeat(phi[None], TH.size, 0), lam_nm, dT, beta)  # (nth, nl, 4)
    w = (P[..., 1] - P[..., 2]) / (P[..., 1] + P[..., 2])
    return w, P


def invert(w):
    """First monotonic branch min -> max at the lowest heater power."""
    half = TH.size // 2
    i0 = int(np.argmin(w[:half]))
    i1 = i0 + int(np.argmax(w[i0:i0 + half]))
    wb = np.maximum.accumulate(w[i0:i1 + 1])
    return wb, TH[i0:i1 + 1]


class Table:
    """Heater lookup table measured at K wavelengths, linear in lambda."""

    def __init__(self, mesh, theta, phi, lam_cal):
        self.lam = np.atleast_1d(lam_cal)
        w, _ = weight_curve(mesh, theta, phi, self.lam)
        self.br = [invert(w[:, k]) for k in range(self.lam.size)]
        self.wmin = max(b[0][0] for b in self.br)
        self.wmax = min(b[0][-1] for b in self.br)

    def theta_for(self, w_target, lam):
        ths = np.array([np.interp(w_target, wb, tb) for wb, tb in self.br])  # (K, ...)
        if self.lam.size == 1:
            return ths[0]
        return np.array([np.interp(lam, self.lam, ths[:, i]) for i in range(ths.shape[1])])


def applied(mesh, theta, phi, table, w_t, lam, dT=0.0, dtheta5=None):
    """Actual (w_eff, t) for target weights w_t (n,) at one wavelength lam."""
    th5 = table.theta_for(w_t, lam)
    cand = np.repeat(theta[None], w_t.size, 0)
    cand[:, W_MZI] = th5
    dth = None
    if dtheta5 is not None:
        dth = np.zeros_like(cand)
        dth[:, W_MZI] = dtheta5
    P = outputs(mesh, cand, np.repeat(phi[None], w_t.size, 0), lam, dT, dtheta=dth)[:, 0]
    return (P[:, 1] - P[:, 2]) / (P[:, 1] + P[:, 2]), P[:, 1] + P[:, 2], th5


def main():
    style()
    log("STEP 2 - what the Clements mesh really applies")
    log(f"  assumptions: coupler error sigma 0.03 rad, arm mismatch sigma 2 um (repo defaults),")
    log(f"  coupler dispersion {BETA_DC} rad/nm, heater phase ~ 1/lambda, 1546-1558 nm band")
    w_t = np.linspace(-0.9, 0.9, 37)
    lam_test = np.linspace(1546, 1558, 49)
    log("\n[0] Routing criterion (12 mesh instances): reachable weight range")
    for crit in ("power", "extinction"):
        lo, hi = [], []
        for mid in range(12):
            mesh = ClementsMesh(4, device_id=100 + mid)
            th_, ph_ = route(mesh, crit)
            wc, _ = weight_curve(mesh, th_, ph_, np.array([LAM_REF]))
            lo.append(wc.min()); hi.append(wc.max())
        reach = np.minimum(-np.array(lo), np.array(hi))
        log(f"  {crit:10s}: |w| reachable median {np.median(reach):.3f}, worst {reach.min():.3f}, "
            f"meshes that cannot reach 0.9: {int((reach < 0.9).sum())}/12")
    rows = []
    for mid in range(6):
        mesh = ClementsMesh(4, device_id=100 + mid)
        theta, phi = route(mesh)
        w, P = weight_curve(mesh, theta, phi, np.array([LAM_REF]))
        ext = (w.max(), w.min())
        dark = 1 - (P[..., 1] + P[..., 2]).mean()
        res = {"ext": ext, "dark": dark}
        for K in (1, 2, 3, 5, 13):
            lam_cal = np.array([LAM_REF]) if K == 1 else np.linspace(1546, 1558, K)
            tab = Table(mesh, theta, phi, lam_cal)
            ok = (w_t > tab.wmin + 0.01) & (w_t < tab.wmax - 0.01)  # reachable targets only
            err = np.array([applied(mesh, theta, phi, tab, w_t[ok], lam)[0] - w_t[ok] for lam in lam_test])
            res[K] = err
        res["single_rel"] = None
        # drift of the mesh chip after calibration (5-point table)
        tab5 = Table(mesh, theta, phi, np.linspace(1546, 1558, 5))
        ref = np.array([applied(mesh, theta, phi, tab5, w_t, lam)[0] for lam in lam_test[::6]])
        for dT in (0.01, 0.1, 0.3, 1.0, 3.0):
            e = np.array([applied(mesh, theta, phi, tab5, w_t, lam, dT)[0] for lam in lam_test[::6]]) - ref
            res[("dT", dT)] = e
        # transmission into the two used ports vs weight: is it constant?
        tr = np.array([applied(mesh, theta, phi, tab5, w_t, lam)[1] for lam in lam_test[::6]])
        res["t_var"] = tr.std() / tr.mean()
        rows.append(res)
        if mid == 0:
            keep = (mesh, theta, phi, w, P)

    log("\n[1] Routing and extinction (6 mesh instances)")
    for i, r in enumerate(rows):
        log(f"  mesh {i}: w range [{r['ext'][1]:+.3f}, {r['ext'][0]:+.3f}], light lost to dark ports {100 * r['dark']:.2f}%, "
            f"used-port transmission varies {100 * r['t_var']:.2f}% rms with (w, lambda)")
    log("\n[2] Repeatable weight error vs calibration wavelengths (|w| <= 0.9, 1546-1558 nm)")
    log("    K wavelengths in table : rms error   max error   (single-lambda error at +4 nm / +8 nm)")
    for K in (1, 2, 3, 5, 13):
        e = np.concatenate([r[K].ravel() for r in rows])
        e4 = np.concatenate([r[K][np.argmin(np.abs(lam_test - 1554))].ravel() for r in rows])
        log(f"    K={K:2d}                  : {np.sqrt(np.mean(e**2)):.2e}    {np.abs(e).max():.2e}"
            + (f"    ({np.sqrt(np.mean(e4**2)):.2e})" if K == 1 else ""))
    log("    note: the notes need ~0.2 % non-repeatable and call 1 % repeatable harmless")
    log("\n[3] Mesh-chip temperature change after calibration (non-repeatable over life)")
    for dT in (0.01, 0.1, 0.3, 1.0, 3.0):
        e = np.concatenate([r[("dT", dT)].ravel() for r in rows])
        log(f"    dT = {dT:5.2f} K : weight error rms {np.sqrt(np.mean(e**2)):.2e}, max {np.abs(e).max():.2e}")

    log("\n[4] Phase noise, DAC, thermal memory -> random weight error")
    th = np.linspace(np.arccos(0.9), np.arccos(-0.9), 1001)
    s = np.sqrt(np.mean(np.sin(th) ** 2))
    for sth in (0.5e-3, 1e-3, 2e-3, 5e-3, 10e-3):
        log(f"    sigma_theta = {sth * 1e3:4.1f} mrad -> sigma_w ~ {sth * s:.2e}")
    for bits in (10, 12, 14, 16):
        # heater power P ~ theta; DAC on voltage, P ~ V^2, range 2*pi
        V = np.linspace(0, 1, 2**bits)
        thq = 2 * np.pi * V**2
        step = np.diff(thq)[np.searchsorted(thq, np.pi / 2)]
        log(f"    {bits}-bit voltage DAC: phase step near quadrature {step * 1e3:.2f} mrad -> "
            f"repeatable sigma_w {step / np.sqrt(12):.1e}")
    dth = np.diff(np.arccos(np.clip(np.random.default_rng(0).uniform(-0.9, 0.9, 10000), -1, 1)))
    rms_step = np.sqrt(np.mean(dth**2))
    log(f"    random weight rows: rms phase step between wavelengths {rms_step:.2f} rad")
    for ratio in (3, 5, 7, 10):
        eta = np.exp(-ratio)
        log(f"    dwell = {ratio:2d} tau_th: memory {eta:.1e} -> weight error ~ {eta * rms_step * s:.1e}")
    log("    (TiN heaters: tau_th ~ 10-30 us; undercut heaters ~ 100 us - 1 ms)")

    log("\n[5] Detector-channel balance (the two used outputs and their PDs)")
    sig = 0.0068
    for d in (0.001, 0.003, 0.01, 0.023):
        log(f"    gain-ratio drift {100 * d:.1f}% ({10 * np.log10(1 + d):.3f} dB) -> y shift ~ {d / 2:.1e} = {d / 2 / sig:.2f} sigma_dev (toy)")
    log("    a 0.1 dB change of one fiber-coupled output = 2.3 %: far beyond the 0.25 sigma_dev budget")

    # ---- figure ----------------------------------------------------------
    mesh, theta, phi, w, P = keep
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for lam, col in ((1546, C1), (1550, INK2), (1558, C2)):
        wl, _ = weight_curve(mesh, theta, phi, np.array([lam]))
        ax[0].plot(TH, wl[:, 0], color=col, label=f"{lam} nm")
    ax[0].set(xlabel="programmed heater phase of MZI 5 (rad)", ylabel="w = (P1-P2)/(P1+P2)",
              title="Weight curve of the real (disordered) mesh")
    ax[0].legend(fontsize=7)
    for K, col in ((1, C5), (2, C2), (5, C1), (13, C3)):
        e = np.sqrt(np.mean(np.concatenate([r[K] for r in rows], axis=1) ** 2, axis=1))
        ax[1].semilogy(lam_test, e, color=col, label=f"table at {K} wavelength(s)")
    ax[1].axhline(2e-3, color=INK2, ls=":", lw=1)
    ax[1].text(1546.2, 2.3e-3, "0.2 % (notes' random budget)", fontsize=7, color=INK2)
    ax[1].set(xlabel="readout wavelength (nm)", ylabel="rms weight error", title="Calibration-table error vs wavelength")
    ax[1].legend(fontsize=7)
    dTs = (0.01, 0.1, 0.3, 1.0, 3.0)
    ax[2].loglog(dTs, [np.sqrt(np.mean(np.concatenate([r[("dT", d)].ravel() for r in rows]) ** 2)) for d in dTs],
                 "o-", color=C4)
    ax[2].axhline(2e-3, color=INK2, ls=":", lw=1)
    ax[2].set(xlabel="mesh-chip temperature change after calibration (K)", ylabel="rms weight error",
              title="Mesh needs its own temperature control")
    fig.tight_layout()
    fig.savefig(OUT / "step02_mesh_weights.png")
    log(f"\nfigure: {OUT / 'step02_mesh_weights.png'}")
    log.save()


if __name__ == "__main__":
    main()
