"""
Step 4 - Stage 1 (band tracking) on physics spectra.

Questions:
  1. Does the CDC spectrum slide rigidly with temperature (the premise of
     stage 1)? Compare the best rigid shift with the residual change.
  2. How well do the 23 edge readings find the shift on a CMT spectrum with
     side lobes (notes: needs "a few pm"; toy: ~1 pm)?
  3. How many pm of mis-tracking can a number tolerate? This sets the laser
     relative accuracy and the allowed PUF temperature change during one
     challenge (80 pm/K).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from dataclasses import replace

from scipy.optimize import minimize, minimize_scalar

from common import (C1, C2, C3, C5, INK2, OUT, SHIFT_NM_PER_K, T0, CDCDevice, Laser, Log, MeshModel,
                    ReadoutConfig, ToyParams, ToyPUF, enroll_population, find_edges, fine_edges,
                    load_cdc, style)

log = Log("step04")
TEMPS = tuple(float(t) for t in np.arange(20, 71, 5))
N_DEV = 32


def rigid_fit(dev, T, lo, hi):
    """Best rigid shift s (nm) with P_T(lam + s) ~ P_0(lam) on [lo, hi]."""
    lam = np.arange(lo, hi, 0.001)
    p0 = dev.power(lam, T0)
    guess = SHIFT_NM_PER_K * (T - T0)

    def cost(s):
        return np.mean((dev.power(lam + s, T) - p0) ** 2)

    r = minimize_scalar(cost, bounds=(guess - 0.2, guess + 0.2), method="bounded",
                        options={"xatol": 1e-6})
    # also allow a small stretch about the center
    resid = np.sqrt(r.fun)
    return r.x, resid, np.sqrt(np.mean((p0 - p0.mean()) ** 2))


def shift_stretch_fit(dev, T, lo, hi, c=1550.3):
    """P_T(c + s + (lam - c)(1 + e)) ~ P_0(lam): returns s (nm), e, residual rms."""
    lam = np.arange(lo, hi, 0.001)
    p0 = dev.power(lam, T0)
    g = SHIFT_NM_PER_K * (T - T0)
    f = lambda v: np.mean((dev.power(c + v[0] + (lam - c) * (1 + v[1]), T) - p0) ** 2)  # noqa: E731
    r = minimize(f, [g, g / c], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-15, maxiter=4000))
    return r.x[0], r.x[1], np.sqrt(r.fun)


def tolerance(devs, pop, deltas_pm):
    """|y(lam + d) - y(lam)| / sigma_dev for a pure mis-tracking d."""
    out = []
    for d, r in zip(devs, pop.records):
        lam = r.c0 + r.pos
        W = r.W.reshape(-1, r.pos.size)
        x0 = d.power(lam, T0)
        y0 = W @ (x0 / x0.sum())
        row = []
        for dp in deltas_pm:
            x = d.power(lam + dp * 1e-3, T0)
            row.append(np.abs(W @ (x / x.sum()) - y0) / pop.sigma_dev)
        out.append(row)
    return np.array(out)  # (dev, delta, numbers)


def main():
    style()
    log("STEP 4 - band tracking (stage 1) on physics spectra")
    devs = [CDCDevice("base", i, TEMPS) for i in range(N_DEV)]
    cfg = ReadoutConfig()

    log("\n[1] Is the slide rigid? best rigid shift and what is left (band +- 0.3 nm)")
    shifts, resid = {}, {}
    for T in TEMPS[1:]:
        ss, rr = [], []
        for d in devs[:16]:
            s0 = load_cdc("base", d.device_id, T0)
            P = np.abs(s0["B2"]) ** 2
            band = s0["wl"][P > 0.5 * P.max()]
            s, res, ref = rigid_fit(d, T, band[0] - 0.3, band[-1] + 0.3)
            ss.append(s)
            rr.append(res)
        shifts[T], resid[T] = np.array(ss), np.array(rr)
        log(f"  T={T:4.0f} C: rigid shift {1e3 * np.mean(ss):8.2f} pm ({1e3 * np.mean(ss) / (T - T0):.2f} pm/K, "
            f"device spread {1e3 * np.std(ss):.3f} pm), residual rms {np.mean(rr):.2e} of launch power")
    log("  The residual grows linearly with T: the band also stretches. Shift + stretch fit:")
    fit2 = {}
    for T in (30.0, 45.0, 70.0):
        v = np.array([shift_stretch_fit(d, T, 1548.0, 1552.6) for d in devs[:8]])
        fit2[T] = v
        log(f"  T={T:4.0f} C: shift {1e3 * v[:, 0].mean():8.2f} pm, stretch {v[:, 1].mean():.2e} (shift/lambda = "
            f"{v[:, 0].mean() / 1550.3:.2e}), residual {v[:, 2].mean():.1e} (rigid-only {np.mean(resid[T][:8]):.1e})")
    log("  -> a uniform index change scales every wavelength by the same factor: stretch = shift / lambda,")
    log("     identical for all devices. At 70 C it moves the outermost readout points by ~5 pm.")
    p0 = np.abs(load_cdc("base", 0, T0)["B2"]) ** 2
    log(f"  number of half-level crossings in the device-0 drop spectrum at 20 C: "
        f"{int(np.sum(np.diff(np.sign(p0 - 0.5 * p0.max())) != 0))} (a clean flat-top band has 2)")

    log("\n[2] Tracking error: tracked center shift vs the fitted shift (T = 30/45/70 C, 8 devices)")
    rows = []
    cc = replace(cfg, track_method="centroid")
    cases = [("edges (notes), noise-free", cfg.noiseless(), None),
             ("edges (notes), baseline", cfg, None),
             ("edges, warm start (+-10 pm)", cfg, "warm"),
             ("centroid, noise-free", cc.noiseless(), None),
             ("centroid, baseline", cc, None),
             ("centroid, laser 5 pm", replace(cc, laser_pm=5.0), None),
             ("centroid, gain drift +0.3 %", replace(cc, gain_mismatch=0.003), None),
             ("centroid, gain +0.3 %, chopped", replace(cc, gain_mismatch=0.003, differential=True), None),
             ("centroid, gain drift +1 %", replace(cc, gain_mismatch=0.01), None),
             ("centroid, gain +1 %, chopped", replace(cc, gain_mismatch=0.01, differential=True), None),
             ("centroid, laser profile 0.5 %", replace(cc, laser_ripple=0.005), None),
             ("centroid, 1 % unknown mesh error", replace(cc, cal_known=False), None),
             ("centroid, 1 % unknown, chopped", replace(cc, cal_known=False, differential=True), None),
             ("centroid, 0.2 % unknown mesh error", replace(cc, cal_known=False, cal_err=0.002), None),
             ("centroid, 0.06 % unknown (5-lambda table)", replace(cc, cal_known=False, cal_err=0.0006), None)]
    mesh0 = MeshModel(cc, 0)
    for c_name, c, mode in cases:
        rng = np.random.default_rng(3)
        las = Laser(c, 0)
        errs = []
        for i, d in enumerate(devs[:8]):
            if mode == "warm":
                eL0, eR0 = fine_edges(d, T0, c.noiseless(), rng)
                e0 = (eL0 + eR0) / 2
            else:
                # reference taken with the drift-free reader (drift happens after enrollment)
                c_ref = replace(c, gain_mismatch=0.0)
                e0 = np.mean([np.mean(find_edges(d, T0, c_ref, rng, mesh=mesh0, laser=las)[:2]) for _ in range(5)])
            for T in (30.0, 45.0, 70.0):
                ref = fit2[T][i, 0] + (e0 - 1550.3) * fit2[T][i, 1]  # fitted map evaluated at e0
                if mode == "warm":
                    sh = ref + 0.01 * rng.normal()
                    eL, eR, _ = find_edges(d, T, c, rng, guess=(eL0 + sh, eR0 + sh))
                else:
                    eL, eR, _ = find_edges(d, T, c, rng, mesh=mesh0, laser=las)
                errs.append(((eL + eR) / 2 - e0 - ref) * 1e3)
        errs = np.array(errs)
        rows.append((c_name, errs))
        log(f"  {c_name:42s}: rms {np.sqrt(np.mean(errs**2)):6.2f} pm, bias {errs.mean():+6.2f} pm, std {errs.std():6.2f} pm, worst {np.abs(errs).max():6.1f} pm")
    log("  notes (toy): 1.3 pm rms, 1.9 pm bias; step 1 toy replication: 1.1 pm rms")

    log("\n[3] Mis-tracking tolerance: |dy| / sigma_dev per pm (no noise, T0)")
    deltas = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
    pop_p = enroll_population(devs, replace(cfg, track_method="centroid").noiseless(), seed=0, offsets=False)
    tp = ToyParams(ripple_rms=0.107)
    toys = [ToyPUF(i, tp) for i in range(N_DEV)]
    pop_t = enroll_population(toys, cfg.noiseless(), seed=0, offsets=False)
    tol_p = tolerance(devs, pop_p, deltas)
    tol_t = tolerance(toys, pop_t, deltas)
    log(f"  sigma_dev physics {pop_p.sigma_dev:.5f}, toy {pop_t.sigma_dev:.5f}")
    log("   delta (pm) :  physics median / 95th pct   |   toy median / 95th pct")
    for i, dp in enumerate(deltas):
        log(f"   {dp:5.1f}      :  {np.median(tol_p[:, i]):6.3f} / {np.percentile(tol_p[:, i], 95):6.3f}       |   "
            f"{np.median(tol_t[:, i]):6.3f} / {np.percentile(tol_t[:, i], 95):6.3f}")

    def budget(tol, frac=0.1, q=95):
        v = np.percentile(tol.transpose(1, 0, 2).reshape(len(deltas), -1), q, axis=1)
        return np.interp(frac, v, deltas)
    bp, bt = budget(tol_p), budget(tol_t)
    log(f"  mis-tracking at which the 95th-percentile number moves 0.1 sigma_dev (40 % of the half-step):"
        f" physics {bp:.2f} pm, toy {bt:.2f} pm (median-number values: {budget(tol_p, q=50):.1f} / {budget(tol_t, q=50):.1f} pm)")
    log(f"  -> allowed PUF temperature change within one challenge: physics {bp / 80 * 1e3:.0f} mK, toy {bt / 80 * 1e3:.0f} mK")

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    Ts = np.array(TEMPS[1:])
    ax[0].plot(Ts, [1e3 * shifts[T].mean() / (T - T0) for T in Ts], "o-", color=C1)
    ax[0].axhline(80, color=INK2, ls=":", lw=1)
    ax[0].set(xlabel="PUF temperature (C)", ylabel="rigid shift / dT (pm/K)", title="CMT band slide (dn/dT + expansion)")
    for (n, e), col in zip([rows[1], rows[2], rows[4]], (C5, C2, C1)):
        ax[1].hist(np.clip(e, -60, 60), np.linspace(-60, 60, 61), histtype="step", color=col, label=n, lw=1.2)
    ax[1].set(xlabel="tracked shift - fitted shift (pm, clipped at +-60)", ylabel="count", title="Stage-1 tracking error on CMT spectra")
    ax[1].legend(fontsize=7)
    ax[2].loglog(deltas, np.median(tol_p, axis=(0, 2)), "o-", color=C1, label="CMT, median number")
    ax[2].loglog(deltas, np.percentile(tol_p, 95, axis=(0, 2)), "o--", color=C1, label="CMT, 95th pct")
    ax[2].loglog(deltas, np.median(tol_t, axis=(0, 2)), "s-", color=INK2, label="toy, median")
    ax[2].loglog(deltas, np.percentile(tol_t, 95, axis=(0, 2)), "s--", color=INK2, label="toy, 95th pct")
    ax[2].axhline(0.25, color=C5, ls="--", lw=1)
    ax[2].text(0.55, 0.28, "half step", color=C5, fontsize=7)
    ax[2].set(xlabel="mis-tracking (pm)", ylabel="|dy| / sigma_dev", title="Tolerance to wavelength error")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "step04_band_tracking.png")
    log(f"\nfigure: {OUT / 'step04_band_tracking.png'}")
    np.savez(OUT / "step04_results.npz", budget_phys_pm=bp, budget_toy_pm=bt, sigma_dev_phys=pop_p.sigma_dev)
    log.save()


if __name__ == "__main__":
    main()
