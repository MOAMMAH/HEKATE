"""
Step 5 - Stage 2 (drift patterns + projection) on physics spectra, and the
drift that enrollment cannot learn.

  1. Temperature sensitivity of y for the four readout methods on the CMT
     population (enrolled at 20/30/../70 C, tested also at unseen 25/35/..).
  2. Drift-pattern singular values (notes: 1.00, 0.15, 0.13, 0.12, 0.10) and q.
  3. Non-repeatable drift (noise-free, so it is isolated):
       - a temperature gradient along the 2 mm grating (0.1 / 0.3 / 1 K end to end)
       - the two guides with different dn/dT (x1.1): is the slide still rigid?
       - the laser's power-vs-wavelength profile (same laser vs replaced laser)
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from common import (C1, C2, C3, C4, C5, INK2, OUT, T0, CDCDevice, Laser, Log, ReadoutConfig,
                    enroll_population, readout, style)

log = Log("step05")
TEMPS = tuple(float(t) for t in np.arange(20, 71, 5))
N_DEV = 32
GRAD_DEVS = tuple(range(6))


def sens_curves(devs, cfg, seed=1, laser_after=None):
    c0 = cfg.noiseless()
    pop = enroll_population(devs, replace(c0, sigma_det=1e-5), seed=seed, offsets=False)
    las = pop.laser if laser_after is None else laser_after
    rng = np.random.default_rng(5)
    cur = []
    for d, r in zip(devs, pop.records):
        y = np.array([readout(d, T, r, c0, pop.mesh, las, rng, pop.m) for T in TEMPS])
        y_ref = readout(d, T0, r, c0, pop.mesh, pop.laser, rng, pop.m)
        cur.append(np.abs(y - y_ref).reshape(len(TEMPS), -1) / pop.sigma_dev)
    return np.array(cur), pop


def main():
    style()
    log("STEP 5 - drift patterns and projection on the CMT population")
    devs = [CDCDevice("base", i, TEMPS) for i in range(N_DEV)]
    cfg = ReadoutConfig(track_method="centroid")  # the notes' edge readings fail on CMT bands (step 4)

    log("\n[1] Temperature sensitivity (noise-free): |y(T) - y(20C)| / sigma_dev")
    variants = {
        "fixed wl, plain weights": replace(cfg, tracking=False, nulling=False),
        "fixed wl, 1st-order projection": replace(cfg, tracking=False, q=1),
        "tracked, plain weights": replace(cfg, nulling=False),
        "tracked + projection (plan)": cfg,
        "notes' edge tracking + projection": replace(cfg, track_method="edges"),
    }
    res = {}
    unseen = [i for i, T in enumerate(TEMPS) if T not in cfg.enroll_temps]
    for name, c in variants.items():
        cur, pop = sens_curves(devs, c)
        res[name] = cur
        log(f"  {name:32s} sigma_dev={pop.sigma_dev:.5f} median max={np.median(cur.max(1)):8.3f} "
            f"95th={np.percentile(cur.max(1), 95):8.3f} worst={cur.max():8.2f}  unseen-T median={np.median(cur[:, unseen]):.3f}")
    log("  toy (step 1): 30.9 / 21.3 / 0.10 / 0.009 median max")
    pop = sens_curves(devs, cfg)[1]
    s = np.array([r.drift_s / r.drift_s[0] for r in pop.records])
    log(f"\n[2] Drift singular values / first (median over devices): {np.round(np.median(s, 0), 3)}")
    log("  notes (toy): 1.00, 0.15, 0.13, 0.12, 0.10")
    for q in (0, 1, 2, 3, 5):
        cur, _ = sens_curves(devs, replace(cfg, q=q, nulling=q > 0))
        log(f"   q={q}: median max change {np.median(cur.max(1)):.3f}, 95th {np.percentile(cur.max(1), 95):.3f}")

    log("\n[3a] Temperature gradient along the grating (enrolled without gradient)")
    c0 = cfg.noiseless()
    sub = [devs[i] for i in GRAD_DEVS]
    popg = enroll_population(devs, replace(c0, sigma_det=1e-5), seed=1, offsets=False)
    rng = np.random.default_rng(9)
    grad_res = {}
    for g in (0.1, 0.3, 1.0):
        dd = []
        for i in GRAD_DEVS:
            gd = CDCDevice("base", i, (20.0, 45.0, 70.0), variant={"grad_K": g})
            r = popg.records[i]
            for T in (20.0, 45.0, 70.0):
                y0 = readout(devs[i], T, r, c0, popg.mesh, popg.laser, rng, popg.m)
                y1 = readout(gd, T, r, c0, popg.mesh, popg.laser, rng, popg.m)
                dd.append(np.abs(y1 - y0).ravel() / popg.sigma_dev)
        dd = np.concatenate(dd)
        grad_res[g] = dd
        log(f"  {g:4.1f} K end-to-end ({g / 2:.2f} K/mm): median |dy| {np.median(dd):.3f}, 95th {np.percentile(dd, 95):.3f} sigma_dev,"
            f" numbers moved past the half step (noise-free) {100 * np.mean(dd > 0.25):.1f} %")

    log("\n[3b] Guides with different dn/dT (x1.1), enrolled at 20 and 70 C, read at 45 C")
    for var, lab in ((None, "equal dn/dT"), ({"dndt_ratio2": 1.1}, "dn2/dT = 1.1 dn1/dT")):
        ds = [CDCDevice("base", i, (20.0, 45.0, 70.0), variant=var) for i in GRAD_DEVS]
        c2 = replace(c0, enroll_temps=(20.0, 70.0), q=1)
        p2 = enroll_population(ds, replace(c2, sigma_det=1e-5), seed=1, offsets=False)
        dd = []
        for d, r in zip(ds, p2.records):
            y0 = readout(d, 20.0, r, c2, p2.mesh, p2.laser, rng, p2.m)
            y1 = readout(d, 45.0, r, c2, p2.mesh, p2.laser, rng, p2.m)
            dd.append(np.abs(y1 - y0).ravel() / p2.sigma_dev)
        dd = np.concatenate(dd)
        log(f"  {lab:22s}: median |dy| {np.median(dd):.3f}, max {dd.max():.3f} sigma_dev (6 devices, q=1)")

    log("\n[3c] Laser power profile vs wavelength (enrollment uses the same laser; readout points move 4 nm)")
    for rip, corr in ((0.005, 0.4), (0.02, 0.4), (0.02, 5.0), (0.05, 5.0)):
        c3 = replace(cfg, laser_ripple=rip, laser_ripple_nm=corr)
        cur_same, p3 = sens_curves(devs, c3)
        other = Laser(c3, seed=99)
        cur_new, _ = sens_curves(devs, c3, laser_after=other)
        log(f"  {100 * rip:.1f}% rms, {corr:.1f} nm scale: same laser median max {np.median(cur_same.max(1)):.3f} sigma_dev, "
            f"{100 * np.mean(cur_same.max(1) > 0.25):.0f}% of numbers past the half step at some T; "
            f"laser replaced: median {np.median(cur_new.max(1)):.2f}, {100 * np.mean(cur_new.max(1) > 0.25):.0f}% past")
    log("  (0.4 nm scale = fine ripple / etalons between chips; 5 nm scale = slow tilt such as datasheet flatness or GC slope)")

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for (name, cur), col in zip(res.items(), (C5, C2, C1, C3, C4)):
        ax[0].semilogy(TEMPS[1:], np.median(cur, axis=(0, 2))[1:], "o-", ms=3, color=col, label=name)
    ax[0].axhline(0.25, color=INK2, ls=":", lw=1)
    ax[0].set(xlabel="PUF temperature (C)", ylabel="median |dy| / sigma_dev", title="CMT: temperature sensitivity")
    ax[0].legend(fontsize=7)
    ax[1].semilogy(np.arange(1, s.shape[1] + 1), np.median(s, 0), "o-", color=C1, label="CMT")
    ax[1].semilogy([1, 2, 3, 4, 5], [1, 0.15, 0.13, 0.12, 0.10], "s--", color=INK2, label="notes (toy)")
    ax[1].set(xlabel="drift pattern", ylabel="singular value / first", title="Drift patterns")
    ax[1].legend(fontsize=7)
    gs = list(grad_res)
    ax[2].boxplot([grad_res[g] for g in gs], tick_labels=[f"{g} K" for g in gs], showfliers=False)
    ax[2].axhline(0.25, color=C5, ls="--", lw=1)
    ax[2].set(yscale="log", xlabel="end-to-end gradient along the 2 mm grating", ylabel="|dy| / sigma_dev",
              title="Gradient not seen at enrollment")
    fig.tight_layout()
    fig.savefig(OUT / "step05_drift_projection.png")
    log(f"\nfigure: {OUT / 'step05_drift_projection.png'}")
    log.save()


if __name__ == "__main__":
    main()
