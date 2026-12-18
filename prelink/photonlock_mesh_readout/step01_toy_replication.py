"""
Step 1 - Independent replication of the blueprint's toy simulation (Sec. 2, 5, 7).

Re-implements the toy PUF and the full readout from the text of the notes,
without their scripts, and checks every headline number:

  * Section 2 worked example (4 wavelengths): y = -0.0759, -0.0725
  * Temperature sensitivity of y / sigma_dev for the four readout methods
  * Edge-reading error (notes: 1.3 pm rms, 1.9 pm bias)
  * Hamming-distance table (same device, slide control, tamper, clone, other)
  * Noise sensitivity table (weight noise 1 %, laser 5 pm, detector 1 %)
  * Single-wavelength heater table (notes: 16.6 % at 45 C, 31 % at 70 C)
  * One sign bit vs 8 levels for heat damage (notes: 1.3 % vs 13 %)
  * Noise formula sigma_y^2 ~ sw^2 sum x^2 + 2 N sd^2 / (sum x)^2

A match means the readout engine in common.py is a faithful model of the
blueprint; the later steps then replace the optimistic parts one at a time.
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from common import (C1, C2, C3, C4, C5, INK2, OUT, T0, Log, ReadoutConfig, ToyParams, ToyPUF,
                    bits_of, enroll_population, find_edges, frac_hd, quantize, readout,
                    style)

log = Log("step01")
N_DEV = 40
TEST_T = (20.0, 25.0, 35.0, 45.0, 55.0, 65.0, 70.0)  # 25/35/... were not enrolled


def worked_example():
    log("\n[1] Section 2 worked example")
    w = np.array([0.6, -0.4, 0.2, -0.8])
    for name, x in (("device A", [1.0, 0.9, 1.1, 0.95]), ("device B", [1.05, 0.85, 1.10, 1.00]),
                    ("A, 2x laser", [2.0, 1.8, 2.2, 1.9])):
        x = np.array(x)
        a, b = (1 + w) / 2, (1 - w) / 2
        O1, O2 = (a * x).sum(), (b * x).sum()
        log(f"  {name:12s} O1={O1:.3f} O2={O2:.3f} y={(O1 - O2) / (O1 + O2):+.4f}")
    log("  notes: A y=-0.0759, B y=-0.0725, 2x laser y=-0.0759  -> arithmetic checks out")


def sensitivity(devs, cfg):
    """Noise-free |y(T)-y(T0)|/sigma_dev for the four readout methods."""
    log("\n[2] Temperature sensitivity (noise-free), units of sigma_dev")
    Ts = np.arange(20.0, 70.01, 1.0)
    variants = {
        "fixed wl, plain weights": replace(cfg, tracking=False, nulling=False),
        "fixed wl, 1st-order projection": replace(cfg, tracking=False, q=1),
        "tracked, plain weights": replace(cfg, nulling=False),
        "tracked + projection (plan)": cfg,
    }
    res = {}
    for name, c in variants.items():
        c0 = c.noiseless()
        pop = enroll_population(devs, replace(c0, sigma_det=1e-4), seed=1, offsets=False)
        rng = np.random.default_rng(5)
        curves = []
        for d, r in zip(devs, pop.records):
            y = np.array([readout(d, T, r, c0, pop.mesh, pop.laser, rng, pop.m) for T in Ts])
            curves.append(np.abs(y - y[0]).reshape(len(Ts), -1) / pop.sigma_dev)
        curves = np.array(curves)  # (dev, T, numbers)
        res[name] = (Ts, curves, pop.sigma_dev)
        typ = np.median(curves, axis=(0, 2))
        log(f"  {name:32s} sigma_dev={pop.sigma_dev:.4f}  median max-change={np.median(curves.max(1)):.3f}"
            f"  95th pct={np.percentile(curves.max(1), 95):.3f}  worst={curves.max():.2f}"
            f"  (typical at 45C={typ[25]:.3f}, 70C={typ[-1]:.3f})")
    log("  notes: fixed ~8 (up to 30 for one number), tracked 0.14-0.16, tracked+proj 0.04-0.05")
    return res


def edge_error(devs, cfg):
    log("\n[3] Edge reading error over devices and temperatures")
    rng = np.random.default_rng(11)
    errs = []
    for d in devs:
        for T in np.arange(20, 71, 5.0):
            eL, eR, _ = find_edges(d, T, cfg, rng)
            # truth: noiseless half crossings, fine grid
            lam = np.arange(d.center(T) - 3, d.center(T) + 3, 0.0002)
            p = d.power(lam, T)
            core = np.abs(lam - d.center(T)) < 0.3 * d.w0
            h = 0.5 * p[core].mean()
            idx = np.flatnonzero(np.diff(np.sign(p - h)))
            tL, tR = lam[idx[0]], lam[idx[-1]]
            errs.append(((eL + eR) / 2 - (tL + tR) / 2) * 1e3)
    errs = np.array(errs)
    log(f"  center error: rms={np.sqrt(np.mean(errs**2)):.2f} pm, bias={errs.mean():+.2f} pm, std={errs.std():.2f} pm")
    log("  notes: 1.3 pm rms with 1.9 pm bias (shift vs true shift)")
    return errs


def hd_table(devs, pop, cfg, label="baseline", verbose=True):
    rng = np.random.default_rng(21)
    intra, inter, per_T = [], [], {}
    for d, r in zip(devs, pop.records):
        b0 = bits_of(pop, r, r.y_enr)
        for T in TEST_T:
            h = frac_hd(bits_of(pop, r, readout(d, T, r, cfg, pop.mesh, pop.laser, rng, pop.m)), b0)
            intra.append(h)
            per_T.setdefault(T, []).append(h)
    for i, (d, r) in enumerate(zip(devs, pop.records)):
        for j in rng.choice([k for k in range(len(devs)) if k != i], 10, replace=False):
            T = rng.choice(TEST_T)
            y = readout(devs[j], T, r, cfg, pop.mesh, pop.laser, rng, pop.m)
            inter.append(frac_hd(bits_of(pop, r, y), bits_of(pop, r, r.y_enr)))
    intra, inter = np.array(intra), np.array(inter)
    if verbose:
        log(f"  [{label}] intra mean={100 * intra.mean():.2f}% max={100 * intra.max():.1f}%   "
            f"inter mean={100 * inter.mean():.1f}% min={100 * inter.min():.1f}% max={100 * inter.max():.1f}%")
    return intra, inter, per_T


def tamper_cases(devs, pop, cfg):
    rng = np.random.default_rng(31)
    out = {}
    for kind in ("slide", "heat", "overlay", "scratch", "clone"):
        hs = []
        reps = 3 if kind == "clone" else 1
        for d, r in zip(devs, pop.records):
            for _ in range(reps):
                v = d.variant(kind, rng)
                T = rng.choice(TEST_T)
                y = readout(v, T, r, cfg, pop.mesh, pop.laser, rng, pop.m)
                hs.append(frac_hd(bits_of(pop, r, y), bits_of(pop, r, r.y_enr)))
        out[kind] = np.array(hs)
        log(f"  {kind:8s} trials={len(hs):4d} mean={100 * np.mean(hs):5.1f}% min={100 * np.min(hs):5.1f}% max={100 * np.max(hs):5.1f}%")
    return out


def sign_bit_vs_levels(devs, pop, cfg):
    rng = np.random.default_rng(41)
    h8, h1 = [], []
    for d, r in zip(devs, pop.records):
        v = d.variant("heat", rng)
        y = readout(v, T0, r, cfg, pop.mesh, pop.laser, rng, pop.m)
        h8.append(frac_hd(bits_of(pop, r, y), bits_of(pop, r, r.y_enr)))
        h1.append(np.mean(np.sign(y) != np.sign(r.y_enr)))
    log(f"  heat damage: 8 levels -> {100 * np.mean(h8):.1f}% of bits, sign bit -> {100 * np.mean(h1):.1f}%  (notes 13.0% vs 1.3%)")


def noise_formula(devs, pop, cfg):
    log("\n[7] Noise formula check at 20 C (one number)")
    rng = np.random.default_rng(51)
    d, r = devs[0], pop.records[0]
    for name, c in (("weight 0.2%", replace(cfg.noiseless(), sigma_w=0.002)),
                    ("detector 0.2%", replace(cfg.noiseless(), sigma_det=0.002)),
                    ("baseline", cfg)):
        ys = np.array([readout(d, T0, r, c, pop.mesh, pop.laser, rng, pop.m) for _ in range(150)])
        meas = ys.std(0).mean()
        x = d.power(r.c0 + r.pos, T0)
        xh = x / x.sum()
        pred = np.sqrt(c.sigma_w**2 * (xh**2).sum() + 2 * c.n_read * c.sigma_det**2 / x.sum() ** 2)
        log(f"  {name:14s} measured sigma_y={meas:.2e} ({meas / pop.sigma_dev:.3f} sigma_dev)  formula={pred:.2e} ({pred / pop.sigma_dev:.3f})")
    log("  notes: 4 % (weight) + 6 % (detector) ~ 7 %, simulation 8 %")


def main():
    style()
    log("STEP 1 - replication of the toy simulation in the notes")
    cfg = ReadoutConfig()
    # The notes quote "ripple about 8 %" and sigma_dev = 0.0068. With an 8 % rms
    # ripple this toy gives sigma_dev ~0.0051, so it is rescaled to 0.0068 for a
    # like-for-like replication. The literal 8 % case is reported in [4b].
    lit = [ToyPUF(i) for i in range(N_DEV)]
    p_lit = enroll_population(lit, cfg, seed=0, offsets=False)
    scale = 0.0068 / p_lit.sigma_dev
    tp = ToyParams(ripple_rms=0.08 * scale)
    log(f"  ripple calibrated to the notes' sigma_dev: 8 % -> {100 * tp.ripple_rms:.1f} % rms")
    devs = [ToyPUF(i, tp) for i in range(N_DEV)]
    worked_example()
    sens = sensitivity(devs, cfg)
    errs = edge_error(devs, cfg)

    log("\n[4] Full noisy readout, Hamming distances (144 bits = 6 challenges x 8 numbers x 3 bits)")
    pop = enroll_population(devs, cfg, seed=0)
    log(f"  sigma_dev = {pop.sigma_dev:.4f} of detected light (notes 0.0068); quant step = {pop.delta:.4f}")
    intra, inter, per_T = hd_table(devs, pop, cfg)
    log("  per temperature (mean intra HD): " + ", ".join(f"{T:.0f}C {100 * np.mean(v):.2f}%" for T, v in per_T.items()))
    log("\n[4b] Same readout on the literal 8 % rms ripple (sigma_dev smaller by 25 %)")
    p_l = enroll_population(lit, cfg, seed=0)
    log(f"  sigma_dev = {p_l.sigma_dev:.4f}")
    hd_table(lit, p_l, cfg, "literal 8 %")
    log("\n  tamper / clone placeholders (calibrated toy)")
    tam = tamper_cases(devs, pop, cfg)
    log("  notes: intra 0.1% (max 2.1), slide 0.5%, heat 13%, overlay 24%, scratch 39.9%, clone 34.7%, other 46.9%")

    log("\n[5] Noise sensitivity (mean / max intra HD)")
    sweep = {}
    for name, c in (("baseline", cfg), ("weight noise 1%", replace(cfg, sigma_w=0.01)),
                    ("laser 5 pm", replace(cfg, laser_pm=5.0)),
                    ("detector 1%", replace(cfg, sigma_det=0.01))):
        p2 = enroll_population(devs, c, seed=0)
        i2, _, _ = hd_table(devs, p2, c, name, verbose=False)
        sweep[name] = i2
        log(f"  {name:18s} mean={100 * i2.mean():5.2f}%  max={100 * i2.max():5.1f}%")
    log("  notes: 0.1/1.4, 6.6/11.1, 1.2/4.2, 13.6/18.8")

    log("\n[6] Heater table measured at one wavelength only")
    c1 = replace(cfg, table_follows_wl=False, lambda_cal_nm=1550.0)
    p1 = enroll_population(devs, c1, seed=0)
    rng = np.random.default_rng(61)
    for T in (45.0, 70.0):
        hs = [frac_hd(bits_of(p1, r, readout(d, T, r, c1, p1.mesh, p1.laser, rng, p1.m)), bits_of(p1, r, r.y_enr))
              for d, r in zip(devs, p1.records)]
        log(f"  {T:.0f} C: mean intra HD = {100 * np.mean(hs):.1f}%")
    log("  notes: 16.6 % at 45 C, 31 % at 70 C")
    sign_bit_vs_levels(devs, pop, cfg)
    noise_formula(devs, pop, cfg)

    # ---- figure ----------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    cols = [C5, C2, C1, C3]
    for (name, (Ts, cur, _)), col in zip(sens.items(), cols):
        ax[0].semilogy(Ts[1:], np.median(cur, axis=(0, 2))[1:], color=col, label=name)
    ax[0].axhline(0.25, color=INK2, ls=":", lw=1)
    ax[0].text(21, 0.28, "half quantization step", fontsize=7, color=INK2)
    ax[0].set(xlabel="PUF temperature (C)", ylabel="median |y(T)-y(20C)| / sigma_dev",
              title="Toy model: temperature sensitivity")
    ax[0].legend(fontsize=7)
    bins = np.linspace(0, 0.7, 71)
    ax[1].hist(intra, bins, color=C1, alpha=0.85, label="same device 20-70C", density=True)
    ax[1].hist(inter, bins, color=C3, alpha=0.7, label="different device", density=True)
    for k, col in (("heat", C2), ("clone", C4)):
        ax[1].hist(tam[k], bins, color=col, alpha=0.6, label=k, density=True)
    ax[1].set(xlabel="fractional Hamming distance (144 bits)", ylabel="density",
              title="Toy model: Hamming distances (replication)")
    ax[1].legend(fontsize=7)
    names = list(sweep)
    ax[2].bar(range(len(names)), [100 * sweep[n].mean() for n in names], color=C1)
    ax[2].set_xticks(range(len(names)), names, rotation=15, fontsize=8)
    ax[2].set(ylabel="mean intra HD (%)", title="Noise sensitivity (toy)")
    fig.tight_layout()
    fig.savefig(OUT / "step01_toy_replication.png")
    log(f"\nfigure: {OUT / 'step01_toy_replication.png'}")
    np.savez(OUT / "step01_results.npz", intra=intra, inter=inter, edge_err=errs,
             sigma_dev=pop.sigma_dev)
    log.save()


if __name__ == "__main__":
    main()
