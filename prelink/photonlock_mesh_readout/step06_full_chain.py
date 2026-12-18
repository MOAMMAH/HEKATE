"""
Step 6 - Full readout Monte Carlo on physics spectra, the noise budget, and
what the mesh buys over a plain digital readout.

  1. The blueprint at the notes' noise values on the CMT population vs the toy.
  2. Noise scale needed on the CMT population (all random terms x f).
  3. Digital baseline: one PD digitizes the 64 powers, the FPGA applies W.
  4. Detector-gain drift, laser RIN, laser power ripple, drift during a
     challenge - with and without chopping (+w / -w) each row.
  5. Protocol: the notes enroll offsets for fixed challenges. With a fresh
     nonce per session the verifier must PREDICT y from the stored spectrum;
     the mesh's unknown repeatable error then no longer cancels.
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from common import (C1, C2, C3, C4, C5, INK2, OUT, T0, CDCDevice, Log, ReadoutConfig, ToyParams,
                    ToyPUF, bits_of, center_offsets, enroll_population, frac_hd, quantize, readout,
                    style)

log = Log("step06")
TEMPS = tuple(float(t) for t in np.arange(20, 71, 5))
TEST_T = (20.0, 25.0, 35.0, 45.0, 55.0, 65.0, 70.0)
N_DEV = 32


def hd(devs, pop, cfg, n_inter=6, seed=21, test_T=TEST_T, protocol="A"):
    """Intra (all devices x test temps) and inter Hamming distances.

    protocol A: offsets from the reader's own enrollment readouts (notes).
    protocol B: verifier predicts y = W x_hat_enrolled (fresh nonce model).
    """
    rng = np.random.default_rng(seed)
    intra, inter = [], []
    refs = []
    for r in pop.records:
        if protocol == "A":
            y_ref, off = r.y_enr, r.offsets
        else:
            y_ref = r.W.reshape(-1, r.pos.size) @ r.Xenr[T0]
            y_ref = y_ref.reshape(r.W.shape[:-1])
            off = center_offsets(y_ref, pop.delta)
        refs.append((y_ref, off))
    for i, (d, r) in enumerate(zip(devs, pop.records)):
        y_ref, off = refs[i]
        b0 = quantize(y_ref, off, pop.delta).ravel()
        for T in test_T:
            y = readout(d, T, r, cfg, pop.mesh, pop.laser, rng, pop.m)
            intra.append(frac_hd(quantize(y, off, pop.delta).ravel(), b0))
        for j in rng.choice([k for k in range(len(devs)) if k != i], n_inter, replace=False):
            y = readout(devs[j], rng.choice(test_T), r, cfg, pop.mesh, pop.laser, rng, pop.m)
            inter.append(frac_hd(quantize(y, off, pop.delta).ravel(), b0))
    return np.array(intra), np.array(inter)


def noise_sigma(devs, pop, cfg, n=40, seed=3):
    """Std of y over repeats at T0 (device 0..3), units of sigma_dev."""
    rng = np.random.default_rng(seed)
    out = []
    for d, r in list(zip(devs, pop.records))[:4]:
        ys = np.array([readout(d, T0, r, cfg, pop.mesh, pop.laser, rng, pop.m) for _ in range(n)])
        out.append(ys.std(0).mean())
    return float(np.mean(out) / pop.sigma_dev)


def scaled(cfg, f):
    return replace(cfg, sigma_det=cfg.sigma_det * f, sigma_w=cfg.sigma_w * f, laser_pm=cfg.laser_pm * f)


def main():
    style()
    log("STEP 6 - full chain on the CMT population, noise budget, digital baseline")
    cmt = [CDCDevice("base", i, TEMPS) for i in range(N_DEV)]
    toy = [ToyPUF(i, ToyParams(ripple_rms=0.107)) for i in range(N_DEV)]
    cfg = ReadoutConfig()
    cfg_c = replace(cfg, track_method="centroid")  # CMT bands need the centroid tracker (step 4)
    CF = {"toy": cfg, "CMT": cfg_c}

    log("\n[1] Blueprint at the notes' noise values (detector 0.2 %, weight 0.2 % random + 1 % repeatable, laser 1 pm)")
    pops = {}
    hd_stats = {}
    for name, devs in (("toy", toy), ("CMT", cmt)):
        pop = enroll_population(devs, CF[name], seed=0)
        pops[name] = pop
        ns = noise_sigma(devs, pop, CF[name])
        i, e = hd(devs, pop, CF[name])
        per_dev = i.reshape(len(devs), -1).mean(1)
        bs = [np.mean(np.random.default_rng(k).choice(per_dev, per_dev.size)) for k in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        log(f"  {name:4s}: sigma_dev={pop.sigma_dev:.5f}  noise per number={ns:.3f} sigma_dev  "
            f"intra mean {100 * i.mean():5.2f}% (95% CI over devices {100 * lo:.2f}-{100 * hi:.2f}%, max {100 * i.max():4.1f}%)  "
            f"inter mean {100 * e.mean():4.1f}%")
        hd_stats[f"{name}_mean"] = i.mean()
        hd_stats[f"{name}_p99"] = np.percentile(i, 99)
        hd_stats[f"{name}_max"] = i.max()
    np.savez(OUT / "step06_results.npz", **hd_stats)

    log("\n[2] Noise scale f needed on the CMT population (sigma_det, sigma_w, laser_pm all x f)")
    fs = (1.0, 0.5, 0.25, 0.12, 0.06)
    curve = {"toy": [], "CMT": []}
    for f in fs:
        line = f"  f={f:5.2f} (det {100 * cfg.sigma_det * f:.3f}%, w {100 * cfg.sigma_w * f:.3f}%, laser {cfg.laser_pm * f:.2f} pm):"
        for name, devs in (("toy", toy), ("CMT", cmt)):
            c = scaled(CF[name], f)
            pop = enroll_population(devs, c, seed=0)
            i, _ = hd(devs, pop, c, n_inter=1)
            curve[name].append(i.mean())
            line += f"  {name} intra {100 * i.mean():5.2f}%"
        log(line)

    log("\n[3] Digital baseline (1 PD, 64 digitized powers, exact weights in the FPGA)")
    for name, devs in (("toy", toy), ("CMT", cmt)):
        for f in (1.0, 0.25):
            c = replace(scaled(CF[name], f), mode="digital")
            pop = enroll_population(devs, c, seed=0)
            i, e = hd(devs, pop, c)
            log(f"  {name:4s} f={f:4.2f}: noise/number {noise_sigma(devs, pop, c):.3f} sigma_dev, intra {100 * i.mean():5.2f}%, inter {100 * e.mean():4.1f}%")

    log("\n[4] Reader drifts after enrollment (toy at f=1; CMT at f=0.25)")
    cases = [
        ("detector gain ratio +0.3 %", dict(gain_mismatch=0.003)),
        ("detector gain ratio +1 %", dict(gain_mismatch=0.01)),
        ("laser step-to-step power 0.1 %", dict(laser_rin=0.001)),
        ("laser step-to-step power 0.5 %", dict(laser_rin=0.005)),
        ("PUF slides 2 pm during challenge", dict(drift_pm=2.0)),
        ("PUF slides 8 pm (0.1 K) during challenge", dict(drift_pm=8.0)),
    ]
    for name, devs, f in (("toy", toy, 1.0), ("CMT", cmt, 0.25)):
        base = scaled(CF[name], f)
        pop = enroll_population(devs, base, seed=0)  # enrolled before the drift
        for lab, kw in cases:
            for chop in (False, True):
                c = replace(base, differential=chop, **kw)
                if chop:
                    popc = enroll_population(devs, replace(base, differential=True), seed=0)
                else:
                    popc = pop
                i, _ = hd(devs, popc, c, n_inter=1)
                log(f"  {name:4s} {lab:42s} {'chopped' if chop else 'plain  '}: intra {100 * i.mean():5.2f}%")

    log("\n[5] Fresh nonce: verifier predicts y from the stored spectrum (protocol B)")
    for name, devs, f in (("toy", toy, 1.0), ("CMT", cmt, 0.25)):
        for known in (True, False):
            c = replace(scaled(CF[name], f), cal_known=known)
            pop = enroll_population(devs, c, seed=0)
            iA, _ = hd(devs, pop, c, n_inter=1, protocol="A")
            iB, eB = hd(devs, pop, c, n_inter=3, protocol="B")
            log(f"  {name:4s} mesh error {'known  ' if known else 'unknown'}: protocol A intra {100 * iA.mean():5.2f}%, "
                f"protocol B intra {100 * iB.mean():5.2f}% (inter {100 * eB.mean():4.1f}%)")
        c = replace(scaled(CF[name], f), cal_err=0.002, cal_known=False)
        pop = enroll_population(devs, c, seed=0)
        iB, _ = hd(devs, pop, c, n_inter=1, protocol="B")
        log(f"  {name:4s} repeatable error 0.2 % unknown: protocol B intra {100 * iB.mean():5.2f}%")

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(fs, 100 * np.maximum(curve["toy"], 1e-3), "s-", color=INK2, label="toy (notes)")
    ax[0].loglog(fs, 100 * np.maximum(curve["CMT"], 1e-3), "o-", color=C1, label="CMT physics")
    ax[0].axhline(1.0, color=C5, ls="--", lw=1)
    ax[0].invert_xaxis()
    ax[0].set(xlabel="noise scale f (1 = notes' values)", ylabel="mean intra HD (%)",
              title="Noise budget: toy vs physics")
    ax[0].legend(fontsize=7)
    i_t, e_t = hd(toy, pops["toy"], cfg)
    i_c, e_c = hd(cmt, pops["CMT"], cfg_c)
    bins = np.linspace(0, 0.7, 57)
    ax[1].hist(i_t, bins, color=INK2, alpha=0.5, label="toy intra", density=True)
    ax[1].hist(i_c, bins, color=C1, alpha=0.6, label="CMT intra", density=True)
    ax[1].hist(e_c, bins, color=C3, alpha=0.5, label="CMT inter", density=True)
    ax[1].set(xlabel="fractional HD (144 bits)", title="At the notes' noise values")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "step06_full_chain.png")
    log(f"\nfigure: {OUT / 'step06_full_chain.png'}")
    log.save()


if __name__ == "__main__":
    main()
