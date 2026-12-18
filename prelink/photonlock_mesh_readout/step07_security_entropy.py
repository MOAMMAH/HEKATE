"""
Step 7 - How many secret bits are there, and who can get them?

  1. Information: every number is y = w . x_hat with x_hat a 64-point spectrum
     that has only a few independent dimensions. Gaussian estimate of the
     mutual information between the enrolled and the re-read numbers, vs the
     number of numbers read (8 per challenge). This bounds the key length.
  2. Linearity: W is public (from the nonce). An attacker who sees K
     numbers (leaked y, or bits + public offsets) solves for x_hat and predicts
     the bits of any fresh nonce.
  3. Chosen weights: whoever controls the FPGA sets W and reads x_hat directly
     ("the raw spectrum is never digitized" does not hold against firmware).
  4. Helper data: per-number offsets are public and equal y mod delta.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from dataclasses import replace

from common import (C1, C2, C3, C5, INK2, OUT, T0, CDCDevice, Log, ReadoutConfig, ToyParams,
                    ToyPUF, center_offsets, enroll_population, nonce_rows, quantize, readout,
                    style)

log = Log("step07")
TEMPS = tuple(float(t) for t in np.arange(20, 71, 5))


def gaussian_mi(Sx, Wall, sig_n, Ks):
    """I(y_enrolled ; y_read) for y = W x + n, n iid N(0, sig_n^2), bits."""
    out = []
    for K in Ks:
        W = Wall[:K]
        Sy = W @ Sx @ W.T
        ev = np.clip(np.linalg.eigvalsh(Sy), 0, None)
        # enrolled (averaged, ~noise-free) vs read (one noise draw)
        out.append(0.5 * np.sum(np.log2(1 + ev / sig_n**2)))
    return np.array(out)


def make_W(rec, cfg, n_rows):
    rows = []
    k = 1000
    while len(rows) * cfg.n_rows < n_rows:
        rows.append(nonce_rows(rec, cfg, k))
        k += 1
    return np.vstack(rows)[:n_rows]


def main():
    style()
    log("STEP 7 - information content and attacks")
    cfg = ReadoutConfig()
    Ks = np.array([8, 16, 24, 48, 96, 192, 384])

    log("\n[1] Mutual information between enrolled and re-read numbers (Gaussian model)")
    log("    population covariance from many devices; noise per number from step 6")
    toy_pop = [ToyPUF(i, ToyParams(ripple_rms=0.107)) for i in range(400)]
    p_toy = enroll_population(toy_pop[:40], cfg.noiseless(), seed=0, offsets=False)
    r0 = p_toy.records[0]
    lam_rel = r0.pos
    X = []
    for d in toy_pop:
        lam = d.c0 + lam_rel * (d.w0 / r0.w0)
        x = d.power(lam, T0)
        X.append(x / x.sum())
    X = np.array(X)
    Sx_toy = np.cov(X.T)
    W = make_W(r0, cfg, Ks.max())
    sig = np.sqrt(np.median(np.diag(W @ Sx_toy @ W.T)))
    ev = np.linalg.eigvalsh(Sx_toy)[::-1]
    pr = ev.sum() ** 2 / (ev**2).sum()
    log(f"  toy (400 devices): participation ratio of x_hat covariance = {pr:.1f}, "
        f"dims for 95 % = {np.searchsorted(np.cumsum(ev) / ev.sum(), 0.95) + 1}")
    res = {}
    for lab, nf in (("noise 0.08 sigma (notes)", 0.08), ("noise 0.3 sigma", 0.3), ("noise 1 sigma", 1.0)):
        mi = gaussian_mi(Sx_toy, W, nf * sig, Ks)
        res[("toy", lab)] = mi
        log(f"  toy, {lab:26s}: " + ", ".join(f"{k} nums {m:5.0f} b" for k, m in zip(Ks, mi)))
    cmt = [CDCDevice("base", i, TEMPS) for i in range(32)]
    p_c = enroll_population(cmt, replace(cfg, track_method="centroid").noiseless(), seed=0, offsets=False)
    Xc = np.array([r.Xenr[T0] for r in p_c.records])
    Sx_c = np.cov(Xc.T)
    evc = np.linalg.eigvalsh(Sx_c)[::-1]
    prc = evc.sum() ** 2 / (evc**2).sum()
    Wc = make_W(p_c.records[0], cfg, Ks.max())
    sigc = np.sqrt(np.median(np.diag(Wc @ Sx_c @ Wc.T)))
    log(f"  CMT (32 devices, rank <= 31): participation ratio {prc:.1f}, dims for 95 % = "
        f"{np.searchsorted(np.cumsum(evc) / evc.sum(), 0.95) + 1}")
    for lab, nf in (("noise 0.08 sigma", 0.08), ("noise 0.3 sigma", 0.3), ("noise 1 sigma", 1.0)):
        mi = gaussian_mi(Sx_c, Wc, nf * sigc, Ks)
        res[("CMT", lab)] = mi
        log(f"  CMT, {lab:26s}: " + ", ".join(f"{k} nums {m:5.0f} b" for k, m in zip(Ks, mi)))
    log("  (Gaussian estimate of the information shared by enrollment and readout: an upper bound on key bits")
    log("   for a Gaussian secret. The CMT covariance comes from 32 devices (rank <= 31), so the CMT figure")
    log("   itself may be an underestimate of that bound.)")

    pop = enroll_population(toy_pop[:40], cfg, seed=0)
    rng = np.random.default_rng(7)
    inter = []
    for i, r in enumerate(pop.records):
        b0 = quantize(r.y_enr, r.offsets, pop.delta).ravel()
        for j in rng.choice([k for k in range(40) if k != i], 10, replace=False):
            y = readout(toy_pop[j], T0, r, cfg, pop.mesh, pop.laser, rng, pop.m)
            inter.append(np.mean(quantize(y, r.offsets, pop.delta).ravel() != b0))
    inter = np.array(inter)
    dof = inter.mean() * (1 - inter.mean()) / inter.var()
    log(f"  toy inter-HD mean {inter.mean():.3f}, std {inter.std():.3f} -> degrees of freedom {dof:.0f} (of 144 bits)")

    log("\n[2] Linear modeling attack: attacker learns K numbers (W public), predicts a fresh 48-number set")
    log("    averaged over 6 devices x 3 fresh test sets; prior = other devices of the same design")
    Ks_att = (8, 16, 24, 48, 96, 192)
    pops_att = {"toy": (toy_pop[:40], pop, X[40:], cfg)}
    cfg_c = replace(cfg, track_method="centroid")
    p_cn = enroll_population(cmt, cfg_c, seed=0)
    Xc_all = np.array([rr.Xenr[T0] for rr in p_cn.records])
    pops_att["CMT"] = (cmt, p_cn, Xc_all, cfg_c)
    att = {}
    for name, (devs_a, pop_a, Xprior, c_a) in pops_att.items():
        acc = {(K, mode): [] for K in Ks_att for mode in ("y", "bits")}
        for di in range(6):
            r = pop_a.records[di]
            d = devs_a[di]
            prior = np.delete(Xprior, di, axis=0) if name == "CMT" else Xprior
            mu, Cp = prior.mean(0), np.cov(prior.T) + 1e-12 * np.eye(prior.shape[1])
            if name == "CMT":
                mu = mu - pop_a.m  # the reader reports y - w~.m
            Wpub = make_W(r, c_a, 192 + 3 * 48)
            y_all = np.array([readout(d, T0, r, c_a, pop_a.mesh, pop_a.laser, rng, pop_a.m, W=Wpub[k:k + 8][None])
                              for k in range(0, Wpub.shape[0], 8)]).reshape(-1)
            for ts in range(3):
                test = slice(192 + 48 * ts, 192 + 48 * (ts + 1))
                off_t = center_offsets(y_all[test], pop_a.delta)
                b_true = quantize(y_all[test], off_t, pop_a.delta)
                for K in Ks_att:
                    A = Wpub[:K]
                    for mode in ("y", "bits"):
                        noise = (0.08 * pop_a.sigma_dev) ** 2 + (pop_a.delta**2 / 12 if mode == "bits" else 0)
                        G = lambda o: mu + Cp @ A.T @ np.linalg.solve(A @ Cp @ A.T + noise * np.eye(K), o - A @ mu)  # noqa: E731
                        if mode == "y":
                            xh = G(y_all[:K])
                        else:
                            off = center_offsets(y_all[:K], pop_a.delta)
                            lv = np.floor((y_all[:K] - off) / pop_a.delta)
                            obs0 = off + pop_a.delta * (lv + 0.5)
                            per = 8 * pop_a.delta
                            xh = mu.copy()
                            for _ in range(10):
                                obs = obs0 + per * np.round((A @ xh - obs0) / per)
                                xh = G(obs)
                        acc[(K, mode)].append(np.mean(quantize(Wpub[test] @ xh, off_t, pop_a.delta) == b_true))
        att[name] = acc
        for K in Ks_att:
            a_y, a_b = np.array(acc[(K, "y")]), np.array(acc[(K, "bits")])
            log(f"  {name:4s} K={K:3d}: from y {100 * a_y.mean():5.1f}% (min {100 * a_y.min():4.1f}%), "
                f"from bits+offsets {100 * a_b.mean():5.1f}% (min {100 * a_b.min():4.1f}%)")
    log("  (50 % = no knowledge; the fresh set's helper offsets are public in the attack)")
    r, d = pop.records[0], toy_pop[0]
    Wpub = make_W(r, cfg, 400)
    test = slice(352, 400)
    y_t = np.array([readout(d, T0, r, cfg, pop.mesh, pop.laser, rng, pop.m, W=Wpub[k:k + 8][None])
                    for k in range(352, 400, 8)]).reshape(-1)
    off_t = center_offsets(y_t, pop.delta)
    b_true = quantize(y_t, off_t, pop.delta)

    log("\n[3] Chosen-weight attack (FPGA/firmware control): 64 Hadamard-like sweeps")
    from scipy.linalg import hadamard
    H = hadamard(64).astype(float)[1:]  # drop the all-ones row
    H = 0.9 * H
    yh = np.array([readout(d, T0, r, cfg, pop.mesh, pop.laser, rng, pop.m, W=H[k:k + 9][None]) for k in range(0, 63, 9)]).ravel()
    # the reader reports y - w~.m, so the sweeps give z = x_hat - m (sum z = 0)
    A = np.vstack([H, np.ones(64)])
    zr = np.linalg.lstsq(A, np.r_[yh, 0.0], rcond=None)[0]
    z_true = r.Xenr[T0] - pop.m
    y_pred = Wpub[test] @ zr
    acc = np.mean(quantize(y_pred, off_t, pop.delta) == b_true)
    log(f"  one pass of 63 sweeps: device-specific spectrum x_hat - m recovered with rms error "
        f"{np.sqrt(np.mean((zr - z_true) ** 2)) / z_true.std():.3f} of its spread; fresh-challenge bits predicted {100 * acc:.1f}% correct")
    log("  -> the analog integration hides x_hat only from someone who cannot choose W")

    log("\n[4] Helper data: public offsets o = y_enrolled mod delta")
    nb = []
    for sn in (0.05, 0.08, 0.15):
        # MI between y (sd 1) and (y + n) mod delta, delta = 0.5, numeric
        ys = rng.normal(size=400000)
        o = np.mod(ys + sn * rng.normal(size=ys.size), 0.5)
        Hy, _ = np.histogram(o, bins=50, range=(0, 0.5))
        p = Hy / Hy.sum()
        h_o = -np.sum(p * np.log2(p + 1e-12)) + np.log2(0.5 / 50)
        h_on = 0.5 * np.log2(2 * np.pi * np.e * (sn / np.sqrt(3)) ** 2)  # enrolled from 3 averages
        nb.append(max(0.0, h_o - h_on))
        log(f"  enrolled-y noise {sn:.2f} sigma: one offset reveals ~{nb[-1]:.1f} bits about y")
    log(f"  48 numbers -> ~{48 * nb[1]:.0f} bits of public information about a secret with the capacity in [1];")
    log("  (information about the fractional part of each y, not directly key bits; no offset-only attack was run.")
    log("   Because the 48 numbers are linear in the same few dimensions, these leaks act on the same x_hat.)")

    log("\n[5] Fuzzy-extractor cost vs available information (code-offset, BCH-like: ~t*log2(n+1) bits leaked)")
    from scipy.stats import binom
    k48 = int(np.where(Ks == 48)[0][0])
    mi48 = {n: res[(n, lab)][k48] for (n, lab) in res if "0.08" in lab}
    st = np.load(OUT / "step06_results.npz")
    fe = {}
    for name in ("toy", "CMT"):
        for stat in ("mean", "p99", "max"):
            p_bit = max(float(st[f"{name}_{stat}"]), 1e-4)
            n = 144
            t = next(t for t in range(n) if binom.sf(t, n, p_bit) < 1e-6)
            leak = t * int(np.ceil(np.log2(n + 1)))
            fe[(name, stat)] = (p_bit, t, leak)
            log(f"  {name:4s} {stat:4s} bit error {100 * p_bit:4.2f}%: correct t={t:2d} of {n} at 1e-6 failure -> "
                f"~{leak:3d} bits helper leakage vs ~{mi48[name]:.0f} bits of information in the 48 numbers "
                f"-> residual <= {max(0, mi48[name] - leak):.0f} bits")
    log("  -> per 6-challenge set, the residual key is well under 128 bits even before the offset leakage;")
    log("     a 128-bit credential needs several sets (or devices) combined, budgeted at the worst-case error rate.")

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for ((k, lab), mi), col in zip(res.items(), (INK2, C2, C5, C1, C3, C5)):
        ax[0].semilogx(Ks, mi, "o-" if k == "CMT" else "s--", ms=3, color=col, label=f"{k}: {lab}")
    ax[0].axhline(128, color=INK2, ls=":", lw=1)
    ax[0].text(9, 133, "128-bit credential", fontsize=7, color=INK2)
    ax[0].set(xlabel="numbers read (8 per challenge)", ylabel="mutual information (bits)", title="Information in the readout")
    ax[0].legend(fontsize=6)
    ax[1].bar(["bits / challenge set", "Daugman DoF"], [144, dof], color=[C1, C3])
    ax[1].set(ylabel="count", title="Nominal vs independent bits (toy)")
    fig.tight_layout()
    fig.savefig(OUT / "step07_security.png")
    log(f"\nfigure: {OUT / 'step07_security.png'}")
    log.save()


if __name__ == "__main__":
    main()
