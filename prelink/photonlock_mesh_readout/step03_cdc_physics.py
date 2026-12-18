"""
Step 3 - Is the toy PUF a fair stand-in for a real contra-DC?

The notes' toy has a flat 3 nm band with ~8 % in-band ripple (features ~0.1 nm)
and ~16 independent values per port. This step replaces it with the repo's
coupled-mode transfer-matrix model (puf/puf_model.py: index, coupling and
period disorder along the grating) and measures, for several grating
strengths, lengths and disorder levels:

  * band width, edge sharpness, side-lobe level
  * in-band ripple (the device-specific signal the readout weights)
  * sigma_dev: the spread of y = w . x_hat between devices for random weights
  * where along the readout window the device information sits
  * independent dimensions of x_hat over the population (PCA)
  * whether "through port" or "other end" readings add information (Sec. 7)

Run with --generate first (or just run; missing spectra are computed and cached
in out/cache, ~20 min on 6 cores for everything the later steps use).
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import (C1, C2, C3, C4, C5, INK2, OUT, SHIFT_NM_PER_K, T0, Log, ensure_cdc,
                    load_cdc, style)

log = Log("step03")

N_POP = 32  # base population (notes: 40; 32 keeps the CMT run short)
BASE_TEMPS = tuple(float(t) for t in np.arange(20, 71, 5))
SWEEP = [  # (name, label)
    ("L2.0_k0.15_s1.0", "L=2 mm, weak coupling"),
    ("base", "L=2 mm, baseline (3 nm band)"),
    ("L2.0_k0.60_s1.0", "L=2 mm, strong coupling"),
    ("L1.0_k0.30_s1.0", "L=1 mm"),
    ("L0.5_k0.60_s1.0", "L=0.5 mm, strong coupling"),
    ("L2.0_k0.30_s0.5", "L=2 mm, half disorder"),
    ("L2.0_k0.30_s2.0", "L=2 mm, double disorder"),
]
N_SWEEP = 20
THERMAL_DEVS = tuple(range(6))
GRADS = (0.1, 0.3, 1.0)


SWEEP_WIN = {"L2.0_k0.15_s1.0": (1546.5, 1554.0), "L2.0_k0.60_s1.0": (1543.5, 1557.0),
             "L0.5_k0.60_s1.0": (1542.0, 1558.0)}


def jobs_all():
    j = []
    for d in range(N_POP):
        for T in BASE_TEMPS:
            j.append(("base", d, T, None, None, 2.5))
        j.append(("base", d, T0, {"reverse": True}, None, 2.5))
    for d in THERMAL_DEVS:
        for g in GRADS:
            for T in (20.0, 45.0, 70.0):
                j.append(("base", d, T, {"grad_K": g}, None, 2.5))
        for T in (20.0, 45.0, 70.0):
            j.append(("base", d, T, {"dndt_ratio2": 1.1}, None, 2.5))
    for name, _ in SWEEP:
        if name == "base":
            continue
        for d in range(N_SWEEP):
            j.append((name, d, T0, None, SWEEP_WIN.get(name, (1546.0, 1555.0)), 3.0))
    return j


def band_metrics(wl, P):
    pk = np.percentile(P, 99.5)
    i0 = int(np.argmax(P))
    a = b = i0
    while a > 0 and P[a - 1] > pk / 2:
        a -= 1
    while b < P.size - 1 and P[b + 1] > pk / 2:
        b += 1
    core = slice(a + (b - a) // 5, b - (b - a) // 5)
    plat = P[core].mean()
    h = plat / 2
    # interpolated half crossings
    eL = np.interp(h, [P[a - 1], P[a]], [wl[a - 1], wl[a]])
    eR = np.interp(h, [P[b + 1], P[b]], [wl[b + 1], wl[b]])
    ripple = P[core].std() / plat
    # 10-90 % edge width (left edge)
    left = slice(max(0, a - 200), a + 200)
    w10 = wl[left][np.argmax(P[left] > 0.1 * plat)]
    w90 = wl[left][np.argmax(P[left] > 0.9 * plat)]
    out = (wl < eL - 0.3) | (wl > eR + 0.3)
    sl = 10 * np.log10(P[out].max() / plat)
    ncross = int(np.sum(np.diff(np.sign(P - 0.5 * pk)) != 0))
    core = P > 0.9 * pk
    return dict(eL=eL, eR=eR, fwhm=eR - eL, plateau=plat, ripple=ripple,
                edge_pm=(w90 - w10) * 1e3, sidelobe_dB=sl, ncross=ncross,
                core_nm=core.sum() * (wl[1] - wl[0]))


def readout_vectors(name, devs, T=T0, variant=None, port="drop", margin=0.3, n=64):
    X, M = [], []
    for d in devs:
        s = load_cdc(name, d, T, variant)
        P = np.abs(s["B2"]) ** 2
        m = band_metrics(s["wl"], P)
        lam = np.linspace(m["eL"] - margin, m["eR"] + margin, n)
        src = P if port == "drop" else np.abs(s["F1"]) ** 2
        x = np.interp(lam, s["wl"], src)
        X.append(x / x.sum())
        M.append(m)
    return np.array(X), M


def population_stats(X, n_w=4000, seed=0):
    m = X.mean(0)
    C = np.vstack([m, np.ones(X.shape[1])])
    Qm = np.linalg.qr(C.T)[0]
    G = np.random.default_rng(seed).normal(size=(n_w, X.shape[1]))
    G = np.array([np.convolve(g, (0.25, 0.5, 0.25), mode="same") for g in G])
    U = G - (G @ Qm) @ Qm.T
    W = 0.9 * U / np.abs(U).max(1, keepdims=True)
    sig = np.median((X @ W.T).std(0))
    Xc = X - m
    ev = np.linalg.svd(Xc, compute_uv=False) ** 2
    ev = ev / ev.sum()
    pr = 1.0 / np.sum(ev**2)
    n95 = int(np.searchsorted(np.cumsum(ev), 0.95) + 1)
    return dict(sigma_dev=sig, pr=pr, n95=n95, ev=ev, per_pos_std=X.std(0) / m)


def main(generate_only=False):
    style()
    log("STEP 3 - physics contra-DC (repo CMT model) vs the toy assumptions")
    ensure_cdc(jobs_all(), log=log)
    if generate_only:
        log.save()
        return

    log("\n[1] Band shape and device information vs grating design (20 devices each, T0)")
    log("    config                          core>90% nm  half-level crossings  core ripple  sigma_dev   PCA PR / n95")
    stats = {}
    for name, label in SWEEP:
        X, M = readout_vectors(name, range(N_SWEEP))
        st = population_stats(X)
        stats[name] = (X, M, st)
        f = np.median([m["core_nm"] for m in M])
        nc = np.median([m["ncross"] for m in M])
        r = np.median([m["ripple"] for m in M])
        log(f"    {label:32s} {f:8.2f}      {nc:8.0f}            {100 * r:6.2f} %      {st['sigma_dev']:.5f}   {st['pr']:5.1f} / {st['n95']}")
    log("    toy model (notes)                    ~2.8             2                 8 %         0.0068    ~16 dims")
    log("    (readout vectors here: 64 points over the half-max span +-0.3 nm, which for fringed bands is ill-defined;")
    log("     the CMT readout in steps 5-6 uses the centroid tracker and a fixed +-1.8 nm window)")

    log("\n[2] Do the through port or the other end of the grating add information? (32 devices)")
    # Raw powers on the same 64 wavelengths per device (drop-port window), no normalization.
    P = {k: [] for k in ("drop", "thru", "back", "absorb", "other")}
    for d in range(N_POP):
        s = load_cdc("base", d, T0)
        r = load_cdc("base", d, T0, {"reverse": True})
        m = band_metrics(s["wl"], np.abs(s["B2"]) ** 2)
        lam = np.linspace(m["eL"] - 0.3, m["eR"] + 0.3, 64)
        g = lambda arr: np.interp(lam, s["wl"], np.abs(arr) ** 2)  # noqa: E731
        tot = g(s["B1"]) + g(s["B2"]) + g(s["F1"]) + g(s["F2"])
        P["drop"].append(g(s["B2"]))
        P["thru"].append(g(s["F1"]))
        P["back"].append(np.interp(lam, r["wl"], np.abs(r["B2"]) ** 2))
        P["absorb"].append(1 - tot)
        P["other"].append(g(s["B1"]) + g(s["F2"]))
    P = {k: np.array(v) for k, v in P.items()}
    sd, st_, sb = (population_stats(P[k]) for k in ("drop", "thru", "back"))
    log(f"    (raw-power vectors, relative comparison only) projected spread: drop {sd['sigma_dev']:.5f}, thru {st_['sigma_dev']:.5f}, other end {sb['sigma_dev']:.5f}")
    dev_std = {k: P[k].std(0).mean() for k in P}
    log(f"    energy: thru = 1 - drop - absorbed - (B1 + F2). Device-to-device std (mean over the 64 points):")
    log(f"      drop {dev_std['drop']:.4f}, thru {dev_std['thru']:.4f}, absorbed {dev_std['absorb']:.4f} "
        f"(mean absorbed {100 * P['absorb'].mean():.1f} %), B1+F2 {dev_std['other']:.4f}")
    nd = P["thru"] - (1 - P["drop"])
    log(f"      the part of the thru port NOT fixed by the drop port, -(absorbed + B1 + F2), has std {nd.std(0).mean():.4f}"
        f" = {nd.std(0).mean() / dev_std['drop']:.2f} x the drop port's")
    bd = P["back"] - P["drop"]
    log(f"      other end minus front: std {bd.std(0).mean():.4f} = {bd.std(0).mean() / dev_std['drop']:.2f} x the drop port's "
        f"(0 for a lossless grating wherever it acts as a 2-port)")

    def loo_r2(A, B, k=8, lam=1e-6):
        """Leave-one-device-out ridge prediction of B from A's top-k PCA scores."""
        n = A.shape[0]
        err = tot = 0.0
        for i in range(n):
            tr = np.arange(n) != i
            Am, Bm = A[tr].mean(0), B[tr].mean(0)
            U = np.linalg.svd(A[tr] - Am, full_matrices=False)[2][:k]
            Z = (A[tr] - Am) @ U.T
            coef = np.linalg.solve(Z.T @ Z + lam * np.eye(k), Z.T @ (B[tr] - Bm))
            pred = Bm + ((A[i] - Am) @ U.T) @ coef
            err += ((B[i] - pred) ** 2).sum()
            tot += ((B[i] - Bm) ** 2).sum()
        return 1 - err / tot

    rng = np.random.default_rng(0)
    beyond = {}
    for name, B in (("thru port", P["thru"]), ("other end", P["back"])):
        r2 = loo_r2(P["drop"], B)
        null = np.mean([loo_r2(P["drop"], B[rng.permutation(N_POP)]) for _ in range(10)])
        resid = B - (1 - P["drop"]) if name == "thru port" else B - P["drop"]
        nd_r2 = loo_r2(P["drop"], resid)
        beyond[name] = (r2, null, nd_r2, resid.std(0).mean() / dev_std["drop"])
        log(f"    {name}: leave-one-out R^2 from the drop port = {r2:.3f} (shuffled-device null {null:.3f}); "
            f"R^2 of its part beyond the drop port = {nd_r2:.3f}")
    for name, (r2, null, nd_r2, ratio) in beyond.items():
        new_frac = ratio * np.sqrt(max(0.0, 1 - max(nd_r2, 0.0)))
        log(f"    -> {name}: unpredictable part has {new_frac:.2f} x the drop port's device spread "
            f"({'small' if new_frac < 0.2 else 'a useful amount of'} extra device information)")
    log("       Reciprocity fixes the thru port (same from both ends) but not the reflection: with 5 dB/cm loss the")
    log("       multi-pass fringes in the shoulders differ between the two ends. Lossless, 2-port: identical.")
    log("       (the other-end gain depends on the loss value, which is the repo default, not PDK data)")

    # ---- figures ------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    s = load_cdc("base", 0, T0)
    P = np.abs(s["B2"]) ** 2
    ax[0, 0].plot(s["wl"], 10 * np.log10(P + 1e-9), color=C1, lw=0.8, label="CMT device 0 (drop)")
    s1 = load_cdc("base", 1, T0)
    ax[0, 0].plot(s1["wl"], 10 * np.log10(np.abs(s1["B2"]) ** 2 + 1e-9), color=C2, lw=0.8, label="CMT device 1")
    from common import ToyPUF, ToyParams
    toy = ToyPUF(0, ToyParams(ripple_rms=0.107))
    wl = np.linspace(1545, 1555, 4000)
    ax[0, 0].plot(wl, 10 * np.log10(toy.power(wl, T0) + 1e-9), color=INK2, lw=0.7, alpha=0.7, label="toy (notes)")
    ax[0, 0].set(xlim=(1546, 1554), ylim=(-30, 2), xlabel="wavelength (nm)", ylabel="drop power (dB)",
                 title="Physics CDC vs toy spectrum")
    ax[0, 0].legend(fontsize=7)
    ins = ax[0, 0].inset_axes([0.36, 0.08, 0.3, 0.35])
    m0 = band_metrics(s["wl"], P)
    sel = (s["wl"] > m0["eL"] + 0.4) & (s["wl"] < m0["eR"] - 0.4)
    ins.plot(s["wl"][sel], P[sel] / m0["plateau"], color=C1, lw=0.7)
    selt = (wl > toy.c0 - 1.1) & (wl < toy.c0 + 1.1)
    ins.plot(wl[selt] - toy.c0 + (m0["eL"] + m0["eR"]) / 2, toy.power(wl[selt], T0), color=INK2, lw=0.5, alpha=0.6)
    ins.set_title("plateau (linear)", fontsize=7)
    ins.tick_params(labelsize=6)
    labels = [l for _, l in SWEEP]
    sig = [stats[n][2]["sigma_dev"] for n, _ in SWEEP]
    ax[0, 1].barh(range(len(SWEEP)), sig, color=C1)
    ax[0, 1].axvline(0.0068, color=C5, ls="--", lw=1)
    ax[0, 1].text(0.0069, len(SWEEP) - 0.6, "toy / notes 0.0068", color=C5, fontsize=7)
    ax[0, 1].set_yticks(range(len(SWEEP)), labels, fontsize=7)
    ax[0, 1].set(xscale="log", xlabel="sigma_dev (fraction of detected light)", title="Device-to-device spread of y")
    pos = np.linspace(-0.5, 0.5, 64)
    ax[1, 0].semilogy(np.arange(64), sd["per_pos_std"], color=C1, label="CMT base, drop")
    Xtoy = []
    for i in range(40):
        t = ToyPUF(i, ToyParams(ripple_rms=0.107))
        lam = np.linspace(t.c0 - t.w0 / 2 - 0.3, t.c0 + t.w0 / 2 + 0.3, 64)
        x = t.power(lam, T0)
        Xtoy.append(x / x.sum())
    Xtoy = np.array(Xtoy)
    ax[1, 0].semilogy(np.arange(64), Xtoy.std(0) / Xtoy.mean(0), color=INK2, label="toy")
    ax[1, 0].set(xlabel="readout index (edge at ~5 and ~58)", ylabel="device std / mean of x_hat",
                 title="Where the device information sits")
    ax[1, 0].legend(fontsize=7)
    for (name, label), col in zip(SWEEP[:5], (C1, C2, C3, C4, C5)):
        ev = stats[name][2]["ev"]
        ax[1, 1].semilogy(np.arange(1, ev.size + 1), ev, "o-", ms=3, color=col, label=label)
    ax[1, 1].set(xlabel="principal component", ylabel="variance fraction", title=f"Independent dimensions of x_hat ({N_SWEEP} devices, rank-limited)")
    ax[1, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "step03_cdc_physics.png")
    log(f"\nfigure: {OUT / 'step03_cdc_physics.png'}")
    np.savez(OUT / "step03_stats.npz", **{f"sig_{n}": stats[n][2]["sigma_dev"] for n, _ in SWEEP},
             sig_drop=sd["sigma_dev"], sig_thru=st_["sigma_dev"])
    log.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    main(ap.parse_args().generate)
