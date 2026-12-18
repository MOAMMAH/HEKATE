"""
Explainer figure for the stage-1 tracking finding (report Section 1, item 1, and 3.2).

(a) A CMT drop spectrum is a saturated core with device-specific fringe shoulders: the
    half level is crossed many times, not twice as in the notes' toy band.
(b) The notes' 23 readings (9 plateau + 7 per edge, 40 pm apart) from a coarse sweep
    land on a fringe; warm-started readings land near the real edge.
(c) The windowed centroid: one ramp-weighted sweep of +-3 nm on the mesh gives the
    shift directly; it converges in a few sweeps.
(d) Tracking error over 8 devices x (30, 45, 70 C) for the three trackers vs the budget.

Uses the same cached CMT spectra and tracker code as step 4.
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.optimize import minimize_scalar

from common import (GRID, INK, INK2, OUT, T0, CDCDevice, ReadoutConfig, ToyParams, ToyPUF,
                    centroid_track, coarse_edges, find_edges, fine_edges, load_cdc, style)

RED, GOLD, BLUE = "#c43d3d", "#b08a1e", "#2a78d6"  # notes' edges / warm-started edges / centroid
TEMPS = (30.0, 45.0, 70.0)
N_DEV = 8
BUDGET_PM = 3.5  # step 4 [3]: 95th-percentile number moves 0.1 sigma_dev


def true_scale(d, T):
    """Wavelength scale factor k with P_T(k lam) ~ P_T0(lam), fitted on the full spectrum."""
    s0, s = load_cdc("base", d, T0), load_cdc("base", d, T)
    p0, p = np.abs(s0["B2"]) ** 2, np.abs(s["B2"]) ** 2
    lam = np.linspace(1547.5, 1553.5, 4000)
    ref = np.interp(lam, s0["wl"], p0, left=0, right=0)

    def cost(k):
        return np.sum((np.interp(lam * k, s["wl"], p, left=0, right=0) - ref) ** 2)

    k0 = 1 + 0.08035 * (T - T0) / 1550.3
    grid = k0 + np.arange(-60, 61) * 1e-3 / 1550.3
    kb = grid[np.argmin([cost(k) for k in grid])]
    r = minimize_scalar(cost, bounds=(kb - 1.5e-3 / 1550.3, kb + 1.5e-3 / 1550.3), method="bounded",
                        options={"xatol": 1e-10})
    return r.x


def main():
    style()
    cfg = ReadoutConfig()
    cc = replace(cfg, track_method="centroid")
    devs = [CDCDevice("base", i, (T0,) + TEMPS) for i in range(N_DEV)]
    ks = {(i, T): true_scale(i, T) for i in range(N_DEV) for T in TEMPS}

    # ---- tracking errors (same procedure as step 4 [2]) ---------------------
    rng = np.random.default_rng(3)
    err = {"coarse": [], "warm": [], "centroid": []}
    detail = []  # per (device, T): data for the example panels
    for i, d in enumerate(devs):
        eL0, eR0 = fine_edges(d, T0, cfg.noiseless(), rng)
        e0 = 0.5 * (eL0 + eR0)
        c0 = np.mean([np.mean(find_edges(d, T0, cc, rng)[:2]) for _ in range(3)])
        for T in TEMPS:
            k = ks[(i, T)]
            g = coarse_edges(d, T, cfg, rng)
            eL, eR, _ = find_edges(d, T, cfg, rng, guess=g)
            err["coarse"].append((0.5 * (eL + eR) - e0 * k) * 1e3)
            sh = e0 * (k - 1) + 0.01 * rng.normal()
            gw = (eL0 + sh, eR0 + sh)
            wL, wR, _ = find_edges(d, T, cfg, rng, guess=gw)
            err["warm"].append((0.5 * (wL + wR) - e0 * k) * 1e3)
            c = np.mean(find_edges(d, T, cc, rng)[:2])
            err["centroid"].append((c - c0 * k) * 1e3)
            detail.append(dict(i=i, T=T, k=k, eL0=eL0, eR0=eR0, g=g, edges=(eL, eR), gw=gw,
                               wedges=(wL, wR), c0=c0, err_c=err["coarse"][-1]))
    err = {n: np.array(v) for n, v in err.items()}
    rms = {n: np.sqrt(np.mean(v**2)) for n, v in err.items()}

    # typical case for the example panels: coarse error closest to its rms, at 45 C
    cand = [x for x in detail if x["T"] == 45.0]
    ex = min(cand, key=lambda x: abs(abs(x["err_c"]) - rms["coarse"]))
    d, T, k = devs[ex["i"]], ex["T"], ex["k"]

    fig = plt.figure(figsize=(13, 8.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.34)

    # ---- (a) band shape --------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    lam = np.linspace(1550.3 - 4.4, 1550.3 + 4.4, 6000)
    for j, (dd, col, lw, lab) in enumerate(((devs[0], INK, 1.0, "CMT device 0"),
                                            (devs[1], BLUE, 0.8, "CMT device 1"))):
        p = dd.power(lam, T0)
        ax.plot(lam, p, color=col, lw=lw, label=lab, zorder=3 - j)
    p0 = devs[0].power(lam, T0)
    half = 0.5 * np.percentile(p0, 99)
    xing = np.flatnonzero(np.diff(np.sign(p0 - half)) != 0)
    ax.axhline(half, color=INK2, ls="--", lw=0.9)
    ax.plot(lam[xing], np.full(xing.size, half), "o", ms=4.5, mfc="white", mec=RED, mew=1.2, zorder=4)
    toy = ToyPUF(0, ToyParams(ripple_rms=0.107))
    lt = np.linspace(toy.c0 - 4.4, toy.c0 + 4.4, 3000)
    ax.plot(lt - toy.c0 + 1550.3, toy.power(lt, T0), color="#9a9893", lw=0.8, ls=":", label="toy band in the notes (centred)")
    ax.text(1550.3, 0.06, f"open circles: device 0 crosses the half level (dashed) {xing.size} times; the toy band twice",
            ha="center", va="bottom", fontsize=7.8, color=INK, bbox=dict(fc="white", ec=GRID, lw=0.6, pad=2.5), zorder=6)
    ax.annotate("saturated core\n(same for every device)", xy=(1550.3, 1.0), xytext=(1550.3, 1.22),
                ha="center", fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    for x0 in (1547.3, 1553.3):
        ax.text(x0, 1.1, "fringe shoulder\n(device-specific)", ha="center", fontsize=8, color=INK2)
    ax.set(xlim=(lam[0], lam[-1]), ylim=(0, 1.42), xlabel="wavelength (nm)", ylabel="drop-port power (of input)",
           title="(a) A coupled-mode CDC band is not a clean flat top (20 °C)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)

    # ---- (b) notes' 23 readings: coarse vs warm start, zoom on both edges ------
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.08)
    eref = (ex["eL0"] * k, ex["eR0"] * k)
    for side in (0, 1):
        axb = fig.add_subplot(sub[0, side])
        lo, hi = eref[side] - 0.6, eref[side] + 0.6
        lz = np.linspace(lo, hi, 1500)
        pz = d.power(lz, T)
        axb.plot(lz, pz, color=INK, lw=1.0)
        gL, gR = ex["g"]
        lp = np.linspace(gL + 0.2 * (gR - gL), gR - 0.2 * (gR - gL), cfg.n_plateau)
        h = 0.5 * np.mean(d.power(lp, T))
        axb.axhline(h, color=INK2, ls="--", lw=0.8)
        off = (np.arange(cfg.n_edge) - (cfg.n_edge - 1) / 2) * cfg.edge_step_pm * 1e-3
        for guess, found, col, mk in ((ex["g"], ex["edges"], RED, "o"), (ex["gw"], ex["wedges"], GOLD, "s")):
            xs = guess[side] + off
            axb.plot(xs, d.power(xs, T), mk, ms=6, mfc=col, mec="white", mew=1.0, zorder=5)
            axb.axvline(found[side], color=col, lw=1.6, zorder=4)
        axb.axvline(eref[side], color=INK, lw=1.0, ls=(0, (1, 1.5)), zorder=4)
        axb.set_xlim(lo, hi)
        axb.set_ylim(0, 1.1)
        axb.set_xlabel("wavelength (nm)")
        axb.ticklabel_format(axis="x", useOffset=False)
        e_c = (ex["edges"][side] - eref[side]) * 1e3
        e_w = (ex["wedges"][side] - eref[side]) * 1e3
        fmt = lambda v: f"{v:+.0f}" if abs(v) >= 0.5 else "0"  # noqa: E731
        axb.set_title(f"{'left' if side == 0 else 'right'} edge\ncoarse start {fmt(e_c)} pm · warm {fmt(e_w)} pm",
                      fontsize=8.3, loc="left")
        axb.xaxis.set_major_locator(plt.MaxNLocator(3))
        if side == 0:
            axb.set_ylabel("drop-port power")
            axb.text(0, 1.17, f"(b) The notes' edge readings, device {ex['i']} at {T:.0f} °C (a typical case)",
                     transform=axb.transAxes, fontsize=10, color=INK)
        else:
            axb.tick_params(labelleft=False)
    axb.plot([], [], "o", ms=6, mfc=RED, mec="white", label="7 readings, started from coarse sweep")
    axb.plot([], [], "s", ms=6, mfc=GOLD, mec="white", label="7 readings, warm start (±10 pm)")
    axb.plot([], [], color=INK, lw=1.0, ls=(0, (1, 1.5)), label="true edge (enrolled edge, moved)")
    axb.plot([], [], color=INK2, lw=1.6, label="solid line: edge reported (colour = method)")
    axb.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(-0.04, -0.17), ncol=2, handlelength=1.6,
               columnspacing=1.2)

    # ---- (c) centroid tracker ----------------------------------------------------
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=(3, 1.3), hspace=0.08)
    axc, axr = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    g = 0.5 * (ex["g"][0] + ex["g"][1])
    its = [g]
    rr = np.random.default_rng(7)
    for _ in range(5):
        g = centroid_track(d, T, cc, rr, g, 1)
        its.append(g)
    c_ref = ex["c0"] * k
    H = cc.track_H * its[-1] / 1550.3
    lc = np.linspace(its[-1] - 4.4, its[-1] + 4.4, 5000)
    axc.plot(lc, d.power(lc, T), color=INK, lw=0.9)
    axc.axvspan(its[-1] - H, its[-1] + H, color=BLUE, alpha=0.07, lw=0)
    for n, gi in enumerate(its):
        axc.plot(gi, 1.12, "v", ms=7, color=BLUE if n else INK2, mec="white", mew=0.8, zorder=5)
    axc.annotate(f"start (coarse sweep): {1e3 * (its[0] - c_ref):+.0f} pm", xy=(its[0], 1.12), xytext=(its[0] - 3.9, 1.24),
                 fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    errs_it = ", ".join(f"{1e3 * (x - c_ref):+.1f}" for x in its[1:4])
    axc.text(its[-1] + 0.25, 1.24, f"after sweeps 1-3: {errs_it} pm", fontsize=7.5, color=INK)
    axc.text(its[-1] + H - 0.08, 1.03, f"sweep window ±{cc.track_H:.0f} nm\n(past both shoulders)", ha="right", va="bottom",
             fontsize=7.5, color=INK)
    axc.set(xlim=(lc[0], lc[-1]), ylim=(0, 1.36), ylabel="drop-port power",
            title=f"(c) Windowed centroid on the mesh, same device at {T:.0f} °C")
    axc.tick_params(labelbottom=False)
    u = np.clip((lc - its[-1]) / H, -1, 1)
    inside = np.abs(lc - its[-1]) <= H
    axr.plot(lc[inside], u[inside], color=BLUE, lw=2)
    axr.axhline(0, color=INK2, lw=0.6)
    axr.set(xlim=(lc[0], lc[-1]), ylim=(-1.25, 1.25), xlabel="wavelength (nm)", ylabel="weight w")
    axr.text(lc[0] + 0.1, 0.35, "ramp w = (λ − g)/H: PD1 gets (1+w)/2, PD2 (1−w)/2\n"
             "y = Σw·x / Σx is the centroid offset → g ← g + H·y",
             fontsize=7.2, color=INK, va="bottom")

    # ---- (d) error distribution vs budget -------------------------------------
    axd = fig.add_subplot(gs[1, 1])
    rows = (("coarse", "Edges (23 readings)\ncoarse start", RED, "o"),
            ("warm", "Edges (23 readings)\nwarm start ±10 pm", GOLD, "s"),
            ("centroid", "Centroid ±3 nm\n(~1,200 readings)", BLUE, "D"))
    jr = np.random.default_rng(0)
    for y, (key, lab, col, mk) in enumerate(rows):
        v = np.maximum(np.abs(err[key]), 0.05)
        axd.plot(v, y + 0.16 * jr.uniform(-1, 1, v.size), mk, ms=5.5, mfc=col, mec="white", mew=0.8, alpha=0.9)
        axd.plot([rms[key]] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.8)
        axd.text(rms[key] * 1.12, y + 0.3, f"rms {rms[key]:.1f} pm", fontsize=8, color=INK, va="bottom")
    axd.axvline(BUDGET_PM, color=INK2, ls="--", lw=1)
    axd.axvspan(0.05, BUDGET_PM, color=GRID, alpha=0.45, lw=0)
    axd.text(BUDGET_PM * 0.92, 2.62, f"budget ≈ {BUDGET_PM} pm", ha="right", fontsize=8, color=INK)
    axd.set_xscale("log")
    axd.set(xlim=(0.05, 600), ylim=(-0.6, 2.85), xlabel="|tracked − true band shift| (pm, log scale)",
            title=f"(d) Tracking error, {N_DEV} devices × 30/45/70 °C, notes' noise levels")
    axd.set_yticks(range(3), [r[1] for r in rows], fontsize=8)
    axd.grid(axis="y", visible=False)
    axd.text(1.0, -0.2, "Independent noise draws from step 4 (which gives 113 / 5.0 / 1.8 pm rms).",
             transform=axd.transAxes, ha="right", fontsize=7, color=INK2)

    fig.suptitle("Why the notes' edge reading fails on a realistic CDC band, and what replaces it",
                 fontsize=12, color=INK, x=0.06, ha="left", y=0.985)
    path = OUT / "fig_tracking_explainer.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"rms coarse {rms['coarse']:.1f} pm, warm {rms['warm']:.2f} pm, centroid {rms['centroid']:.2f} pm")
    print(f"example: device {ex['i']}, {T} C; figure: {path}")


if __name__ == "__main__":
    main()
