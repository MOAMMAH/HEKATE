"""
Step 8 - Practical budget: time per challenge, allowed PUF temperature drift
during it, optical power, detector noise, ADC resolution, laser stability.

Hardware numbers are typical datasheet / literature values, stated inline.
They are assumptions for orientation, not measurements of our setup.
Physics numbers (sigma_dev, mis-tracking tolerance) come from steps 3, 4, 6.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import C1, C2, C3, C4, C5, INK2, OUT, Log, ReadoutConfig, style

log = Log("step08")
Q_E = 1.602e-19


def load(name, key, default):
    try:
        return float(np.load(OUT / name)[key])
    except Exception:  # noqa: BLE001
        return default


def main():
    style()
    log("STEP 8 - practical budget")
    sig_toy = 0.0068
    sig_cmt = load("step04_results.npz", "sigma_dev_phys", 0.0062)  # centroid-tracked +-1.8 nm window
    tol_cmt = load("step04_results.npz", "budget_phys_pm", 2.0)
    tol_toy = load("step04_results.npz", "budget_toy_pm", 4.0)
    log(f"  inputs: sigma_dev toy {sig_toy}, CMT {sig_cmt:.5f}; mis-tracking budget toy {tol_toy:.2f} pm, CMT {tol_cmt:.2f} pm")

    rc = ReadoutConfig()
    nb = int(round(2 * rc.track_H / (rc.track_bin_pm * 1e-3)))
    configs = [  # name, stepped-laser steps, sweeps (for a swept laser)
        ("notes (23 edge reads + 8x64)", 23 + 8 * 64, 8 + 1),
        (f"recommended (centroid {rc.track_iter}x{nb} bins, chopped, + 2x8x64)",
         2 * rc.track_iter * nb + 2 * 8 * 64, 2 * rc.track_iter + 2 * 8),
    ]
    log("\n[1] Time per challenge")
    for cname, steps, sweeps in configs:
        log(f"  config {cname}: {steps} laser steps or {sweeps} sweeps")
    lasers = [  # name, seconds per step, seconds per sweep, lambda repeatability (pm), comment
        ("Lab ECL, step mode", 0.1, None, 1.0, "set + settle ~50-200 ms per point"),
        ("Lab ECL, swept + trigger", None, 0.36 + 0.2, 1.5, "10 nm/s over ~3.6-6 nm, 0.2 s turnaround per sweep"),
        ("Telecom ITLA (fine-tune)", 0.02, None, 3.0, "FTF steps ~10-30 ms, +-1.5 GHz absolute"),
        ("Current-tuned DFB + ref.", 0.0005, None, 2.0, "us-ms tuning, needs an on-chip wavelength reference"),
    ]
    mesh_min = 7 * 20e-6  # 7 thermal time constants of a TiN heater (tau ~ 20 us)
    rows = []
    for cname, steps, sweeps in configs:
        log(f"  -- {cname}")
        for name, dt, dsw, rep, com in lasers:
            # in a sweep the mesh weight is re-set per bin; it must settle inside one bin
            t = steps * max(dt, mesh_min) if dt is not None else max(sweeps * dsw, steps * mesh_min)
            rows.append((cname, name, t, rep))
            log(f"     {name:28s}: {t:8.2f} s per challenge ({com}); lambda repeatability ~{rep} pm")
        log(f"     mesh alone (7 tau_th per step): {steps * mesh_min * 1e3:.0f} ms per challenge")
    log("  (swept mode needs the mesh to re-set its weight within each 20 pm bin: at 10 nm/s a bin is 2 ms,")
    log("   enough for a thermal heater, so the sweep, not the mesh, sets the time)")

    log("\n[2] Allowed PUF temperature drift during one challenge (80 pm/K slide)")
    envs = [("lab bench, still air", 0.05 / 60), ("rack / line card, fans", 0.5 / 60),
            ("module under traffic changes", 3.0 / 60), ("after power-up / heater step", 0.5)]
    for tag, tol in (("toy", tol_toy), ("CMT", tol_cmt)):
        dTmax = tol / 80.0
        log(f"  {tag}: mis-tracking budget {tol:.2f} pm -> {1e3 * dTmax:.1f} mK per challenge")
        for cname, name, t, _ in rows:
            ok = [e for e, r in envs if r * t <= dTmax]
            log(f"     {cname.split()[0]:11s} {name:28s} max drift {1e3 * dTmax / t * 60:9.2f} mK/min -> OK in: "
                f"{', '.join(ok) if ok else 'none of the listed environments'}")
    log("  (the tracker re-locks once per challenge; drift during the 8 rows themselves is what step 6 [4] tests)")

    log("\n[3] Optical power at the detectors and shot / TIA noise per step")
    p_laser_dBm = 10.0
    losses = {"fiber->PUF chip GC": 4.5, "PUF chip->fiber GC": 4.5, "fiber->mesh GC": 4.5,
              "mesh insertion": 1.5, "mesh->PD (GC + fiber)": 4.5}
    tot = sum(losses.values())
    p_det = 10 ** ((p_laser_dBm - tot) / 10) * 1e-3
    log(f"  {p_laser_dBm} dBm laser - {tot:.1f} dB ({', '.join(f'{k} {v}' for k, v in losses.items())})")
    log(f"  -> {1e6 * p_det:.0f} uW total on the two detectors (plateau)")
    R, i_n = 1.0, 10e-12
    for dwell in (1e-4, 1e-3, 1e-2):
        B = 1 / (2 * dwell)
        I = R * p_det
        shot = np.sqrt(2 * Q_E * I * B) / I
        tia = i_n * np.sqrt(B) / I
        log(f"  dwell {dwell * 1e3:5.1f} ms: shot {shot:.1e}, TIA {tia:.1e} of the signal "
            f"(notes assume 2e-3 per reading)")
    log("  -> photodetection noise is NOT the limit; the 0.2 % 'detector noise' must instead cover laser")
    log("     power stability, integrator leakage/offset, ADC and gain drift.")

    log("\n[4] What the electronics must resolve")
    for tag, sig in (("toy", sig_toy), ("CMT", sig_cmt)):
        budget = 0.08 * sig  # notes' total noise per number
        rel = budget / np.sqrt(2)
        enob = np.log2(1 / rel)
        log(f"  {tag}: device info = {100 * sig:.3f} % of the light; noise budget/number {budget:.1e} -> "
            f"O1, O2 to {rel:.1e} of full scale ({enob:.1f} bits ENOB, +2-3 bits margin)")
        eps_all = 0.08 * sig / 0.044  # sigma_y ~ 0.044 eps for |w| <= 0.9 random rows, N = 64
        log(f"        detector-gain ratio stable to {100 * 2 * 0.1 * sig:.3f} % (0.1 sigma_dev share) unless rows are chopped;"
            f" step-to-step laser power: {100 * eps_all:.1f} % uses the WHOLE noise budget, keep <~{100 * eps_all / 3:.1f} %")

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    names = [f"{r[1]} ({'notes' if r[0].startswith('notes') else 'recomm.'})" for r in rows]
    ax[0].barh(range(len(rows)), [r[2] for r in rows],
               color=[C1 if r[0].startswith("notes") else C3 for r in rows])
    ax[0].set_xscale("log")
    ax[0].set_yticks(range(len(rows)), names, fontsize=7)
    ax[0].set(xlabel="seconds per challenge (8 numbers)", title="Readout time by laser type")
    rates = np.logspace(-3, 1, 100)  # K/min
    for (cname, name, t, _), col in zip(rows[len(lasers):], (C1, C2, C3, C4)):
        ax[1].loglog(rates, rates / 60 * t * 80, color=col, label=name + " (recomm.)")
    ax[1].axhline(tol_cmt, color=C5, ls="--", lw=1)
    ax[1].axhline(tol_toy, color=INK2, ls=":", lw=1)
    ax[1].text(1.2e-3, tol_cmt * 1.15, "CMT budget", color=C5, fontsize=7)
    ax[1].text(1.2e-3, tol_toy * 1.15, "toy budget", color=INK2, fontsize=7)
    ax[1].set(xlabel="PUF temperature drift (K/min)", ylabel="band slide during one challenge (pm)",
              title="Drift during the readout")
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "step08_budget.png")
    log(f"\nfigure: {OUT / 'step08_budget.png'}")
    log.save()


if __name__ == "__main__":
    main()
