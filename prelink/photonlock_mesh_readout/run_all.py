"""Run every step in order. Physics spectra are cached in out/cache.

    python3 run_all.py            # all steps
    python3 run_all.py 4 5 6      # selected steps

Set PL_NPROC to the number of worker processes for the CMT spectra (default 2).
"""

from __future__ import annotations

import importlib
import sys
import time

STEPS = {
    1: "step01_toy_replication",
    2: "step02_mesh_weights",
    3: "step03_cdc_physics",
    4: "step04_band_tracking",
    5: "step05_drift_projection",
    6: "step06_full_chain",
    7: "step07_security_entropy",
    8: "step08_budget_timing",
}

if __name__ == "__main__":
    sel = [int(a) for a in sys.argv[1:]] or list(STEPS)
    for k in sel:
        t = time.time()
        print(f"\n{'=' * 78}\n{STEPS[k]}\n{'=' * 78}", flush=True)
        mod = importlib.import_module(STEPS[k])
        mod.main()
        print(f"[{STEPS[k]} done in {time.time() - t:.0f} s]", flush=True)
