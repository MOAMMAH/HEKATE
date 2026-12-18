# PHOTONLOCK MZI-mesh readout: step-by-step simulation

This is a simulation study of the readout in *PHOTONLOCK_MZI_Mesh_Readout_Notes_v2.pdf*: the CDC PUF is
read with the 4×4 MZI mesh used as a programmable splitter, with band tracking and drift-pattern
projection for temperature. The findings are in [REPORT.md](REPORT.md).

| Step | Script | Question |
|---|---|---|
| 1 | `step01_toy_replication.py` | Does an independent re-implementation of the notes reproduce their numbers? |
| 2 | `step02_mesh_weights.py` | What weight does the real (disordered) Clements mesh apply, and what calibration does that need? |
| 3 | `step03_cdc_physics.py` | Is the toy spectrum a fair stand-in for a coupled-mode CDC? How much device information is in the band? |
| 4 | `step04_band_tracking.py` | Is the thermal slide rigid? How well do 23 edge readings track it? How many pm of error can a number tolerate? |
| 5 | `step05_drift_projection.py` | Does the projection remove the drift left after tracking on CMT spectra? What drift can enrollment not learn (gradients, laser)? |
| 6 | `step06_full_chain.py` | Hamming distances on the physics population, noise budget, digital baseline, chopping, fresh-nonce protocol |
| 7 | `step07_security_entropy.py` | How many independent bits does the readout hold? Linear modeling, chosen-weight and helper-data leakage |
| 8 | `step08_budget_timing.py` | Time per challenge, allowed temperature drift, optical power, detector noise, ADC resolution |

`common.py` holds the shared models:

- `ToyPUF`: the toy spectrum from Section 7 of the notes.
- `ThermalCDC`: the repo's `ContraDCPUF`, extended with a thermal gradient, per-guide dn/dT and expansion. It matches the repo model to 1.5e-11 with all three extensions off.
- `CDCDevice`: cached CMT spectra.
- The readout chain: band tracking (the notes' edge reading, or the windowed centroid, `track_method`), projection,
  mesh and laser non-idealities, chopping, and quantization. CMT runs use the centroid tracker with a ±3 nm window.

## Running

```bash
cd prelink/photonlock_mesh_readout
python3 run_all.py            # all steps; CMT spectra are computed once and cached in out/cache
python3 run_all.py 4 5 6      # selected steps
PL_NPROC=4 python3 step03_cdc_physics.py --generate   # spectra only, on 4 processes
```

On 8 processes the CMT spectra take about 40 min (456 spectra at ±4.5 nm around the band, plus the design sweep). The other steps take seconds to a few minutes.
Each step writes `out/stepNN_log.txt` and a figure `out/stepNN_*.png`.

## Assumptions to replace with measurements

- CDC disorder sigmas are the repo defaults. They are not PDK data.
- Mesh coupler errors and arm mismatch use the repo defaults. Coupler dispersion is set to 0.004 rad/nm.
- Laser, detector and heater numbers in step 8 are typical datasheet values.
- The tamper and clone models in step 1 are placeholders, as in the notes.
