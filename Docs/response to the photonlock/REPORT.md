# Reading the CDC PUF with the MZI mesh: feasibility report

*An evaluation of "PHOTONLOCK_MZI_Mesh_Readout_Notes_v2" (December 2026) as a blueprint for the real setup.
Every number below comes from the simulations in this folder (`step01` to `step08`; logs in `out/`). None of them
are measurements. Section 9 lists what the models assume.*

---

## 1. Verdict

**The approach is worth one focused lab experiment. It is not worth building as described.**

The core idea holds up in simulation, including on the repo's coupled-mode (CMT) contra-DC model. The idea is to
track the band, then null the leftover temperature drift with weights that are blind to it. On 32 CMT devices over
20 to 70 °C, with good tracking and no noise, a number moves by 0.010 σ_dev (median device, worst number), 0.026 σ_dev
at the 95th percentile, and 0.05 σ_dev at worst. At the notes' noise levels the bit error is 0.51 % on average
(95 % CI over devices 0.40 to 0.63 %, worst readout 2.8 %), and different devices differ by 46 %.

Five problems separate the notes from a working system. Each is quantified below.

1. **The notes' band-edge reading does not lock onto a realistic CDC band.** The CMT band is a saturated core
   with deep, device-specific fringes on both sides, and the half level is crossed 18 to 52 times, not twice. From
   a coarse sweep, the notes' 23 readings track with about 110 pm rms error against a budget of about 3.5 pm.
   Warm-started within ±10 pm of the true edge, they reach 5 pm, still over budget. A windowed centroid over ±3 nm,
   measured on the mesh with ramp weights, reaches **1.8 pm rms** (Section 3.2). It costs more readings.
2. **The margin is a cliff, and some reader drifts are much larger than it.** The noise on one number is about
   0.08 to 0.09 σ_dev, so a bit flips at about 3 standard deviations. A 0.3 % change in the gain ratio of the two
   detector channels gives 13 to 17 % wrong bits, and 1 % gives about 50 %. **Chopping every row (+w, then −w)
   removes this completely**, in the tracker as well. It should be mandatory.
3. **The mesh does not earn its place on accuracy or security.** A single photodiode that digitizes the 64 powers,
   with the weights applied in the FPGA, has 1.7 to 2.9 times less noise per number. It needs no heater tables, no
   mesh TEC and no detector balancing. The mesh's argument is that the raw spectrum is never digitized. That
   argument fails against anyone who controls the weights: 63 chosen-weight sweeps recover the spectrum, after
   which a fresh challenge's bits are predicted 100 % correctly. Enrollment and a fresh-nonce verifier also hold
   the full spectrum.
4. **One drop port does not hold enough key for a 128-bit credential.** The Gaussian information estimate for 48
   numbers (6 challenges, 144 bits) is 72 bits on CMT and 102 bits on the toy. A fuzzy extractor sized for the
   bad tail of the readout error (2.6 % at the 99th percentile on CMT) leaks more than that, so a single
   6-challenge set yields essentially no key. Sized for the *mean* error it leaves at most about 16 bits (CMT) to
   54 bits (toy). More physical channels are needed. One of the notes' suggestions helps here: in the lossy CMT
   model, light launched from the other end of the grating gives a nearly independent spectrum (Section 3.6).
5. **The protocol is underspecified, and the response is linear.** Offsets "stored at enrollment for each number"
   exist only for a fixed challenge list. With a fresh nonce per session, the verifier must predict y from a stored
   copy of the spectrum, and the mesh's repeatable error must then be calibrated to about 0.2 % (1 % unknown gives
   13 to 15 % wrong bits). Because y = W·x̂ with W public, an attacker who sees 48 y-values predicts 91 to 95 % of a
   fresh challenge's bits.

**Recommendation.** Run the experiment in Section 7 on measured CDC spectra, with centroid tracking, chopping, and a
laser whose fine-scale power ripple is below about 1 %. Run the digital readout side by side as the baseline, on the
same data. Keep the mesh only if it does something a photodiode cannot. The candidate is **coherent** readout:
interfering two CDC ports of the same chip on-chip, which makes the readout phase-sensitive.

---

## 2. What the blueprint proposes (as simulated)

```
tunable laser (64 wavelengths, one at a time) -> CDC drop port -> 4x4 mesh (1 in, 2 out; last MZI sets w)
   -> PD1, PD2 -> integrators -> ADC -> FPGA:  y = (O1 - O2)/(O1 + O2) = w . x_hat
Temperature: stage 1 = find both half-plateau edges (23 readings), shift/stretch the 64 wavelengths;
             stage 2 = weight rows orthogonal to q drift patterns + population mean + ones.
Bits: 8 numbers/challenge, 3 bits each (8 Gray levels, half-step 0.25 sigma_dev), offsets stored at enrollment.
```

Two populations are used throughout:
- the **toy** spectrum from Section 7 of the notes (flat top, 2 clean edges, ripple);
- **CMT**: the repo's `ContraDCPUF` (L = 2 mm, 400 sections, κ × 0.3, default disorder, 5 dB/cm loss), extended
  with temperature (80 pm/K slide including thermal expansion), gradients and per-guide dn/dT. It covers 32 devices
  at 20 to 70 °C in 5 K steps, computed over ±4.5 nm around the band.

---

## 3. Step-by-step results

### 3.1 Replication of the notes (step 1): the main numbers reproduce

I re-implemented the toy model and the procedure from the text alone. The notes' σ_dev of 0.0068 needs about
10.7 % rms ripple, not the stated 8 %. With that calibration, the temperature and Hamming-distance figures
reproduce. The noise-sensitivity sweeps and the tamper figures come out worse than in the notes.

| Quantity | Notes | This replication |
|---|---|---|
| σ_dev (fraction of detected light) | 0.0068 | 0.0068 |
| Noise per number / σ_dev | 0.08 | 0.080 (formula 0.076) |
| Intra-HD, 20 to 70 °C (mean / max) | 0.1 % / 2.1 % | 0.19 % / 1.4 % |
| Inter-HD (different device) | 46.9 % | 47.6 % |
| Temperature change, tracked + projection | 0.04 to 0.05 σ | 0.009 median, 0.04 worst |
| Edge reading error | 1.3 pm rms | 1.1 pm rms |
| Weight noise 1 % / laser 5 pm / detector 1 % | 6.6 / 1.2 / 13.6 % | **10.3 / 3.4 / 18.4 %** |
| Single-wavelength heater table at 45 / 70 °C | 16.6 / 31 % | 20.6 / 33.9 % |
| Heat damage: 8 levels / sign bit | 13 % / 1.3 % | 20.3 % / **12.6 %** |

Two observations already matter here.

- **The margin is steep.** Taking the ripple literally as 8 % lowers σ_dev by 25 %. The intra-HD then rises from
  0.19 % to 1.26 % (max 4.9 %) with nothing else changed.
- **The tamper claims depend on the tamper model.** With my placeholder heat-damage model, a sign bit changes
  12.6 % of bits, not 1.3 %. The conclusion that "one bit is too coarse" is model-dependent and needs real tamper
  data.

Figure: [out/step01_toy_replication.png](out/step01_toy_replication.png)

### 3.2 Physics CDC: the band is not a clean flat top (steps 3 and 4)

The CMT model gives a saturated core of about 3 nm. The core is nearly identical for every device, with only
0.4 % ripple. On both sides sit fringe shoulders 2 to 3 nm wide, with notches down to −30 dB. **Most of the
device-specific information is in those shoulders, not in the plateau.**

| Design (20 devices each) | Core > 90 % | Half-level crossings | Core ripple | σ_dev |
|---|---|---|---|---|
| L = 2 mm, weak coupling | 1.2 nm | 18 | 4.9 % | 0.0104 |
| **L = 2 mm, baseline** | 3.0 nm | 33 | 0.39 % | 0.0054 |
| L = 2 mm, strong coupling | 6.5 nm | 52 | 0.05 % | 0.0028 |
| L = 1 mm | 2.5 nm | 20 | 4.4 % | 0.0059 |
| L = 2 mm, half / double disorder | 2.9 / 3.6 nm | 22 / 44 | 0.16 / 1.8 % | 0.0043 / 0.0064 |
| Toy (notes) | ~2.8 nm | 2 | 8 % | 0.0068 |

No design in the sweep produces the clean two-edge band the notes assume, including the one with half the
disorder.

**Tracking error** (tracked minus true band shift; 8 devices at 30, 45 and 70 °C; budget ≈ 3.5 pm, see below):

| Tracker | rms | Worst |
|---|---|---|
| Notes' 23 edge readings, from a coarse sweep, no noise | 98 pm | 254 pm |
| Notes' 23 edge readings, from a coarse sweep, notes' noise | 113 pm | 336 pm |
| Notes' edge readings, warm-started within ±10 pm | 5.0 pm | 13 pm |
| **Centroid ±3 nm, notes' noise** | **1.8 pm** | 3.9 pm |
| Centroid, no noise | 0.4 pm | 1.3 pm |
| Centroid, laser wavelength jitter 5 pm | 4.4 pm | 9.3 pm |
| Centroid, detector gain +0.3 % / +1 %, plain | 8.3 / 26 pm | 14 / 38 pm |
| Centroid, detector gain +0.3 % or +1 %, chopped | 1.4 pm | 2.9 pm |
| Centroid, laser power ripple 0.5 % rms | 2.9 pm | 7.4 pm |
| Centroid, mesh repeatable error 1 % unknown / chopped | 14 / 5.3 pm | 23 / 11 pm |
| Centroid, mesh error 0.2 % / 0.06 % unknown (3 to 5-λ table) | 3.1 / 1.8 pm | 5.7 / 4.0 pm |

- **The centroid tracker.** Sweep a window of ±3 nm around the current guess g with ramp weights u = (λ − g)/H.
  The same integrators give y = Σ u x / Σ x, then set g ← g + H·y and repeat twice. It needs no clean edge and
  uses hardware that is already there. The window must reach past the shoulders: ±2 nm gives 9 pm, ±2.5 nm gives
  2 pm, and ±3 to 3.5 nm gives 1.4 to 1.8 pm. It costs about 1,200 readings per lock (2 iterations × 300 bins of
  20 pm × 2 for chopping), against 23 for the edges.
- **The slide is not rigid, but the deviation is deterministic.** The band moves 80.35 pm/K, the same for all
  devices to within 1.7 pm at 70 °C. It also stretches by 2.69 × 10⁻³ at 70 °C. That is close to (within 4 %
  of) shift/λ = 2.59 × 10⁻³, the value expected if a uniform index change scales every wavelength. Left
  uncorrected, the stretch moves the outer readout points by about 5 pm. The tracker applies λ_i = c·(λ_i0/c0).
- **The tracking budget.** A mis-tracking of 3.5 pm moves the 95th-percentile number by 0.1 σ_dev, which is
  40 % of the half-step (2.3 pm on the toy). The median number tolerates 8 to 9 pm.

With centroid tracking and readout points over c ± 1.8 nm, the CMT population has σ_dev = 0.0061, close to the
toy's 0.0068. The signal level the notes assume is therefore plausible, because the readout reaches into the
shoulders.

Figures: [out/step03_cdc_physics.png](out/step03_cdc_physics.png), [out/step04_band_tracking.png](out/step04_band_tracking.png)

### 3.3 Stage 2 works on physics spectra, if the drift repeats (step 5)

Values are max over T of |y(T) − y(20 °C)| / σ_dev, without noise, on 32 CMT devices. Enrollment used 20/30/…/70 °C;
25/35/…/65 °C were not seen.

| Readout | Median | 95th pct | Worst |
|---|---|---|---|
| Fixed wavelengths, plain weights | 11.9 | 25.7 | 48 |
| Fixed wavelengths, first-order projection | 8.1 | 16.5 | 30 |
| Centroid tracking, plain weights | 0.019 | 0.082 | 0.44 |
| **Centroid tracking + projection** | **0.010** | **0.026** | **0.05** |
| Notes' edge tracking + projection | 0.22 | 1.35 | 3.3 |

After good tracking the leftover drift is nearly rank 1 (singular values 1, 0.08, 0.01). One drift pattern does
almost all the work, and the notes' q = 3 is harmless.

The key question is what enrollment cannot learn, that is, any drift that does not repeat with temperature:

| Drift not seen at enrollment | Effect on y (median / 95th pct) | Numbers past the half-step |
|---|---|---|
| Gradient 0.1 K end to end (0.05 K/mm) | 0.03 / 0.09 σ | 0 % |
| **Gradient 0.3 K** (0.15 K/mm) | 0.10 / 0.33 σ | **11 %** |
| **Gradient 1 K** (0.5 K/mm) | 0.30 / 1.08 σ | **58 %** |
| Guides with unequal dn/dT (×1.1), enrolled at 20 and 70 °C | still learned: 0.02 σ median, 0.14 σ max | — |
| Laser power ripple 0.5 % rms, 0.4 nm scale (same / new laser) | 0.03 / 0.08 σ | 0 % / 5 % |
| **Laser power ripple 2 % rms, 0.4 nm scale** (same / new laser) | 0.16 / 0.39 σ | **25 % / 78 %** |
| Slow laser tilt 2 % rms, 5 nm scale | 0.02 σ | 0 % |
| Slow laser tilt 5 % rms, 5 nm scale | 0.07 σ | 8 % |

("Numbers past the half-step" counts noise-free numbers that move more than 0.25 σ_dev at some temperature. Laser
rows give the median device's largest change.)

- **A gradient of a few tenths of a kelvin across a 2 mm grating breaks the scheme.** The PUF must sit away from
  heaters, lasers and drivers, or enrollment must include gradients.
- **Fine-scale power ripple matters, a slow tilt mostly does not.** The readout points slide 4 nm across the laser's
  power curve, so its structure never forms a fixed pattern for the projection to learn. A slow tilt (a datasheet
  flatness slope, or the grating-coupler slope) is almost removed by the (O1 + O2) normalization and the projection,
  up to about 2 % rms. Ripple on the 0.4 nm scale, from etalons between fiber connectors and chips or from the
  laser itself, needs to stay below about 1 % rms. Otherwise a reference tap with per-step normalization is
  required, contrary to the notes' "no reference detector needed".

Figure: [out/step05_drift_projection.png](out/step05_drift_projection.png)

### 3.4 The mesh as a weight generator (step 2)

These results use the repo's disordered 4×4 Clements mesh (coupler error 0.03 rad, arm mismatch 2 µm), with heater
phase scaling as 1/λ and an assumed coupler dispersion of 0.004 rad/nm.

| Issue | Finding | Consequence |
|---|---|---|
| Routing rule in the notes ("used outputs carry all light, unused dark") | Degenerate: light can split between the two inputs of the last MZI. **3 of 12 meshes cannot reach \|w\| = 0.9**, and the worst reaches 0.54 | Route by maximizing the swing of the last MZI instead (all 12 reach ≥ 0.994) |
| Single-wavelength heater table | **7.7 % rms weight error** over 1546 to 1558 nm, against the notes' 0.26 % phase estimate. The heater also cancels the random fabrication phase (up to 2π), and the couplers are dispersive | Use a table at 3 to 5 wavelengths (0.24 % / 0.06 % rms; 13 give 0.007 %) |
| Mesh-chip temperature | 0.12 % weight error per K | Needs a TEC (±0.3 K is enough) |
| Phase noise | σ_w ≈ 0.82·σ_θ | σ_θ ≤ 2.4 mrad for the 0.2 % budget; a 12-bit DAC at minimum, 14-bit for margin |
| Thermal memory between steps | Error ≈ 0.7·e^(−dwell/τ) | Dwell ≥ 7τ (about 0.15 ms per step for TiN heaters) |
| Detector-channel gain ratio | 0.1 % → 0.07 σ_dev shift; a 0.1 dB (2.3 %) change in one fiber-coupled output → 1.7 σ_dev | Chop rows (Section 3.5) |
| Used-port transmission | Varies 0.2 to 1.8 % with (w, λ) | Repeatable, so it cancels with a fixed challenge list; otherwise it must be calibrated |

Figure: [out/step02_mesh_weights.png](out/step02_mesh_weights.png)

### 3.5 Full chain, noise budget and alternatives (step 6)

These runs use 32 devices and 7 test temperatures, with 144 bits per readout. CMT runs use centroid tracking.

| Configuration | Noise per number | Intra-HD mean (95 % CI) / max | Inter-HD |
|---|---|---|---|
| Toy, notes' noise | 0.077 σ | 0.28 % (0.20 to 0.35) / 2.1 % | 47.2 % |
| **CMT, notes' noise** | 0.091 σ | **0.51 % (0.40 to 0.63) / 2.8 %** | 46.2 % |
| Toy or CMT, all noise halved | — | 0.00 % | — |
| **Digital readout, CMT** (1 PD, weights in the FPGA) | 0.052 σ | 0.06 % | 45.9 % |
| Digital readout, toy | 0.027 σ | 0.00 % | 47.2 % |

The digital baseline gets the same per-reading noise as one mesh detector (white, independent per reading). It does
not model laser drift that is correlated over a row, which would affect both readouts.

**Reader drifts after enrollment.** The toy runs at the notes' noise; the CMT runs at a quarter of it, so they have
more margin.

| Drift | Plain | Chopped (+w / −w) |
|---|---|---|
| Detector gain ratio +0.3 % | 13.0 % (toy), 17.1 % (CMT) | 0.01 %, 0.00 % |
| Detector gain ratio +1 % | 49.7 % (toy), 48.1 % (CMT) | 0.01 %, 0.00 % |
| Laser step-to-step power 0.5 % | 0.42 % (toy), 0.00 % (CMT) | 0.02 %, 0.00 % |
| PUF slides 2 pm during a challenge | 0.34 % (toy), 0.00 % (CMT) | 0.03 %, 0.00 % |
| PUF slides 8 pm (0.1 K) during a challenge | 1.7 % (toy), 1.4 % (CMT) | 0.9 %, 1.5 % |

Chopping fixes gain and power drift, but not the PUF drifting during a challenge. That one needs a faster readout
or re-tracking between rows.

**Protocol A versus protocol B.** In protocol A, offsets come from the node's own enrollment readouts on a fixed
challenge list, as in the notes. In protocol B, there is a fresh nonce and the verifier predicts y from the stored
spectrum.

| Mesh repeatable error | Protocol A | Protocol B |
|---|---|---|
| 1 %, known to the reader | 0.25 % (toy), 0.00 % (CMT) | 0.09 %, 0.00 % |
| **1 %, unknown** | 1.1 %, 0.33 % | **12.9 %, 14.7 %** |
| 0.2 %, unknown | — | 0.34 %, 0.00 % |

The repeatable error here is a smooth synthetic function of (w, λ). A real mesh's error shape will differ, so the
0.2 % target is indicative.

Figure: [out/step06_full_chain.png](out/step06_full_chain.png)

### 3.6 Information content and security (steps 3 and 7)

**Bits.** The table gives the Gaussian estimate of the information shared by the enrolled and the re-read numbers.
For a Gaussian secret this bounds the extractable key from above, before fuzzy-extractor losses. It grows slowly,
because every number is a projection of the same 64-point spectrum.

| Numbers read | 8 (1 challenge) | 48 (6 challenges) | 96 | 384 |
|---|---|---|---|---|
| Toy, noise 0.08 σ | 27 bits | 102 | 129 | 177 |
| CMT, noise 0.08 σ | 25 | 72 | 88 | 116 |
| CMT, noise 0.3 σ | 11 | 34 | 45 | 67 |

- The toy spectrum has about 25 effective dimensions (31 for 95 % of the variance). The 144 bits from 6 challenges
  have 114 Daugman degrees of freedom. The CMT covariance comes from only 32 devices, so its rank is at most 31: the
  CMT figures (participation ratio 10.5, 16 dimensions) may underestimate the true dimension.
- **Fuzzy-extractor cost** (code-offset with a BCH-like code on 144 bits, 10⁻⁶ failure, leakage ≈ t·⌈log₂ 145⌉):

  | Bit error used for sizing | Toy | CMT |
  |---|---|---|
  | Mean (0.28 % / 0.51 %) | t = 6, 48 bits leaked → ≤ 54 bits left | t = 7, 56 bits → ≤ 16 bits left |
  | 99th-percentile readout (1.9 % / 2.6 %) | t = 13, 104 bits → nothing left | t = 16, 128 bits → nothing left |

  A key that must work for every device and temperature has to be sized for the bad tail. One 6-challenge set from
  one drop port therefore gives essentially no key. A 128-bit credential needs several times more information.

**Extra sources the notes propose.** These were checked with leave-one-device-out regression on 32 devices,
against a shuffled-device null.

- **Through port.** Its power is 1 − drop − absorbed − (B1 + F2). It is predicted from the drop port with R² = 0.55.
  What is left (mostly absorption, which differs by device) has 0.5 times the drop port's device spread. That is
  some new information, not a full port's worth.
- **The other end of the grating.** In a lossless grating that behaves as a 2-port, both ends reflect identically.
  I checked that this holds in the model. With the repo's 5 dB/cm loss, the multi-pass fringes in the shoulders
  differ between the two ends. The drop port predicts only R² = 0.16 of it, and the difference has 1.36 times the
  drop port's spread. **This is close to an independent second spectrum.** It is the best extra source found, but it
  depends on the loss and fringe structure of the real grating, and that is easy to measure.
- **Other launch powers.** At the milliwatt levels used here the device is linear, so they add nothing. At high
  power, self-heating and two-photon absorption make the response power-dependent, but in a way that also depends
  on temperature. This was not modeled.

**Attacks** (6 devices × 3 fresh 48-number test sets; the attacker's prior is the other devices of the same design):

| Attacker knows | Toy: fresh bits predicted | CMT: fresh bits predicted |
|---|---|---|
| 8 y-values (1 challenge) | 62 % | 70 % |
| 48 y-values | 95 % | 91 % |
| 192 y-values | 99.8 % | 97 % |
| 48 bits + public offsets | 66 % | 81 % |
| 192 bits + public offsets | 99.7 % | 96 % |
| Control of the weights (63 Hadamard sweeps, one device) | 100 % (spectrum recovered to 6 % rms) | not run |

(50 % means no knowledge.)

- **Linear modeling.** W is public and y = W·x̂, so the challenge space adds no hardness. This is a weak PUF (one
  secret spectrum) behind a projection front end. Responses (y-values, or bits beyond a few hundred) must never be
  exposed.
- **Chosen weights.** Analog integration protects x̂ only from a passive observer of the ADC. It does not protect
  against compromised firmware.
- **Helper data.** Each public offset carries about 1.4 bits about the fractional part of its y (with 3-average
  enrollment), about 67 bits for 48 numbers. This is not directly key information, and no offset-only attack was
  run. Because all numbers are linear in the same few dimensions, it needs a proper analysis before any key claim.
- **The verifier database.** With fresh nonces, the verifier stores x̂ (64 numbers plus Q). That is everything an
  attacker needs.

Figure: [out/step07_security.png](out/step07_security.png)

### 3.7 Practical budget (step 8)

The notes' configuration takes 535 steps per challenge (23 edge readings plus 8 × 64). The recommended
configuration takes 1,824 steps (centroid 2 × 300 bins, chopped, plus 8 × 64 chopped), or 20 sweeps with a swept
laser. The PUF may drift about 44 mK (3.5 pm) during one challenge on CMT, and 29 mK on the toy.

| Laser | Time per challenge, notes / recommended | Repeatability | Allowed drift rate, recommended (CMT) | Where it works |
|---|---|---|---|---|
| Lab ECL, step mode | 54 s / 182 s | ~1 pm | 15 mK/min | Nowhere outside a very still bench |
| Lab ECL, swept with trigger | 5 s / 11 s | ~1.5 pm | 240 mK/min | Lab bench |
| Telecom ITLA (fine tune) | 11 s / 36 s | ~3 pm | 75 mK/min | Lab bench |
| Current-tuned DFB + wavelength reference | 0.27 s / 0.9 s | ~2 pm, needs calibration | 3 K/min | Lab, or a rack with fans |

- **Photodetection noise is not the limit.** About 110 µW reaches the detectors after 19.5 dB of coupling and mesh
  loss from 10 dBm. Shot and TIA noise are about 10⁻⁶ of the signal, far below the notes' 2 × 10⁻³.
- **The real limits** are:
  - laser power stability: keep it ≤ 0.4 % step to step, since 1.1 to 1.2 % uses the whole budget unchanged;
  - integrator and ADC precision: O1 and O2 to about 3.5 × 10⁻⁴ of full scale, i.e. 11.5 bits ENOB, so a 14 to
    16-bit design;
  - detector gain balance: 0.12 %, unless rows are chopped.
- **Deployment mismatch.** The HEKATE node has a fixed WDM carrier grid. This readout needs a tunable source,
  repeatable to a few pm, over a window of about 10 nm (band + ±3 nm tracking window + 4 nm thermal slide).

Figure: [out/step08_budget.png](out/step08_budget.png)

---

## 4. Problems, ranked

### 4.1 Fundamental (these change the design)

1. **The band shape the notes assume is not what a CDC gives.** Replace edge tracking with centroid tracking (shown
   to work in simulation), or show on measured spectra that the edges are clean.
2. **The information is limited and linear.** One drop port gives about 70 to 100 bits per 48 numbers before error
   correction, and essentially none after correction sized for the bad tail. All of it is linear in about 10 to 30
   dimensions of one spectrum. A 128-bit key needs more physical channels: the other end of the grating, more
   devices, or phase-sensitive readout. Linearity plus a public W makes any leak of y-values fatal.
3. **The protocol and helper data are underspecified.** A fixed challenge list gives a small, finite CRP set. Fresh
   nonces make the verifier store the secret and require mesh calibration to about 0.2 %. The offset leakage is
   still open.

### 4.2 Serious (solvable, but they must be designed in)

4. **Detector gain balance at 0.1 to 0.3 %.** Chop every row, and the tracker sweeps too. This also halves
   throughput.
5. **Laser power ripple on a sub-nm scale.** Keep it ≤ 1 % rms, or add a reference tap. Step-to-step power should be
   ≤ 0.4 %.
6. **Temperature gradients.** 0.3 K across the grating already flips 11 % of numbers. Placement and thermal design
   are needed.
7. **PUF drift during a challenge** (about 44 mK allowed). The recommended config is about 3.4 times longer than the
   notes'. A swept laser, or a fast current-tuned laser with a wavelength reference, is needed.
8. **Mesh calibration.** Route by extinction, and use a heater table at 3 to 5 wavelengths. The tracker itself needs
   the mesh calibrated to ≲ 0.2 % (14 pm error at 1 % unknown).

### 4.3 Claims in the notes that do not hold as stated

| Claim | Finding |
|---|---|
| "Two detectors are enough; no reference detector is needed" | Only if fine-scale power ripple is ≤ ~1 % rms (3.3) |
| "Mesh errors that repeat are harmless" | Only for a fixed challenge list. With fresh nonces: 13 to 15 % wrong bits at 1 % (3.5). The tracker also needs them calibrated (3.2) |
| "The raw response is never digitized" | Enrollment digitizes it, a fresh-nonce verifier stores it, and firmware can read it in 63 sweeps (3.6) |
| "The phase changes 0.26 % over 4 nm" | 7.7 % rms weight error with a one-wavelength table (3.4) |
| "23 readings find the edges to ~1.3 pm" | On the toy, yes. On CMT spectra, ~110 pm from a coarse sweep, 5 pm warm-started (3.2) |
| "The temperature change stays within 4 % of σ_dev" | True on the toy and on CMT with centroid tracking. Not with the notes' edge tracking on CMT (1.35 σ at the 95th percentile) |
| "Through port / other end / launch powers add entropy" | The through port adds a little, the other end adds a lot (if the grating is lossy), and launch powers add nothing (3.6) |
| "One sign bit changes only 1.3 % under heat damage" | Depends on the tamper model; 12.6 % with mine (3.1) |
| Noise sensitivity (weight 1 % → 6.6 %, detector 1 % → 13.6 %) | 10.3 % and 18.4 % in the replication: the margin is thinner than stated (3.1) |

### 4.4 Not modeled, and likely to matter on the bench

- **Polarization.** The input polarization drifts before the grating couplers. The coupled power then changes,
  which normalization removes, but polarization-dependent loss that varies with λ adds a slowly varying power
  ripple. Use PM fiber or on-chip lasers.
- **Etalons between chips and connectors.** These are the 0.4 nm-scale ripple of Section 3.3. Measure them; they
  may set the need for a reference tap.
- **Grating-coupler spectral slope.** A slow tilt, tolerated up to about 2 % rms over the slide (3.3).
- **Aging** of the CDC, the mesh heaters and the detectors. Over the lifetime it acts as unknown drift.
- **Reader swap.** Using protocol A with a different reader changes the mesh error and the gain ratio. That behaves
  like the "unknown" rows above: 1.1 % (toy) and 0.33 % (CMT) bit error from the mesh error alone, plus the
  gain-ratio effect unless rows are chopped.
- **Fuzzy-extractor design and security proof.** Only a first-order size estimate was done.

---

## 5. Benefits

- **Hardware reuse.** It uses equipment already on the table: the 4×4 mesh, two detectors and an FPGA.
- **Normalization.** Dividing by (O1 + O2) removes laser power and coupling changes that are flat over a sweep.
  Signed weights come for free from the two outputs.
- **The two-stage temperature scheme is sound.** In simulation it works on both the toy and the physics model, given
  good tracking. No temperature sensor is needed, because the PUF is its own thermometer.
- **The weights are fully programmable.** The same hardware can test centroid tracking, chopping, Fourier or other
  readouts without a new chip.
- **Wide inter-device separation.** Different devices differ by about 46 %, and the CMT signal level (σ_dev = 0.0061)
  matches what the notes assumed.

## 6. Drawbacks

- **Noise and calibration.** It is 1.7 to 2.9 times noisier than a digital readout. It also needs heater tables at
  several wavelengths, a mesh TEC, extinction routing and either detector balancing or chopping.
- **Slow.** About 1,800 sequential steps per challenge in the configuration that works. The laser sets the time, and
  the time bounds the tolerable PUF drift.
- **A brittle margin.** The noise per number is 0.08 to 0.09 σ, against a 0.25 σ half-step, so modest reader drifts
  flip many bits.
- **No added security** over the digital readout against active attackers, and the response is linear.
- **Tunable laser.** A pm-repeatable tunable laser is a lab instrument, not part of the deployed node.

---

## 7. Recommended next experiment (go / no-go)

Each step is designed to kill the approach cheaply if it fails.

1. **Measured CDC spectra.** At least 5 devices, 20 to 70 °C in 5 K steps, 1 pm resolution, ±5 nm around the band,
   through the characterization tap. Where possible, measure from both ends.
   - *Go if* the slide is about 80 pm/K with stretch ≈ shift/λ, and the residual after centroid tracking plus
     projection is ≤ 0.1 σ_dev offline.
   - Check the band shape: fringe shoulders (as in CMT) or a clean flat top (as in the toy).
   - Check how different the reflections from the two ends are. This tells whether the second spectrum of 3.6
     exists.
2. **Offline, on those spectra.** Run the digital readout and the mesh-model readout with this code: replace
   `CDCDevice` with a loader for the measured data. *No-go for the mesh* if the digital readout is not clearly worse.
3. **Mesh bench** (no PUF):
   - weight repeatability (target ≤ 0.2 %) and settling τ;
   - routing by extinction;
   - heater table at 3 to 5 wavelengths;
   - drift of the detector gain ratio over hours, with and without chopping.
4. **Laser and optical path.** Measure power vs λ over 10 nm at 0.05 nm resolution, through the same fibers and
   chips, to find etalons; also step-to-step power, λ repeatability and polarization stability. Decide between swept
   and stepped operation. Add a reference tap if the ripple is above about 1 %.
5. **Gradient test.** Put a heater beside the PUF chip, impose 0.1 / 0.3 / 1 K gradients, and compare with 3.3.
6. **Security design, before any key claim.** Decide fixed versus fresh challenges, choose a helper-data scheme that
   tolerates linear responses, and set a key-length budget that includes the error correction for the worst-case
   readout (3.6).

If the mesh survives step 2, its strongest role is **coherent**. Interfering the drop and through fields (or the two
ends) of the same chip, on-chip so the phase is stable, adds phase information that a photodiode cannot see. That is
the only version in which the mesh adds entropy rather than noise.

---

## 8. Answers to "is it worth exploring?"

- **The physics (tracking + projection) is worth testing.** It survives the move from the toy model to a physical
  grating model, as long as tracking is redesigned.
- **The mesh readout as the security front end is not yet justified.** It is noisier than digital, it does not stop
  an active attacker, and its main promise (never digitizing the spectrum) does not hold at enrollment or at a
  fresh-nonce verifier.
- **The key budget is the hard limit.** Even a perfect readout of one drop port gives too few bits after error
  correction. Plan on two ends, several devices, or a coherent readout from the start.

---

## 9. Limits of this study

- **CDC disorder and loss** are the repo defaults, not PDK data. The fringe shoulders appear in every design swept
  (and with half the disorder). The other-end result depends on the 5 dB/cm loss.
- **The CMT population** is 32 devices (20 per design in the sweep). The CMT PCA and information figures are
  rank-limited.
- **Temperature** is uniform, apart from the gradient and unequal-dn/dT tests. Aging, stress and packaging are not
  modeled.
- **Mesh numbers** come from the repo's mesh disorder model plus an assumed coupler dispersion. The repeatable-error
  shape in protocol B is synthetic. Hardware numbers (lasers, losses, TIA) are typical datasheet values.
- **The tamper and clone models are placeholders**, as in the notes. The security analysis is first-order: the
  helper-data figure is an estimate, not an attack, and the fuzzy-extractor sizing is a standard bound, not a design.
- **The centroid tracker** is my proposal. It is simulated as continuous integration while the laser sweeps (8
  samples per 20 pm bin). A stepped laser that point-samples the fringes would add aliasing error.
- **The digital baseline** uses white, per-reading detector noise at the same level as one mesh detector.

## Reproducing

```bash
cd prelink/photonlock_mesh_readout
PL_NPROC=8 python3 run_all.py   # CMT spectra cached in out/cache (about 40 min on 8 processes the first time)
python3 run_all.py 4 5 6        # selected steps; logs in out/stepNN_log.txt, figures in out/stepNN_*.png
```
