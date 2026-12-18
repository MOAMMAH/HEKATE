# %%
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

start = Path(globals().get("__file__", Path.cwd())).resolve()
ROOT = next(folder for folder in [start, *start.parents] if (folder / "prelink/mzi_mesh.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prelink.mzi_mesh import ClementsMesh
from puf.puf_model import C_LIGHT, ContraDCPUF

# %%
def puf_drop_response(device_id=0, wl_nm=None, **puf_kwargs):
    if wl_nm is None:
        wl_nm = np.linspace(1520.0, 1580.0, 300)
    wl_nm = np.asarray(wl_nm, dtype=float)
    puf = ContraDCPUF(device_id=device_id, **puf_kwargs)
    f_abs = C_LIGHT / (wl_nm * 1e-9)
    return wl_nm, puf.reflection_power_spectrum(f_abs)


def make_mzi(n_ports=2, device_id=0, **mesh_kwargs):
    return ClementsMesh(n_ports=n_ports, device_id=device_id, **mesh_kwargs)

# %%
# PUF drop field over wavelength
wl = np.linspace(1520.0, 1580.0, 400)
f = C_LIGHT / (wl * 1e-9)
puf = ContraDCPUF(device_id=0)
a_drop = puf.drop_amplitudes(f)[:, 0]

# Feed it into a single MZI (2 ports -> one MZI on ports 0 and 1)
mesh = make_mzi(n_ports=2, device_id=0)
theta = np.zeros(mesh.n_mzi)
phi = np.zeros(mesh.n_mzi)
a_in = np.zeros((f.size, mesh.n_ports), dtype=complex)
a_in[:, 0] = a_drop

U = mesh.transfer(f, theta[None], phi[None])[0]
a_out = np.einsum("fij,fj->fi", U, a_in)
p_out = np.abs(a_out) ** 2

# PUF and MZI on the same plot
plt.plot(wl, np.abs(a_drop) ** 2, "k--", label="PUF drop (input)")
plt.plot(wl, p_out[:, 0], label="MZI bar (out 0)")
plt.plot(wl, p_out[:, 1], label="MZI cross (out 1)")
plt.plot(wl, np.abs(U[:, 0, 0]) ** 2, ":", label="MZI cell bar")
plt.plot(wl, np.abs(U[:, 1, 0]) ** 2, ":", label="MZI cell cross")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Power")
plt.title("PUF drop response through a single MZI")
plt.legend()
plt.show()

# %% Does the MZI split all the incoming power between its two outputs?
input_power = np.abs(a_drop) ** 2
bar = p_out[:, 0]
cross = p_out[:, 1]
total_output = bar + cross

plt.figure(figsize=(9, 4))
plt.stackplot(wl, bar, cross, labels=["Bar", "Cross"], alpha=0.75)
plt.plot(wl, input_power, "k--", label="PUF input")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Power")
plt.title("Does the top of the stack follow the input?")
plt.legend()
plt.show()

error = np.abs(total_output - input_power)
print(f"Largest power difference: {error.max():.2e}")

# %% MZI alone, with unit power entering port 0 at every wavelength
mzi_bar = np.abs(U[:, 0, 0]) ** 2
mzi_cross = np.abs(U[:, 1, 0]) ** 2

plt.figure(figsize=(9, 4))
plt.plot(wl, mzi_bar, label="Bar (port 0)")
plt.plot(wl, mzi_cross, label="Cross (port 1)")
plt.axhline(0.5, color="gray", linestyle=":", label="Equal split")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Fraction of input power")
plt.ylim(0, 1)
plt.title("MZI alone with zero programmed phase")
plt.legend()
plt.show()

# %% CDC response through the MZI
cdc_power = np.abs(a_drop) ** 2
bar_power = cdc_power * mzi_bar
cross_power = cdc_power * mzi_cross

plt.figure(figsize=(9, 4))
plt.plot(wl, cdc_power, "k--", label="CDC input")
plt.plot(wl, bar_power, label="Bar output")
plt.plot(wl, cross_power, label="Cross output")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Power")
plt.title("CDC response through the MZI")
plt.legend()
plt.show()

# %%
# Four constant weights, one full CDC sweep per panel
weights = [0.9, 0.6, -0.9, -0.6]
ideal_mzi = make_mzi(n_ports=2, disorder=False)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)

for ax, w in zip(axes.flat, weights):
    # The notes start at full bar. Our model starts at full cross.
    theta_doc = np.arccos(w)
    theta_mesh = np.pi - theta_doc
    transfer = ideal_mzi.transfer(f, np.array([[theta_mesh]]), np.array([[0.0]]))[0]

    # Bar gets (1 + w)/2 of the CDC power, cross gets (1 - w)/2.
    bar_fraction = np.abs(transfer[:, 0, 0]) ** 2
    cross_fraction = np.abs(transfer[:, 1, 0]) ** 2
    power_a = cdc_power * bar_fraction
    power_b = cdc_power * cross_fraction

    # Add each detector's readings over the sweep, then normalize.
    A = power_a.sum()
    B = power_b.sum()
    result = (A - B) / (A + B) if A + B > 0 else np.nan

    ax.plot(wl, cdc_power, "k--", alpha=0.5, label="CDC input")
    ax.plot(wl, power_a, label=f"Bar ({bar_fraction[0]:.0%})")
    ax.plot(wl, power_b, label=f"Cross ({cross_fraction[0]:.0%})")
    ax.plot(wl, power_a - power_b, color="purple", label="Bar − cross")
    ax.set_title(f"w = {w:+.1f}    |    Notes {np.degrees(theta_doc):.1f}°    |    Mesh {np.degrees(theta_mesh):.1f}°")
    ax.set_xlabel(f"A = {A:.2f}    B = {B:.2f}    (A − B)/(A + B) = {result:+.2f}")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.set_ylim(-1.55, 1.1)
    ax.grid(alpha=0.2)

fig.supylabel("Power / signed power difference")
fig.supxlabel("Wavelength (nm)")
fig.suptitle("CDC through an ideal MZI • one fixed weight per sweep")
plt.tight_layout()
plt.show()

# %%
# Compare the same four phase settings before any device calibration.
def check_weight(mzi, w):
    phase = np.pi - np.arccos(w)
    U_test = mzi.transfer(f, np.array([[phase]]), np.array([[0.0]]))[0]
    bar_share = np.abs(U_test[:, 0, 0]) ** 2
    cross_share = np.abs(U_test[:, 1, 0]) ** 2
    effective_weight = bar_share - cross_share

    A = np.sum(cdc_power * bar_share)
    B = np.sum(cdc_power * cross_share)
    response = (A - B) / (A + B) if A + B > 0 else np.nan
    return effective_weight, response


ideal_results = []
device_results = []
for w in weights:
    ideal_curve, ideal_result = check_weight(ideal_mzi, w)
    device_curve, device_result = check_weight(mesh, w)
    ideal_results.append(ideal_result)
    device_results.append(device_result)
    print(f"Target {w:+.2f}   Ideal {ideal_result:+.3f}   Uncalibrated {device_result:+.3f}")

# %% Figure for the report
teal = "#00776b"
orange = "#ba4816"
ink = "#182f46"
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.1))
fig.subplots_adjust(left=0.075, right=0.97, top=0.73, bottom=0.23, wspace=0.33)
fig.text(0.035, 0.90, "Can the MZI deliver the requested weight?", fontsize=19, weight="bold", color=ink)
fig.text(0.035, 0.83, "Same CDC spectrum and phase settings in both simulations. Each sweep uses one fixed phase.", fontsize=11)

ideal_curve, _ = check_weight(ideal_mzi, 0.6)
device_curve, _ = check_weight(mesh, 0.6)
left.set_title("A    Target weight +0.600", loc="left", color=ink, weight="bold", pad=12)
left.plot(wl, ideal_curve, color=teal, lw=2.5)
left.plot(wl, device_curve, color=orange, lw=2.5)
left.text(1522, 0.72, "Ideal MZI", color=teal, weight="bold")
left.text(1541, -0.36, "Uncalibrated MZI", color=orange, weight="bold")
left.axhline(0, color=ink, lw=0.8)
left.set(xlabel="Wavelength (nm)", ylabel="Effective weight (bar share − cross share)",
         xlim=(1520, 1580), ylim=(-1.09, 1.05))

right.set_title("B    Full sweep response", loc="left", color=ink, weight="bold", pad=12)
right.axvline(0, color=ink, lw=0.8)
for row, (ideal, device) in enumerate(zip(ideal_results, device_results)):
    right.plot([ideal, device], [row, row], color="#b9c6ce", lw=2)
    right.plot(ideal, row, "o", color=teal, ms=9)
    right.plot(device, row, "D", color=orange, ms=7)
    right.text(ideal, row-0.17, f"{ideal:+.3f}", ha="center", color=teal, weight="bold")
    right.text(device, row+0.34, f"{device:+.3f}", ha="center", color=orange, weight="bold")

right.set_yticks(range(4), [f"{w:+.1f}" for w in weights])
right.set(xlim=(-1.1, 1.1), ylim=(3.55, -0.55), ylabel="Requested weight",
          xlabel="Normalized response  (A − B) / (A + B)")
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.18)
fig.text(0.035, 0.045, "Simulation only   /   CDC 0 and MZI 0   /   400 wavelengths from 1520 to 1580 nm   /   A = summed bar power, B = summed cross power", fontsize=9, color=ink)

output_dir = ROOT / "prelink/photonlock_mesh_readout/amin_scripts"
fig.savefig(output_dir / "weight_check.png", dpi=300)
fig.savefig(output_dir / "weight_check.pdf")
plt.show()

# %%
# Four wavelengths only, with one ideal MZI setting per wavelength
sample_nm = np.array([1530, 1542, 1566, 1573])
sample_weights = np.array([0.6, -0.4, 0.2, -0.8])

sample_freq = C_LIGHT / (sample_nm * 1e-9)
sample_power = np.abs(puf.drop_amplitudes(sample_freq)[:, 0]) ** 2

# Ideal bar and cross powers at the four laser settings
sample_bar = sample_power * (1 + sample_weights) / 2
sample_cross = sample_power * (1 - sample_weights) / 2
A = sample_bar.sum()
B = sample_cross.sum()
response = (A - B) / (A + B) if A + B > 0 else np.nan
print(f"A = {A:.5f}, B = {B:.5f}, normalized response = {response:+.5f}")

# %% How each MZI weight splits the incoming CDC power
fig, (source, outputs) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)

source.plot(wl, np.abs(a_drop) ** 2, color="lightgray")
source.scatter(sample_nm, sample_power, color="black", zorder=3)
source.set_ylabel("CDC input power")
source.set_ylim(0, 1.25)

# Each pair shows the two detectors at the same laser wavelength.
outputs.bar(sample_nm - 1, sample_bar, width=1.9, label="Bar")
outputs.bar(sample_nm + 1, sample_cross, width=1.9, label="Cross")
outputs.set_ylabel("Detector power")
outputs.set_ylim(0, 1.05)
outputs.legend(loc="upper right", ncol=2)

difference = sample_bar - sample_cross
for nm, power, w in zip(sample_nm, sample_power, sample_weights):
    source.text(nm, 1.1, f"{power:.3f}", ha="center")
    outputs.text(nm, 0.78, f"w = {w:+.1f}", ha="center")

labels = [f"{nm} nm\nBar − cross\n{delta:+.3f}" for nm, delta in zip(sample_nm, difference)]
outputs.set_xticks(sample_nm, labels)
plt.tight_layout()

figure_dir = ROOT / "prelink/photonlock_mesh_readout/amin_scripts"
plt.savefig(figure_dir / "four_wavelengths.png", dpi=300)
plt.savefig(figure_dir / "four_wavelengths.pdf")
plt.show()

# %%
# Eight example weight rows. Columns follow sample_nm (1530, 1542, 1566, 1573 nm).
weight_rows = np.array([
    sample_weights,  # Same first measurement as above
    [-0.7,  0.3,  0.8, -0.2],
    [ 0.2,  0.9, -0.5,  0.4],
    [-0.9, -0.2,  0.6,  0.7],
    [ 0.8,  0.4,  0.5, -0.3],
    [-0.3, -0.7, -0.6,  0.2],
    [ 0.1,  0.5, -0.8, -0.4],
    [ 0.5, -0.8,  0.3,  0.1],
])

# Seven example boundaries divide [-1, 1] into eight levels.
thresholds = np.array([-0.75, -0.50, -0.25, 0, 0.25, 0.50, 0.75])

# %% Turn each ideal detector response into three raw bits
def raw_fingerprint(power):
    if not np.all(np.isfinite(power)) or power.sum() <= 0:
        raise ValueError("A valid optical signal is needed to generate bits.")

    groups = []
    print("Row     Bar    Cross   Response   Level   Bits")
    for row, w in enumerate(weight_rows, start=1):
        A = np.sum(power * (1 + w) / 2)
        B = np.sum(power * (1 - w) / 2)
        y = (A - B) / (A + B)

        level = np.digitize(y, thresholds)
        bits = format(level, "03b")
        groups.append(bits)
        print(f"{row:3}  {A:6.3f}   {B:6.3f}   {y:+.5f}     {level}     {bits}")

    return "".join(groups)


raw_bits = raw_fingerprint(sample_power)
print("Raw bits:", raw_bits)

# %% Optional comparison using the same wavelengths and weights on a second CDC
second_puf = ContraDCPUF(device_id=1)
second_power = np.abs(second_puf.drop_amplitudes(sample_freq)[:, 0]) ** 2
second_bits = raw_fingerprint(second_power)
print("CDC 0:", raw_bits)
print("CDC 1:", second_bits)
print("Different bits:", sum(a != b for a, b in zip(raw_bits, second_bits)), "out of", len(raw_bits))

# %% All MZI weights and the raw bits from CDC 0
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.imshow(weight_rows, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(sample_nm)), [f"{nm} nm" for nm in sample_nm])
ax.set_yticks(range(len(weight_rows)), range(1, len(weight_rows) + 1))
ax.set_ylabel("Measurement")
ax.set_title("MZI weights by wavelength", pad=14)
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=6)

for row, weights_at_row in enumerate(weight_rows):
    for col, weight in enumerate(weights_at_row):
        color = "white" if abs(weight) >= 0.6 else "black"
        ax.text(col, row, f"{weight:+.1f}", ha="center", va="center", color=color)

    # Equivalent to (A - B) / (A + B) for an ideal MZI
    y = np.average(weights_at_row, weights=sample_power)
    bits = format(np.digitize(y, thresholds), "03b")
    ax.text(4.1, row, f"{y:+.5f}", ha="center", va="center")
    ax.text(5, row, bits, ha="center", va="center", family="monospace")

ax.text(4.1, -0.7, "Response", ha="center")
ax.text(5, -0.7, "Bits", ha="center")
ax.set_xlim(-0.5, 5.4)
ax.set_frame_on(False)
plt.tight_layout()
figure_dir = ROOT / "prelink/photonlock_mesh_readout/amin_scripts"
plt.savefig(figure_dir / "all_weights.png", dpi=300)
plt.savefig(figure_dir / "all_weights.pdf")
plt.show()

# %% Same CDC, different MZI weights: where does each response fall?
responses = np.average(weight_rows, axis=1, weights=sample_power)
levels = np.digitize(responses, thresholds)
rows = np.arange(len(weight_rows))

fig, ax = plt.subplots(figsize=(9, 4.6))
edges = np.r_[-1, thresholds, 1]
for level in range(8):
    low, high = edges[level:level + 2]
    if level % 2:
        ax.axvspan(low, high, color="#eaf1f8")
    ax.text((low + high) / 2, -0.85, f"{level:03b}", ha="center", family="monospace")

ax.axvline(0, color="gray", lw=1)
ax.hlines(rows, 0, responses, color="#5585a9", lw=2)
ax.scatter(responses, rows, color="#004d80", s=50, zorder=3)
for row, y, level in zip(rows, responses, levels):
    ax.text(1.05, row, f"{y:+.5f}  →  {level:03b}", va="center", family="monospace")

ax.set_yticks(rows, rows + 1)
ax.set_xticks(edges)
ax.set(xlim=(-1, 1), ylim=(7.6, -1.2), ylabel="Weight row",
       xlabel="Normalized response (A − B) / (A + B)")
ax.set_title("Simulated PUF response for eight MZI weight combinations", pad=12)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(figure_dir / "puf_responses.png", dpi=300)
fig.savefig(figure_dir / "puf_responses.pdf")
plt.show()

# %% Compare two simulated CDC spectra before the MZI
spectrum_nm = np.unique(np.r_[np.linspace(1520, 1580, 3001), sample_nm])
spectrum_freq = C_LIGHT / (spectrum_nm * 1e-9)
selected = np.isin(spectrum_nm, sample_nm)

plt.figure(figsize=(10, 4))
for device_id in [0, 1]:
    device = ContraDCPUF(device_id=device_id)
    power = np.abs(device.drop_amplitudes(spectrum_freq)[:, 0]) ** 2
    plt.plot(spectrum_nm, power, lw=1.3, label=f"PUF {device_id}")
    plt.scatter(spectrum_nm[selected], power[selected], edgecolor="white", zorder=3)

plt.xticks([1520, *sample_nm, 1580])
plt.xlim(1520, 1580)
plt.ylim(0, 1.15)
plt.xlabel("Wavelength (nm)")
plt.ylabel("CDC drop power")
plt.title("Simulated PUF spectra before the MZI")
plt.legend(loc="upper center", ncol=2, frameon=False)
plt.tight_layout()
figure_dir = ROOT / "prelink/photonlock_mesh_readout/amin_scripts"
plt.savefig(figure_dir / "puf_spectra.png", dpi=300)
plt.savefig(figure_dir / "puf_spectra.pdf")
plt.show()

# %% Same PUF, eight weight rows: ideal MZI output at each laser setting
fig, panels = plt.subplots(4, 2, figsize=(10, 9), sharex=True, sharey=True)

for row, (ax, w) in enumerate(zip(panels.flat, weight_rows), start=1):
    bar_output = sample_power * (1 + w) / 2
    cross_output = sample_power * (1 - w) / 2

    ax.plot(wl, np.abs(a_drop) ** 2, color="0.8", lw=1, label="PUF 0 input")
    ax.scatter(sample_nm, bar_output, color="tab:blue", label="Bar", zorder=3)
    ax.scatter(sample_nm, cross_output, color="tab:orange", marker="s", label="Cross", zorder=3)
    for nm, weight in zip(sample_nm, w):
        ax.text(nm, 1.10, f"{weight:+.1f}", ha="center")
    ax.set_title(f"Row {row}", loc="left", fontsize=10)
    ax.set_xticks(sample_nm)
    ax.set_ylim(-0.04, 1.27)
    ax.grid(axis="x", linestyle=":", alpha=0.6)

fig.suptitle("Ideal MZI outputs for eight weight settings", fontsize=15)
fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="upper center",
           bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False)
fig.supxlabel("Wavelength (nm)")
fig.supylabel("Optical power")
fig.tight_layout(rect=[0.02, 0.02, 1, 0.92])
figure_dir = ROOT / "prelink/photonlock_mesh_readout/amin_scripts"
fig.savefig(figure_dir / "mzi_weight_outputs.png", dpi=300)
fig.savefig(figure_dir / "mzi_weight_outputs.pdf")
plt.show()

# %% Temperature sensitivity of PUF 0 at the same four laser wavelengths
def temperature_response(delta_c):
    device = ContraDCPUF(device_id=0, temperature_offset_K=delta_c)
    power = np.abs(device.drop_amplitudes(sample_freq)[:, 0]) ** 2
    # The ideal MZI weights stay fixed. Only the CDC spectrum changes.
    return np.average(weight_rows, axis=1, weights=power)


offsets = np.array([-1, -0.1, -0.01, 0, 0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 50])
temp_values = np.array([temperature_response(t) for t in offsets])
temp_levels = np.digitize(temp_values, thresholds)
reference_levels = np.digitize(temperature_response(0), thresholds)
changed = temp_levels != reference_levels

# Count changed bits in the eight 3-bit codes relative to zero offset.
bit_changes = []
for levels_at_t in temp_levels:
    flips = [int(a ^ b).bit_count() for a, b in zip(levels_at_t, reference_levels)]
    bit_changes.append(sum(flips))

# %% Compare the same CDC at the reference temperature and 0.10 °C warmer
# Zoom in on the first laser wavelength. All four wavelengths enter the readout.
laser_nm = sample_nm[0]
zoom_nm = np.linspace(laser_nm - 0.020, laser_nm + 0.020, 401)
zoom_freq = C_LIGHT / (zoom_nm * 1e-9)
row_weights = weight_rows[1]

overview_nm = np.linspace(1520, 1580, 6001)
overviews = []
spectra = []
readout = []
codes = []
for delta_c in [0, 0.10]:
    device = ContraDCPUF(device_id=0, temperature_offset_K=delta_c)
    overviews.append(np.abs(device.drop_amplitudes(C_LIGHT / (overview_nm * 1e-9))[:, 0]) ** 2)
    spectra.append(np.abs(device.drop_amplitudes(zoom_freq)[:, 0]) ** 2)

    power = np.abs(device.drop_amplitudes(sample_freq)[:, 0]) ** 2
    bar_sum = np.sum(power * (1 + row_weights) / 2)
    cross_sum = np.sum(power * (1 - row_weights) / 2)
    y = (bar_sum - cross_sum) / (bar_sum + cross_sum)
    readout.append(y)
    codes.append(format(np.digitize(y, thresholds), "03b"))

# Local shift at equal power on this falling spectral edge
power_at_laser = [curve[len(zoom_nm) // 2] for curve in spectra]
warm_nm = np.interp(power_at_laser[0], spectra[1][::-1], zoom_nm[::-1])
shift_pm = (warm_nm - laser_nm) * 1000

# %% PUF spectrum, fixed laser wavelength and resulting response
fig, axes = plt.subplot_mosaic([["full", "full"], ["zoom", "output"]],
                               figsize=(11, 6.5), layout="constrained")
full = axes["full"]
zoom = axes["zoom"]
output = axes["output"]

# The two spectra nearly overlap at this scale.
full.plot(overview_nm, overviews[0], "k-", lw=1.2, label="Reference")
full.plot(overview_nm, overviews[1], "k--", lw=1, label="+0.10 °C")
full.scatter(sample_nm, sample_power, color="black", s=40, zorder=3, label="Laser wavelengths")
full.set(xlim=(1520, 1580), ylim=(0, 1.24), ylabel="CDC power", xlabel="Wavelength (nm)")
full.set_xticks([1520, *sample_nm, 1580])
full.legend(loc="upper center", ncol=3, frameon=False)
full.set_title("a   Simulated PUF spectrum", loc="left")

# At the same wavelength, the two temperatures give different powers.
zoom.axvline(laser_nm, color="0.6", lw=1)
zoom.plot(zoom_nm, spectra[0], "k-")
zoom.plot(zoom_nm, spectra[1], "k--")
zoom.plot(laser_nm, power_at_laser[0], "ko")
zoom.plot(laser_nm, power_at_laser[1], "ko", mfc="white")
zoom.annotate(f"{power_at_laser[0]:.5f}", (laser_nm, power_at_laser[0]),
              xytext=(-8, -17), textcoords="offset points", ha="right")
zoom.annotate(f"{power_at_laser[1]:.5f}", (laser_nm, power_at_laser[1]),
              xytext=(8, 8), textcoords="offset points")
zoom.set_xticks([laser_nm - 0.02, laser_nm, laser_nm + 0.02])
zoom.ticklabel_format(useOffset=False)
zoom.set(xlabel="Wavelength (nm)", ylabel="CDC power")
zoom.set_title("b   Fixed laser at 1530 nm", loc="left")

# Combine all four powers using the second set of weights.
delta_t = np.linspace(0, 0.12, 25)
row2 = [temperature_response(t)[1] for t in delta_t]
output.plot(delta_t, row2, "k-")
output.axhline(0.25, color="0.45", ls=":", lw=1.5)
output.plot(0, readout[0], "ko")
output.plot(0.10, readout[1], "ko", mfc="white")
output.text(0.003, 0.25009, "Above threshold: 101")
output.text(0.003, 0.24978, "Below threshold: 100")
output.set(xlabel="Temperature change (°C)", ylabel="Normalized response",
           ylim=(0.2495, 0.2516), yticks=[0.2495, 0.2500, 0.2505, 0.2510, 0.2515])
output.set_title("c   Four-wavelength response, row 2", loc="left")

for ax in axes.values():
    ax.spines[["top", "right"]].set_visible(False)
figure_dir = ROOT / "prelink/photonlock_mesh_readout/amin_scripts"
fig.savefig(figure_dir / "temperature_response.png", dpi=240)
fig.savefig(figure_dir / "temperature_response.pdf")
plt.show()
