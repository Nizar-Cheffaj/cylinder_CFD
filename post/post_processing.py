"""
Post-processing of one 2D cylinder run (STAR-CCM+ exports).

Reads the monitors and the tables of a run, checks the run, analyses the shedding onset,
the periodic regime, the spectra, the wall quantities and the wake.
Figures (PNG) and the data behind them (CSV) are saved in <run>/post.
"""

import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.signal.windows import hann


# ===== 0. Settings =====

# --- Run (change for every run)
base_dir = r"C:\Users\nizar\Desktop\Cylinder_CFD"
case = "Re0100"                  # case name used in the file prefix
case_dir = "Re0100_2D"           # case folder
run = "M2_dt0p020"               # run folder: <mesh>_<dt>
dt = 0.02                        # time step [D/U]
n_inner = 10                     # inner iterations per time step
t_stat = 150                     # start of the Field Mean averages [D/U]
t_fit = (12, 40)                 # exponential-growth window, chosen on the semilog plot of each run

run_dir = os.path.join(base_dir, case_dir, run)
monitors_dir = os.path.join(run_dir, "monitors")
tables_dir = os.path.join(run_dir, "tables")
post_dir = os.path.join(run_dir, "post")
os.makedirs(post_dir, exist_ok=True)
prefix = f"{case}_{run}_"

# --- Reference quantities (non-dimensional run: rho = U = D = 1)
D = 1
U = 1

# --- Signal analysis (same for all runs)
t_skip = 0.5                     # start-up excluded from the Cl/Cd analysis (impulsive start)
peak_prominence = 1e-3           # minimum prominence of the Cl maxima and minima
tol_inner = 1e-5                 # inner convergence: change of Cl between two iterations
sat_level = 0.99                 # saturation: first cycle with amplitude >= sat_level x final amplitude
n_cycles_final = 10              # last cycles averaged for the final amplitude
n_periods_conv = 5               # periods per window in the statistical-convergence check
n_periods_zoom = 4               # periods of Cl shown in the zoom of the periodic regime

# --- Spectra
n_harmonics = 3                  # harmonics read from the spectra
harm_search_bins = 2             # search half-width around n*f_vs [bins]
f_plot_max = 6                   # x-axis limit of the spectra [f/f_vs]
plot_range = 1e-6                # y-axis bottom of the spectra = peak x plot_range
plot_headroom = 2                # y-axis top of the spectra = peak x plot_headroom

# --- Wall and wake
theta_check = 30                 # deg, where the sign of Cf is checked (attached flow: Cf > 0)
x_base = 0.5                     # x/D of the cylinder base (start of the recirculation length)
x_axis_stations = [3, 5, 7, 10, 20]   # x/D where the mean velocity on the axis is read
x_profiles = [1.06, 1.54, 2.02]       # x/D of the vertical profiles (Parnaudeau et al. 2008)
x_tol = 1e-3                     # tolerance to select the points of each profile by x

# --- Figure style (applied to every figure)
fig_dpi = 200
fig_size_2rows = (7, 6)          # inches, two panels stacked
fig_size_1x2 = (9, 5)            # inches, two panels side by side
fig_size_2x2 = (10, 7)           # inches, 2 x 2 panels
theta_tick_step = 30             # deg, x ticks of the wall figures
signal_labels = {"cl": r"$C_l$", "cd": r"$C_d$",
                 "u_probe": r"$u$ (probe)", "v_probe": r"$v$ (probe)"}
plt.rcParams.update({
    "figure.figsize": (7, 4.5),  # inches, single-panel figures
    "font.size": 11,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "axes.spines.top": False,    # no top/right frame
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.frameon": False,
    "mathtext.fontset": "cm",    # LaTeX-like font for symbols
    "savefig.bbox": "tight",     # no cut labels, no extra white margin
})

# --- STAR-CCM+ column names -> short names
rename_map = {
    "Physical Time": "t",
    "Iteration": "iter",
    "X": "x",
    "Y": "y",
    "Z": "z",
    "Pressure": "p",
    "Mean of Pressure": "p_mean",
    "Mean of Velocity[i]": "u_mean",
    "Mean of Velocity[j]": "v_mean",
    "Vorticity[k]": "omega_z",
    "Convective Courant Number": "courant",
    "Mean of Wall Shear Stress[i]": "tau_x_mean",
    "Mean of Wall Shear Stress[j]": "tau_y_mean",
    "Wall Shear Stress: Magnitude": "tau_mag",
    "Solver Elapsed Time per Time Step": "t_step_wall",
}


# ===== 1. Read and rename =====

files = sorted(glob.glob(os.path.join(monitors_dir, "*.csv"))
               + glob.glob(os.path.join(tables_dir, "*.csv")))

data = {}                                         # short file name -> table
for f in files:
    short_name = os.path.basename(f).replace(prefix, "").replace(".csv", "")
    table = pd.read_csv(f)
    # STAR headers: drop the units "(...)" and " Monitor", then apply the short names
    table.columns = table.columns.str.split(" (", regex=False).str[0].str.replace(" Monitor", "")
    data[short_name] = table.rename(columns=rename_map)

# One table with all the per-time-step monitors, indexed by the time-step number
frames = []
for table in data.values():
    if "t" in table.columns:
        step = np.rint(table["t"] / dt).astype(int)
        frames.append(table.set_index(step).drop(columns="t"))
mon = pd.concat(frames, axis=1)
mon["t"] = mon.index * dt
mon.index.name = "step"

n_steps = len(mon)
nan_cols = mon.columns[mon.isna().any()].tolist()

print(f"=== 1. Read: {case} {run} ===")
print(f"  files read:              {len(data)}")
print(f"  time steps:              {n_steps}  (t = {mon['t'].iloc[0]:.2f} - {mon['t'].iloc[-1]:.2f})")
print(f"  columns with NaN:        {nan_cols if nan_cols else 'none'}")
print(f"  cl_iter rows:            {len(data['cl_iter'])}  (expected {n_steps * n_inner})")


# ===== 2. Run checks =====

reg = mon.loc[mon["t"] >= t_stat].copy()          # periodic regime (Field Mean window)
regime = mon["t"].to_numpy() >= t_stat            # same selection, as a mask over all the steps

cd_fx_err = (mon["cd"] / (2 * mon["fx"]) - 1).abs().max()     # Cd = 2 Fx with rho = U = D = 1
mass_imb_max = mon["mass_imbalance"].abs().max()
mass_imb_reg = reg["mass_imbalance"].abs().max()
p_inf = reg["p_inlet"].mean()                     # reference pressure for Cp (sections 6 and 7)

print("\n=== 2. Run checks ===")
print(f"  max |Cd/(2 Fx) - 1|:     {cd_fx_err:.2e}")
print(f"  max |mass imbalance|:    {mass_imb_max:.2e} (full run), {mass_imb_reg:.2e} (regime)")
print(f"  p_inf (regime):          {p_inf:.4f}")

# Courant number: maximum over the domain at each time step
if "courant_max" in mon.columns:
    courant_reg = reg["courant_max"].max()
    print(f"  max Courant (regime):    {courant_reg:.2f}")

    fig, ax = plt.subplots()
    ax.plot(mon["t"], mon["courant_max"], label="Courant max")
    ax.axhline(courant_reg, color="C3", linestyle="--",
               label=rf"max for $t \geq$ {t_stat}: {courant_reg:.2f}")
    ax.set_xlabel(r"$t\,U/D$")
    ax.set_ylabel("Courant max")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(post_dir, "courant_max.png"), dpi=fig_dpi)
    plt.close(fig)

    mon[["t", "courant_max"]].to_csv(os.path.join(post_dir, "courant_max.csv"), index=False)
else:
    print("  courant_max not found in the monitors: Courant check skipped")

# Inner convergence from Cl at every inner iteration: rows = time steps, columns = iterations
cl_iter = data["cl_iter"]["cl_iter"].to_numpy().reshape(-1, n_inner)
align_err = np.abs(cl_iter[:, -1] - mon["cl"].to_numpy()).max()   # last iteration = Cl at the end of the step
d_iter = np.diff(cl_iter, axis=1)                                 # change between successive iterations
n_iter = (np.abs(d_iter) > tol_inner).sum(axis=1) + 1             # iterations needed to get below tol_inner

print(f"  cl_iter vs cl alignment: {align_err:.1e}")
print(f"  inner iterations needed: median {np.median(n_iter[regime]):.0f}, "
      f"max {n_iter[regime].max()} (regime, tol {tol_inner:.0e})")
print(f"  max |Cl last - Cl previous iteration| (regime): {np.abs(d_iter[regime, -1]).max():.2e}")


# ===== 3. Shedding onset =====

after_start = mon["t"] > t_skip
t = mon.loc[after_start, "t"].to_numpy()
cl = mon.loc[after_start, "cl"].to_numpy()
cd = mon.loc[after_start, "cd"].to_numpy()

i_max, _ = find_peaks(cl, prominence=peak_prominence)
i_min, _ = find_peaks(-cl, prominence=peak_prominence)
t_max, t_min = t[i_max], t[i_min]

# Amplitude per cycle: each maximum paired with the following minimum
n_pairs = min(len(i_max), len(i_min))
order = np.sign(t_min[:n_pairs] - t_max[:n_pairs])     # +1: min after max, -1: min before max
if not (np.all(order > 0) or np.all(order < 0)):
    print("  WARNING: Cl maxima and minima are not paired consistently: check the amplitude per cycle")
A = (cl[i_max[:n_pairs]] - cl[i_min[:n_pairs]]) / 2     # half peak-to-peak: removes the mean
t_A = (t_max[:n_pairs] + t_min[:n_pairs]) / 2           # time of the amplitude: halfway between the peaks

# Linear growth: A ~ exp(sigma t) in the fit window
fit = (t_A > t_fit[0]) & (t_A < t_fit[1])
sigma, lnA0 = np.polyfit(t_A[fit], np.log(A[fit]), 1)
t_double = np.log(2) / sigma

# Saturation: first cycle that reaches sat_level of the final amplitude
A_final = A[-n_cycles_final:].mean()
t_sat = t_A[np.argmax(A >= sat_level * A_final)]

# Cycle by cycle (maximum to maximum): period, Strouhal number, mean Cd
T_k = np.diff(t_max)
St_k = D / (U * T_k)
t_k = (t_max[:-1] + t_max[1:]) / 2
cd_cycle = np.array([cd[i_max[k]:i_max[k + 1]].mean() for k in range(len(i_max) - 1)])

print("\n=== 3. Shedding onset ===")
print(f"  growth rate sigma:       {sigma:.4f}  (fit on {fit.sum()} cycles, t = {t_fit[0]} - {t_fit[1]})")
print(f"  doubling time:           {t_double:.2f}")
print(f"  saturation ({sat_level:.0%}):        t = {t_sat:.1f}")
print(f"  cycles:                  {len(T_k)}, St from {St_k[0]:.4f} (first) to {St_k[-1]:.4f} (last)")

# Figure: Cl amplitude envelope with the exponential fit
t_fit_line = t_A[fit][[0, -1]]                   # first and last cycle used in the fit

fig, ax = plt.subplots()
ax.semilogy(t_A, A, "o", label="amplitude per cycle")
ax.semilogy(t_A[fit], A[fit], "o", color="C3", label="cycles used in the fit")
ax.semilogy(t_fit_line, np.exp(lnA0 + sigma * t_fit_line), color="C3",
            label=rf"fit: $\sigma$ = {sigma:.4f}")
ax.axvline(t_sat, color="0.4", linestyle=":", label=f"saturation ({sat_level:.0%}): t = {t_sat:.1f}")
ax.set_xlabel(r"$t\,U/D$")
ax.set_ylabel(r"$C_l$ amplitude")
ax.grid(True, which="minor", alpha=0.12)         # light minor grid on the log axis
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(post_dir, "cl_envelope.png"), dpi=fig_dpi)
plt.close(fig)

pd.DataFrame({"t_A": t_A, "A": A}).to_csv(os.path.join(post_dir, "cl_envelope.csv"), index=False)

# Figure: full Cl(t) and Cd(t) histories with the cycle quantities
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=fig_size_2rows)

ax1.plot(t, cl, linewidth=0.6, label=r"$C_l$")
ax1.plot(t_A, A, "o", color="C3", label="amplitude per cycle")
ax1.axvline(t_sat, color="0.4", linestyle=":", label=f"saturation ({sat_level:.0%}): t = {t_sat:.1f}")
ax1.set_ylabel(r"$C_l$")
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)   # above the top panel, one row

ax2.plot(t, cd, linewidth=0.6, label=r"$C_d$")
ax2.plot(t_k, cd_cycle, "o", color="C3", label="mean per cycle")
ax2.axvline(t_sat, color="0.4", linestyle=":")
ax2.set_xlabel(r"$t\,U/D$")
ax2.set_ylabel(r"$C_d$")
ax2.legend(loc="lower right", ncol=2)

fig.tight_layout()
fig.savefig(os.path.join(post_dir, "cl_cd_full.png"), dpi=fig_dpi)
plt.close(fig)

pd.DataFrame({"t": t, "cl": cl, "cd": cd}).to_csv(os.path.join(post_dir, "cl_cd_full.csv"), index=False)


# ===== 4. Periodic-regime statistics =====

# Window: whole periods between the first and the last Cl maximum after t_stat
k_reg = np.where(t_max >= t_stat)[0]
k0, k1 = k_reg[0], k_reg[-1]
N = k1 - k0                                      # number of whole periods
T = (t_max[k1] - t_max[k0]) / N
St_peaks = D / (U * T)

win = slice(i_max[k0], i_max[k1])                # statistics window (last maximum excluded)
cd_mean = cd[win].mean()
cd_amp = (cd[win].max() - cd[win].min()) / 2
cl_amp = (cl[win].max() - cl[win].min()) / 2
cl_rms = np.sqrt(np.mean(cl[win] ** 2))
cl_mean = cl[win].mean()

# Statistical convergence: windows of n_periods_conv whole periods
cd_conv, rms_conv = [], []
for k in range(k0, k1 - n_periods_conv + 1, n_periods_conv):
    wk = slice(i_max[k], i_max[k + n_periods_conv])
    cd_conv.append(cd[wk].mean())
    rms_conv.append(np.sqrt(np.mean(cl[wk] ** 2)))
cd_conv, rms_conv = np.array(cd_conv), np.array(rms_conv)

print("\n=== 4. Periodic regime ===")
print(f"  window:                  {N} periods, t = {t_max[k0]:.2f} - {t_max[k1]:.2f}")
print(f"  mean period:             {T:.4f}")
print(f"  St (peaks):              {St_peaks:.5f}")
print(f"  Cd mean:                 {cd_mean:.4f}")
print(f"  Cd oscillation:          {cd_amp:.4f}")
print(f"  Cl amplitude:            {cl_amp:.4f}")
print(f"  Cl rms:                  {cl_rms:.4f}  (rms/amplitude {cl_rms / cl_amp:.4f}, sine 0.7071)")
print(f"  Cl mean:                 {cl_mean:.2e}  ({cl_mean / cl_amp:.2%} of the amplitude)")
print(f"  spread over {len(cd_conv)} windows of {n_periods_conv} periods: "
      f"Cd {(cd_conv.max() - cd_conv.min()) / cd_conv.mean():.2e}, "
      f"Cl rms {(rms_conv.max() - rms_conv.min()) / rms_conv.mean():.2e}")

# Figure: Strouhal number cycle by cycle (shedding onset -> periodic regime)
fig, ax = plt.subplots()
ax.plot(t_k, St_k, "o-", label="St per cycle")
ax.axhline(St_peaks, color="C3", linestyle="--", label=f"periodic regime: St = {St_peaks:.4f}")
ax.axvline(t_sat, color="0.4", linestyle=":", label=f"saturation ({sat_level:.0%}): t = {t_sat:.1f}")
ax.set_xlabel(r"$t\,U/D$")
ax.set_ylabel(r"$St$")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(post_dir, "st_cycles.png"), dpi=fig_dpi)
plt.close(fig)

pd.DataFrame({"t_k": t_k, "T_k": T_k, "St_k": St_k, "cd_cycle": cd_cycle}).to_csv(
    os.path.join(post_dir, "cycles.csv"), index=False)

# Figure: zoom on the last periods of the window (Cd oscillates at twice the Cl frequency)
zoom = slice(i_max[k1 - n_periods_zoom], i_max[k1] + 1)      # +1: include the last maximum
t_peaks_zoom = t_max[k1 - n_periods_zoom:k1 + 1]             # Cl maxima = period boundaries

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=fig_size_2rows)

ax1.plot(t[zoom], cl[zoom], label=r"$C_l$")
ax1.axhline(cl_amp, color="C3", linestyle="--", label=rf"$\pm$ amplitude = {cl_amp:.4f}")
ax1.axhline(-cl_amp, color="C3", linestyle="--")
ax1.set_ylabel(r"$C_l$")
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

ax2.plot(t[zoom], cd[zoom], label=r"$C_d$")
ax2.axhline(cd_mean, color="C3", linestyle="--", label=f"mean = {cd_mean:.4f}")
ax2.set_xlabel(r"$t\,U/D$")
ax2.set_ylabel(r"$C_d$")
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

for ax in (ax1, ax2):                                        # Cl period boundaries on both panels
    for tp in t_peaks_zoom:
        ax.axvline(tp, color="0.6", linestyle=":", linewidth=0.8)

fig.tight_layout()
fig.savefig(os.path.join(post_dir, "cl_cd_zoom.png"), dpi=fig_dpi)
plt.close(fig)

pd.DataFrame({"t": t[zoom], "cl": cl[zoom], "cd": cd[zoom]}).to_csv(
    os.path.join(post_dir, "cl_cd_zoom.csv"), index=False)


# ===== 5. Spectra =====
# FFT from t_stat to the last sample, independent of the peak method (leakage accepted)

signals = {
    "cl": reg["cl"].to_numpy(),
    "cd": reg["cd"].to_numpy(),
    "u_probe": reg["u_probe"].to_numpy(),
    "v_probe": reg["v_probe"].to_numpy(),
}

M = len(reg)                     # number of samples
L = M * dt                       # signal length [D/U]
f_res = 1 / L                    # frequency resolution [U/D]
window = hann(M, sym=False)      # periodic Hann window (spectral analysis)
freq = np.fft.rfftfreq(M, dt)    # one-sided frequencies [U/D]

# One-sided amplitude spectra: a sine of amplitude a gives a peak of about a
spectra = {}
for name, sig in signals.items():
    sig_w = (sig - sig.mean()) * window          # mean removed, then windowed
    spectra[name] = 2 * np.abs(np.fft.rfft(sig_w)) / window.sum()

# Shedding frequency: dominant peak of Cl (bin 0 excluded),
# refined with a parabola through the log amplitude of the 3 bins around it
k_peak = np.argmax(spectra["cl"][1:]) + 1
a, b, c = np.log(spectra["cl"][k_peak - 1:k_peak + 2])
delta = 0.5 * (a - c) / (a - 2 * b + c)          # peak offset from bin k_peak, in bins (-0.5 ... 0.5)

f_vs = (k_peak + delta) * f_res
St_bin = freq[k_peak] * D / U
St_fft = f_vs * D / U

print("\n=== 5. Spectra ===")
print(f"  FFT window:              t = {reg['t'].iloc[0]:.2f} - {reg['t'].iloc[-1]:.2f}, {M} samples, "
      f"df = {f_res:.5f} ({f_res * D / U / St_peaks:.1%} of St)")
print(f"  St FFT, nearest bin:     {St_bin:.5f}  ({St_bin / St_peaks - 1:+.3%} vs peaks)")
print(f"  St FFT, interpolated:    {St_fft:.5f}  ({St_fft / St_peaks - 1:+.3%} vs peaks, "
      f"{(St_fft - St_peaks) * U / D / f_res:+.3f} bins)")

# Harmonics: local maximum within +-harm_search_bins around n*f_vs
print("  harmonic amplitudes:")
for name, amp in spectra.items():
    line = f"    {name:8s}"
    for n in range(1, n_harmonics + 1):
        j = int(round(n * f_vs / f_res))
        j_lo = max(1, j - harm_search_bins)
        j_hi = min(len(amp), j + harm_search_bins + 1)
        line += f"  {n}f: {amp[j_lo:j_hi].max():.3e}"
    print(line)

# Figure: one-sided amplitude spectra, frequency normalised by the shedding frequency
fig, axes = plt.subplots(2, 2, sharex=True, figsize=fig_size_2x2)
for ax, (name, amp) in zip(axes.flat, spectra.items()):
    ax.semilogy(freq / f_vs, amp, linewidth=1)
    for n in range(1, n_harmonics + 1):
        ax.axvline(n, color="0.6", linestyle=":", linewidth=0.8)
    ax.set_xlim(0, f_plot_max)
    ax.set_ylim(amp.max() * plot_range, amp.max() * plot_headroom)   # hide the leakage tail far below the peak
    ax.set_title(signal_labels[name])
    ax.grid(True, which="minor", alpha=0.12)
for ax in axes[:, 0]:
    ax.set_ylabel("amplitude")
for ax in axes[1]:
    ax.set_xlabel(r"$f/f_{vs}$")
fig.tight_layout()
fig.savefig(os.path.join(post_dir, "spectra.png"), dpi=fig_dpi)
plt.close(fig)

spec_csv = pd.DataFrame(spectra)                 # one amplitude column per signal
spec_csv.insert(0, "f", freq)
spec_csv.insert(1, "f_over_fvs", freq / f_vs)
spec_csv.to_csv(os.path.join(post_dir, "spectra.csv"), index=False)


# ===== 6. Wall =====
# theta measured from the front stagnation point (theta = 0 upstream), 0-360,
# upper side 0-180, lower side 180-360; theta_side = 0-180 on both sides

for name in ["wall_pressure", "wall_tau"]:
    table = data[name]
    table["theta"] = np.degrees(np.arctan2(table["y"], -table["x"])) % 360
    data[name] = table.sort_values("theta")

# Mean pressure coefficient
theta_cp = data["wall_pressure"]["theta"].to_numpy()
cp_wall = 2 * (data["wall_pressure"]["p_mean"].to_numpy() - p_inf)
upper_cp = theta_cp <= 180
theta_side_cp = np.where(upper_cp, theta_cp, 360 - theta_cp)

cp_stag = np.interp(0, theta_cp, cp_wall)
cp_base = np.interp(180, theta_cp, cp_wall)

# Mean skin friction: tangential component of the wall shear stress,
# positive in the flow direction on both sides (attached flow)
theta_cf = data["wall_tau"]["theta"].to_numpy()
tau_x = data["wall_tau"]["tau_x_mean"].to_numpy()
tau_y = data["wall_tau"]["tau_y_mean"].to_numpy()
theta_rad = np.radians(theta_cf)
upper_cf = theta_cf <= 180
theta_side_cf = np.where(upper_cf, theta_cf, 360 - theta_cf)

tau_t = tau_x * np.sin(theta_rad) + tau_y * np.cos(theta_rad)
cf = 2 * np.where(upper_cf, tau_t, -tau_t)      # rho = U = 1

print("\n=== 6. Wall ===")
print(f"  Cp stagnation:           {cp_stag:.4f}")
print(f"  Cp base:                 {cp_base:.4f}")

# Per side: minimum Cp, sign check of Cf, separation angle (Cf from + to -)
cp_min, theta_cp_min, theta_sep_side = {}, {}, {}
for side, mask_cp, mask_cf in (("upper", upper_cp, upper_cf), ("lower", ~upper_cp, ~upper_cf)):
    i = np.argmin(cp_wall[mask_cp])
    cp_min[side] = cp_wall[mask_cp][i]
    theta_cp_min[side] = theta_side_cp[mask_cp][i]

    th = theta_side_cf[mask_cf]
    c = cf[mask_cf]
    order = np.argsort(th)                       # increasing angle from the stagnation point
    th, c = th[order], c[order]
    cf_check = c[np.argmin(np.abs(th - theta_check))]
    i = np.where(np.diff(np.sign(c)) < 0)[0][0]  # first change of sign + -> -
    theta_sep_side[side] = th[i] - c[i] * (th[i + 1] - th[i]) / (c[i + 1] - c[i])

    print(f"  {side} side:              Cp min {cp_min[side]:.4f} at {theta_cp_min[side]:.2f} deg, "
          f"Cf at {theta_check} deg {cf_check:+.5f} (must be > 0), "
          f"separation {theta_sep_side[side]:.2f} deg")

theta_sep = (theta_sep_side["upper"] + theta_sep_side["lower"]) / 2   # mean separation angle

# Figures: Cp(theta) and Cf(theta), upper and lower side overlapped, with the separation angle
wall_plots = [
    ("cp", r"$C_p$", theta_cp, theta_side_cp, cp_wall, upper_cp),
    ("cf", r"$C_f$", theta_cf, theta_side_cf, cf, upper_cf),
]
for name, ylabel, th, th_side, val, up in wall_plots:
    fig, ax = plt.subplots()
    ax.plot(th_side[~up], val[~up], color="C3", label="lower side")
    ax.plot(th_side[up], val[up], "o", color="C0", markerfacecolor="none", label="upper side")
    ax.axvline(theta_sep, color="0.4", linestyle="--",
               label=rf"separation: $\theta$ = {theta_sep:.2f}$^\circ$")
    ax.axhline(0, color="0.3", linewidth=0.8)
    ax.set_xlim(0, 180)
    ax.set_xticks(np.arange(0, 180 + theta_tick_step, theta_tick_step))
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(post_dir, f"{name}_theta.png"), dpi=fig_dpi)
    plt.close(fig)

    pd.DataFrame({
        "theta": th,
        "theta_side": th_side,
        "side": np.where(up, "upper", "lower"),
        name: val,
    }).to_csv(os.path.join(post_dir, f"{name}_theta.csv"), index=False)

# Drag split: pressure and friction contributions, integrated over the closed circle
theta_cp_closed = np.radians(np.append(theta_cp, theta_cp[0] + 360))
cp_closed = np.append(cp_wall, cp_wall[0])
cd_p = 0.5 * np.trapezoid(cp_closed * np.cos(theta_cp_closed), theta_cp_closed)

theta_cf_closed = np.radians(np.append(theta_cf, theta_cf[0] + 360))
tau_x_closed = np.append(tau_x, tau_x[0])
cd_f = np.trapezoid(tau_x_closed, theta_cf_closed)

cd_tot = cd_p + cd_f

print(f"  Cd pressure:             {cd_p:.4f}")
print(f"  Cd friction:             {cd_f:.4f}  ({cd_f / cd_tot:.1%} of the total)")
print(f"  Cd total:                {cd_tot:.4f}  ({cd_tot / cd_mean - 1:+.2%} vs Cd mean of section 4)")


# ===== 7. Wake =====

# --- Wake axis (y = 0)
wake = data["wake_y0"].sort_values("x")
x = wake["x"].to_numpy()
u = wake["u_mean"].to_numpy()
cp_axis = 2 * (wake["p_mean"].to_numpy() - p_inf)

# Recirculation length: first change of sign of u (negative -> positive), linear interpolation
i0 = np.where(np.diff(np.sign(u)) > 0)[0][0]
x0 = x[i0] - u[i0] * (x[i0 + 1] - x[i0]) / (u[i0 + 1] - u[i0])
Lr = x0 - x_base

i_umin = np.argmin(u)
u_min, x_umin = u[i_umin], x[i_umin]
u_stations = np.interp(x_axis_stations, x, u)

print("\n=== 7. Wake ===")
print(f"  Lr:                      {Lr:.4f}  (x0 = {x0:.4f})")
print(f"  Umin:                    {u_min:.4f} at x = {x_umin:.4f}")
print(f"  Cp on the axis at base:  {cp_axis[0]:.4f}")
for xs, us in zip(x_axis_stations, u_stations):
    print(f"  mean u at x = {xs:>2}:        {us:.4f}")

# Figure: mean u and Cp on the wake axis
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=fig_size_2rows)

ax1.plot(x, u, label=r"$\overline{u}/U$")
ax1.axhline(0, color="0.3", linewidth=0.8)
ax1.plot(x_umin, u_min, "o", color="C3",
         label=rf"$U_{{min}}$ = {u_min:.3f} at $x/D$ = {x_umin:.2f}")
ax1.axvline(x0, color="0.4", linestyle="--", label=rf"end of recirculation: $L_r$ = {Lr:.3f}")
ax1.set_ylabel(r"$\overline{u}/U$")
ax1.legend(loc="lower right")

ax2.plot(x, cp_axis, label=r"$C_p$")
ax2.axvline(x0, color="0.4", linestyle="--")
ax2.set_xlabel(r"$x/D$")
ax2.set_ylabel(r"$C_p$")
ax2.legend(loc="lower right")

fig.tight_layout()
fig.savefig(os.path.join(post_dir, "wake_axis.png"), dpi=fig_dpi)
plt.close(fig)

pd.DataFrame({"x": x, "u_mean": u, "cp": cp_axis}).to_csv(
    os.path.join(post_dir, "wake_axis.csv"), index=False)

# --- Vertical profiles in the near wake
prof = data["profile"]
prof_tables = []                                 # sorted table of each station, for the CSV

fig, (ax_u, ax_v) = plt.subplots(1, 2, sharey=True, figsize=fig_size_1x2)

for xs in x_profiles:
    p = prof[np.isclose(prof["x"], xs, atol=x_tol)].sort_values("y")
    y_p = p["y"].to_numpy()
    u_p = p["u_mean"].to_numpy()
    v_p = p["v_mean"].to_numpy()

    u_centre = np.interp(0, y_p, u_p)                          # profile value at y = 0
    u_axis = np.interp(xs, x, u)                               # same point read on the wake axis
    err_u = np.abs(u_p - np.interp(-y_p, y_p, u_p)).max()      # u symmetric:     u(y) =  u(-y)
    err_v = np.abs(v_p + np.interp(-y_p, y_p, v_p)).max()      # v antisymmetric: v(y) = -v(-y)
    print(f"  profile x = {xs:.2f}:        {len(p)} points, u at y = 0 {u_centre:.5f} "
          f"(axis {u_axis:.5f}), symmetry error u {err_u:.2e}, v {err_v:.2e}")

    ax_u.plot(u_p, y_p, label=f"$x/D$ = {xs:.2f}")
    ax_v.plot(v_p, y_p)
    prof_tables.append(p[["x", "y", "u_mean", "v_mean"]])

for ax in (ax_u, ax_v):
    ax.axvline(0, color="0.3", linewidth=0.8)
ax_u.set_xlabel(r"$\overline{u}/U$")
ax_v.set_xlabel(r"$\overline{v}/U$")
ax_u.set_ylabel(r"$y/D$")
ax_u.legend(loc="upper left")

fig.tight_layout()
fig.savefig(os.path.join(post_dir, "profiles.png"), dpi=fig_dpi)
plt.close(fig)

pd.concat(prof_tables, ignore_index=True).to_csv(os.path.join(post_dir, "profiles.csv"), index=False)


print(f"\nFigures and CSV files saved in: {post_dir}")

plt.show()
