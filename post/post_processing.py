import pandas as pd
import numpy as np
import glob
import os
from scipy.signal import find_peaks
from scipy.signal.windows import hann
import matplotlib.pyplot as plt

#===============settings==============
monitors=r"C:\Users\nizar\Desktop\Cylinder_CFD\Re0100_2D\M2_dt0p020\monitors"
prefix="Re0100_M2_dt0p020_"
t_stat=150
n_inner=10
tol=1e-5
t_fit = (12, 40)   #choosen looking at plot - exp 
dt=0.02
n_harmonics = 3          # harmonics read from the spectra
harm_search_bins = 2     # search half-width around n*f_vs [bins]
f_plot_max = 6           # x-axis limit of the spectra [f/f_vs]
plot_range = 1e-6        # y-axis range below the peak
D=1
U=1
map = {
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


#read all csv files in monitors folder
files=sorted(glob.glob(os.path.join(monitors, "*.csv")))

dati={}
for f in files:
    short_name=os.path.basename(f).replace(prefix , "").replace(".csv", "")
    dati[short_name]=pd.read_csv(f)

  


#===========read and rename==============
ind=[]
frames=[]
for nome , df in dati.items():
    df.columns=df.columns.str.split(" (", regex=False).str[0].str.replace(" Monitor", "")
    dati[nome]=df.rename(columns=map)

for nome, df in dati.items():
    if "t" in df.columns:
        ind=np.rint(df["t"]/dt).astype(int)
        frames.append(df.set_index(ind).drop(columns="t"))
mon=pd.concat(frames, axis=1)
mon["t"]=mon.index*dt
mon.index.name= "step"                          #name of index
print(len(mon))
print(mon["t"].iloc[-1])
print(mon.isna().sum())
print(len(dati["cl_iter"]))

#================run checks===================
reg = mon.loc[mon["t"] >= t_stat].copy()

#test cd fx  cd=2fx
cd_fx_err=((mon["cd"]/(2*mon["fx"]))-1).abs().max()
max_mass_imbalance=mon["mass_imbalance"].abs().max()
mass_imb_reg=reg["mass_imbalance"].abs().max()
p_inf=reg["p_inlet"].mean()
#######################
####################### altri controlli da aggiungere
print(f"maximum relative difference cd & fx: {cd_fx_err: .4e}")
print(f"maximum mass imbalance (full run): {max_mass_imbalance: .3e}")
print(f"maximum mass imbalance (periodic regime): {mass_imb_reg: .3e}")
print(f"inlet pressure: {p_inf: .4f}")

#iteration convergence (cl_iter)
cl_iter = dati["cl_iter"]["cl_iter"].to_numpy().reshape(-1, n_inner)  # righe = passi, colonne = iterazioni
regime = mon["t"].to_numpy() >= t_stat                                 # True per i passi a regime

# controllo di allineamento: l'ultima iterazione di ogni passo deve coincidere con cl di fine passo
print(f"allineamento cl_iter / cl: {np.abs(cl_iter[:, -1] - mon['cl'].to_numpy()).max():.1e}")

d_iter = np.diff(cl_iter, axis=1)                  # variazioni tra iterazioni successive (con segno)  lavora su matrice
n_iter = (np.abs(d_iter) > tol).sum(axis=1) + 1    # conta le n iterazione sopra la tolleranza


print(f"iterazioni necessarie a regime: mediana {np.median(n_iter[regime]):.0f}, max {n_iter[regime].max()}")
print(f"|Cl10 - Cl9| massimo a regime: {np.abs(d_iter[regime, -1]).max():.2e}")


###analisi segnale
###nascita scedding
# maschera: escludo i picchi enormi dell'avvio esclusi primi 0.5 secondi
after_start = mon["t"] > 0.5            
t = mon.loc[after_start, "t"].to_numpy()
cl = mon.loc[after_start, "cl"].to_numpy()
i_max, _ = find_peaks(cl, prominence=1e-3)    #peak index --- position
t_max = t[i_max]
cl_max = cl[i_max]


i_min, _ = find_peaks(-cl, prominence=1e-3)
t_min = t[i_min]
cl_min = cl[i_min]


A = (cl_max - cl_min) / 2           # semi-ampiezza picco-picco: toglie l'effetto della media
t_A = (t_max + t_min) / 2           # istante a cui assegno l'ampiezza: a metà tra i due picchi



#instabilita cresce con A proporzionale a e^(sigma * t)
fit = (t_A > t_fit[0]) & (t_A < t_fit[1])        # maschera: solo il tratto rettilineo - ricavato dal plot - t_fit definito in settings
sigma, lnA0 = np.polyfit(t_A[fit], np.log(A[fit]), 1)

t_raddoppio=np.log(2) / sigma

print("===========")


#saturazione
A_fin = A[-10:].mean()    #ampiezza finale = media ultimi 10 
k_sat = np.argmax(A >= 0.99 * A_fin)
t_sat = t_A[k_sat]
print("============")
print(f"growth rate sigma={sigma}")
print(f"tempo di raddoppio: {t_raddoppio}")
print(f"saturation t={t_sat}")






#cicli
cd = mon.loc[after_start, "cd"].to_numpy()        # stessa maschera di t e cl: stesse posizioni
cd_ciclo = [cd[i_max[k]:i_max[k+1]].mean() for k in range(len(i_max) - 1)]  #cd medio su ogni ciclo - da massimo a massimo.
print(cd_ciclo)

T_k = np.diff(t_max)                     # tempo tra due picchi
St_k = D / (U * T_k)                     # con D = U = 1 è semplicemente 1/T_k  -- St per ogni ciclo. 
t_k = (t_max[:-1] + t_max[1:]) / 2       # istante di ogni ciclo (a metà)
print("============")
print(f"numero di periodo: {len(T_k)}")
print(St_k[:3])
print(St_k[-3:])

########PLOT###########
#inviluppo - linee che limitano cl
t_fit_lin=np.linspace(t_fit[0],t_fit[1],100)
plt.figure()
plt.semilogy(t_A, A, "o-")
plt.plot(t_fit_lin, lnA0 + sigma * t_fit_lin)
plt.xlabel("t"); plt.ylabel("A")
plt.grid(True, which="both")


plt.figure()
plt.plot(t, cl)
plt.plot(t_A,A,"ro")

plt.figure()
plt.plot(t,cd)
plt.plot(t_k,cd_ciclo)

plt.figure()
plt.plot(t_k,St_k)


###################################
#statistiche a regime  t>t_sta
k_reg = np.where(t_max >= t_stat)[0]     # posizioni dei massimi a regime
k0, k1 = k_reg[0], k_reg[-1]             # k0 e k1 indice primo e ultimo picco dopo cond regime (t>tstat)
N = k1 - k0                              #numero di periodi tra primo picco e ultimo picco


T = (t_max[k1] - t_max[k0]) / N
St_peaks = D / (U * T)

print("===========")
print(f"numero periodi interi regime: {N}")
print(f"media periodo regime: {T}")
print(f"strouhal medio regime: {St_peaks}")


# Statistiche a regime (29 periodi interi)
win = slice(i_max[k0], i_max[k1])       #questo va bene perche imax dei massimi di tutto cl
cd_mean = cd[win].mean()
cd_amp  = (cd[win].max() - cd[win].min()) / 2
cl_amp  = (cl[win].max() - cl[win].min()) / 2
cl_rms  = np.sqrt(np.mean(cl[win]**2))
cl_mean = cl[win].mean()
print(f"finestra: {N} periodi, periodo = {T:.2f}, t = {t_max[k0]:.2f} - {t_max[k1]:.2f}")
print(f"Cd medio        {cd_mean:.4f}")
print(f"oscillazione Cd {cd_amp:.4f}")
print(f"ampiezza Cl     {cl_amp:.4f}")
print(f"Cl rms          {cl_rms:.4f}   (rms/ampiezza = {cl_rms / cl_amp:.4f}, sinusoide = 0.7071)")
print(f"Cl medio        {cl_mean:.2e}   ({cl_mean / cl_amp:.2%} dell'ampiezza)")


# Convergenza statistica: finestre da 5 periodi
cd_fin, rms_fin = [], []
for k in range(k0, k1 - 4, 5):                  # inizio di ogni finestra: k0, k0+5, k0+10...
    wk = slice(i_max[k], i_max[k + 5])          # 5 periodi esatti
    cd_fin.append(cd[wk].mean())
    rms_fin.append(np.sqrt(np.mean(cl[wk]**2)))
    print(f"t = {t_max[k]:6.1f} - {t_max[k+5]:6.1f}   Cd = {cd_fin[-1]:.5f}   Cl rms = {rms_fin[-1]:.5f}")

cd_fin, rms_fin = np.array(cd_fin), np.array(rms_fin)
print(f"dispersione tra finestre: Cd {(cd_fin.max() - cd_fin.min()) / cd_fin.mean():.2e}, "
      f"Cl rms {(rms_fin.max() - rms_fin.min()) / rms_fin.mean():.2e}")

#############spettri FFT

signals = {
    "cl": reg["cl"].to_numpy(),
    "cd": reg["cd"].to_numpy(),
    "u_probe": reg["u_probe"].to_numpy(),
    "v_probe": reg["v_probe"].to_numpy(),
}

M = len(reg)                    # number of samples
L = M * dt                      # signal length [t U/D]
df = 1 / L                      # frequency resolution [f D/U]
window = hann(M, sym=False)     # periodic Hann window (spectral analysis)
freq = np.fft.rfftfreq(M, dt)   # one-sided frequencies [f D/U]   costruisce asse delle frequenze

# One-sided amplitude spectra: a sine of amplitude A gives a peak of about A
spectra = {}
for name, x in signals.items():
    x_w = (x - x.mean()) * window              # mean removed, then windowed
    spectra[name] = 2 * np.abs(np.fft.rfft(x_w)) / window.sum()   #qua facciamo propio l'fft dei vari segnali

print(f"FFT window: t = {reg['t'].iloc[0]:.2f} - {reg['t'].iloc[-1]:.2f}, "
      f"{M} samples, df = {df:.5f} ({df * D / U / St_peaks:.1%} of St)")

# Shedding frequency: dominant peak of Cl (bin 0 excluded),
# refined with a parabola through the log amplitude of the 3 bins around it
k = np.argmax(spectra["cl"][1:]) + 1
a, b, c = np.log(spectra["cl"][k - 1:k + 2])
delta = 0.5 * (a - c) / (a - 2 * b + c)        # peak offset from bin k, in bins (-0.5 ... 0.5)

f_vs = (k + delta) * df
St_bin = freq[k] * D / U
St_fft = f_vs * D / U

print(f"St FFT, nearest bin:  {St_bin:.5f}  ({St_bin / St_peaks - 1:+.3%} vs peaks)")
print(f"St FFT, interpolated: {St_fft:.5f}  ({St_fft / St_peaks - 1:+.3%} vs peaks, "
      f"{(St_fft - St_peaks) * U / D / df:+.3f} bins)")
print(f"St peaks:             {St_peaks:.5f}")


#alla ricerca delle armoniche
# Harmonics: local maximum within +-harm_search_bins around n*f_vs
print("Harmonic amplitudes:")
for name, A in spectra.items():
    line = f"  {name:8s}"
    for n in range(1, n_harmonics + 1):
        j = int(round(n * f_vs / df))
        j_lo = max(1, j - harm_search_bins)
        j_hi = min(len(A), j + harm_search_bins + 1)
        amp = A[j_lo:j_hi].max()
        line += f"  {n}f: {amp:.3e}"
    print(line)



fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for ax, (name, A) in zip(axes.flat, spectra.items()):
    ax.semilogy(freq / f_vs, A)
    for n in range(1, n_harmonics + 1):
        ax.axvline(n, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, f_plot_max)
    ax.set_ylim(A.max() * plot_range, A.max() * 2)   # hide the leakage tail far below the peak
    ax.set_title(name)
    ax.set_ylabel("amplitude")
    ax.grid(True, which="both", alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("f / f_vs")
fig.tight_layout()


####WALLLLL

x_p = dati["wall_pressure"]["x"].to_numpy()
y_p = dati["wall_pressure"]["y"].to_numpy()
theta_p = np.degrees(np.arctan2(y_p, -x_p)) % 360
dati["wall_pressure"]["theta"] = theta_p
dati["wall_pressure"] = dati["wall_pressure"].sort_values("theta")  #ho riordinato la tabella con theta crescente


x_t = dati["wall_tau"]["x"].to_numpy()
y_t = dati["wall_tau"]["y"].to_numpy()
theta_t = np.degrees(np.arctan2(y_t, -x_t)) % 360
dati["wall_tau"]["theta"] = theta_t
dati["wall_tau"] = dati["wall_tau"].sort_values("theta")

dati["wall_pressure"]["cp"] = 2 * (
    dati["wall_pressure"]["p_mean"] - p_inf
)

theta = dati["wall_pressure"]["theta"].to_numpy()
cp = dati["wall_pressure"]["cp"].to_numpy()



cp_stagnation = np.interp(0, theta, cp)
cp_base = np.interp(180, theta, cp)
print(f"Cp stagnation {cp_stagnation:.4f}, Cp base {cp_base:.4f}")

# Lato superiore: 0° - 180°
upper = theta <= 180

i_upper = np.argmin(cp[upper])
theta_upper = theta[upper][i_upper]
cp_upper = cp[upper][i_upper]

# Lato inferiore: 180° - 360°
lower = theta > 180

i_lower = np.argmin(cp[lower])
theta_lower = theta[lower][i_lower]
cp_lower = cp[lower][i_lower]

# Angolo equivalente sul lato inferiore
theta_lower_plot = 360 - theta_lower

print(f"\nCp minimo upper: {cp_upper:.4f} a {theta_upper:.2f}°")
print(f"Cp minimo lower: {cp_lower:.4f} a {theta_lower_plot:.2f}°")

plt.figure(figsize=(8, 5))

plt.plot(theta[upper], cp[upper], "ro",label="upper")
plt.plot(360 - theta[lower], cp[lower], "b-" ,label="lower")

plt.xlabel(r"$\theta$ [deg]")
plt.ylabel(r"$C_p$")
plt.xlim(0, 180)
plt.grid(True)
plt.legend()
plt.tight_layout()



##cf(teta)
theta = dati["wall_tau"]["theta"].to_numpy()
tau_x = dati["wall_tau"]["tau_x_mean"].to_numpy()
tau_y = dati["wall_tau"]["tau_y_mean"].to_numpy()

# 2. Componente tangenziale
theta_rad = np.radians(theta)

tau_t = tau_x * np.sin(theta_rad) + tau_y * np.cos(theta_rad)

# 3. Distinzione lato superiore e inferiore
upper = theta <= 180
lower = theta > 180

# Sul lato inferiore invertiamo il segno
tau_s = np.where(upper, tau_t, -tau_t)

# 4. Controllo del segno a circa 30°
theta_plot = np.where(upper, theta, 360 - theta)

i_up = np.argmin(np.abs(theta_plot[upper] - 30))
i_low = np.argmin(np.abs(theta_plot[lower] - 30))

print("Controllo tau_s a circa 30°:")
print(f"Upper: {tau_s[upper][i_up]:.5f}")
print(f"Lower: {tau_s[lower][i_low]:.5f}")



# 5. Calcolo Cf
cf = 2 * tau_s        #tau_s gia normalizzata

# Separazione dei due lati
theta_up = theta[upper]
cf_up = cf[upper]

# Lato inferiore: angolo equivalente e array invertiti
theta_low = (360 - theta[lower])[::-1]
cf_low = cf[lower][::-1]


# 6. Calcolo angolo di separazione

# Upper
i_sep_up = np.where(np.diff(np.sign(cf_up)) < 0)[0][0]

theta_sep_up = theta_up[i_sep_up] - (
    cf_up[i_sep_up] *
    (theta_up[i_sep_up + 1] - theta_up[i_sep_up]) /
    (cf_up[i_sep_up + 1] - cf_up[i_sep_up])
)

# Lower
i_sep_low = np.where(np.diff(np.sign(cf_low)) < 0)[0][0]

theta_sep_low = theta_low[i_sep_low] - (
    cf_low[i_sep_low] *
    (theta_low[i_sep_low + 1] - theta_low[i_sep_low]) /
    (cf_low[i_sep_low + 1] - cf_low[i_sep_low])
)

print(f"\nSeparazione upper: {theta_sep_up:.2f}°")
print(f"Separazione lower: {theta_sep_low:.2f}°")


# 7. Grafico

plt.figure(figsize=(8, 5))

plt.plot(theta_up, cf_up, "ro", label="Upper")
plt.plot(theta_low, cf_low, "b-", label="Lower")

plt.axhline(0, color="black", linewidth=0.8)
plt.axvline(theta_sep_up, color="red", linestyle="--",
            label=f"Sep. upper = {theta_sep_up:.1f}°")
plt.axvline(theta_sep_low, color="blue", linestyle="-.",
            label=f"Sep. lower = {theta_sep_low:.1f}°")

plt.xlabel(r"$\theta$ [deg]")
plt.ylabel(r"$C_f$")
plt.xlim(0, 180)
plt.grid(True)
plt.legend()
plt.tight_layout()




# 1. Cd di pressione

theta_p = np.radians(dati["wall_pressure"]["theta"].to_numpy())
cp = dati["wall_pressure"]["cp"].to_numpy()

# Chiudo il cerchio aggiungendo il primo punto a 360°
theta_p = np.append(theta_p, theta_p[0] + 2*np.pi)
cp = np.append(cp, cp[0])

# Integrale
cd_p = 0.5 * np.trapezoid(cp * np.cos(theta_p), theta_p)


# 2. Cd di attrito

theta_t = np.radians(dati["wall_tau"]["theta"].to_numpy())
tau_x = dati["wall_tau"]["tau_x_mean"].to_numpy()


# Chiudo il cerchio
theta_t = np.append(theta_t, theta_t[0] + 2*np.pi)
tau_x = np.append(tau_x, tau_x[0])

# Integrale
cd_f = np.trapezoid(tau_x, theta_t)


# 3. Cd totale e quota di attrito

cd_tot = cd_p + cd_f

quota_attrito = cd_f / cd_tot * 100


# 4. Confronto con il Cd della sezione 4

cd_ref = cd_mean

scarto = (cd_tot - cd_ref) / cd_ref * 100


# 5. Stampa risultati

print("RISULTATI DRAG")
print(f"Cd pressione:       {cd_p:.4f}")
print(f"Cd attrito:         {cd_f:.4f}")
print(f"Cd totale:          {cd_tot:.4f}")
print(f"Quota attrito:      {quota_attrito:.2f}%")

print(f"\nCd riferimento:     {cd_ref:.4f}")
print(f"Scarto:             {scarto:+.2f}%")


#================WAKE================

wake = dati["wake_y0"].sort_values("x")

x = wake["x"].to_numpy()
u = wake["u_mean"].to_numpy()
y = wake["y"].to_numpy()

print("Controllo wake:")
print(f"x min: {x.min():.3f}")
print(f"x max: {x.max():.3f}")
print(f"max |y|: {np.abs(y).max():.3f}")
print(f"numero punti: {len(wake)}")

# Punto in cui u passa da negativa a positiva
i_zero = np.where(np.diff(np.sign(u)) > 0)[0][0]

x0 = x[i_zero] - u[i_zero] * (
    (x[i_zero+1] - x[i_zero]) /
    (u[i_zero+1] - u[i_zero])
)

Lr = x0 - 0.5

print(f"x zero: {x0:.4f}")
print(f"Lr: {Lr:.4f} D")
# Velocità minima
u_min = u.min()

# Posizione della velocità minima
i_min = np.argmin(u)
x_min = x[i_min]

print(f"Umin: {u_min:.4f}")
print(f"x Umin: {x_min:.4f}")


# Velocità nelle diverse stazioni
x_stazioni = [3, 5, 7, 10, 20]

u_stazioni = np.interp(x_stazioni, x, u)

print("\nRecupero velocità:")
for i in range(len(x_stazioni)):
    print(f"x = {x_stazioni[i]}: u = {u_stazioni[i]:.4f}")

# Grafico velocità asse scia
plt.figure(figsize=(9, 5))

plt.plot(x, u, label="u mean")

plt.axhline(0, color="black", linewidth=0.8)

plt.axvline(x0, color="red", linestyle="--",
            label=f"x0 = {x0:.3f}")

plt.xlabel("x/D")
plt.ylabel("u/U")
plt.grid(True)
plt.legend()
plt.tight_layout()

wake["cp"] = 2 * (wake["p_mean"] - p_inf)

cp_wake = wake["cp"].to_numpy()

print(f"\nCp alla base: {cp_wake[0]:.4f}")
print(f"Cp a x = 20: {cp_wake[-1]:.4f}")

# Grafico Cp asse scia
plt.figure(figsize=(9, 5))

plt.plot(x, cp_wake, label="Cp wake")

# Linea verticale nel punto di fine ricircolo
plt.axvline(x0, color="red", linestyle="--",
            label=f"x0 = {x0:.3f}")

plt.xlabel("x/D")
plt.ylabel("$C_p$")
plt.grid(True)
plt.legend()
plt.tight_layout()


#================PROFILES WAKE================

prof = dati["profile"]

x_stazioni = [1.06, 1.54, 2.02]

# Prima stazione
prof1 = prof[np.isclose(prof["x"], x_stazioni[0], atol=1e-3)]
prof1 = prof1.sort_values("y")

# Seconda stazione
prof2 = prof[np.isclose(prof["x"], x_stazioni[1], atol=1e-3)]
prof2 = prof2.sort_values("y")

# Terza stazione
prof3 = prof[np.isclose(prof["x"], x_stazioni[2], atol=1e-3)]
prof3 = prof3.sort_values("y")

print("Numero punti:")
print(len(prof1))
print(len(prof2))
print(len(prof3))



# Array della scia sull'asse
x_wake = wake["x"].to_numpy()
u_wake = wake["u_mean"].to_numpy()

# Stazione 1
u_prof1 = np.interp(0, prof1["y"], prof1["u_mean"])
u_wake1 = np.interp(1.06, x_wake, u_wake)

# Stazione 2
u_prof2 = np.interp(0, prof2["y"], prof2["u_mean"])
u_wake2 = np.interp(1.54, x_wake, u_wake)

# Stazione 3
u_prof3 = np.interp(0, prof3["y"], prof3["u_mean"])
u_wake3 = np.interp(2.02, x_wake, u_wake)

print("\nControllo velocità al centro:")
print(f"x = 1.06: profile = {u_prof1:.5f}, wake = {u_wake1:.5f}")
print(f"x = 1.54: profile = {u_prof2:.5f}, wake = {u_wake2:.5f}")
print(f"x = 2.02: profile = {u_prof3:.5f}, wake = {u_wake3:.5f}")

#================SIMMETRIA================

# Stazione 1
y1 = prof1["y"].to_numpy()
u1 = prof1["u_mean"].to_numpy()
v1 = prof1["v_mean"].to_numpy()

err_u1 = np.abs(u1 - np.interp(-y1, y1, u1)).max()
err_v1 = np.abs(v1 + np.interp(-y1, y1, v1)).max()

# Stazione 2
y2 = prof2["y"].to_numpy()
u2 = prof2["u_mean"].to_numpy()
v2 = prof2["v_mean"].to_numpy()

err_u2 = np.abs(u2 - np.interp(-y2, y2, u2)).max()
err_v2 = np.abs(v2 + np.interp(-y2, y2, v2)).max()

# Stazione 3
y3 = prof3["y"].to_numpy()
u3 = prof3["u_mean"].to_numpy()
v3 = prof3["v_mean"].to_numpy()

err_u3 = np.abs(u3 - np.interp(-y3, y3, u3)).max()
err_v3 = np.abs(v3 + np.interp(-y3, y3, v3)).max()

print("\nControllo simmetria:")
print(f"x = 1.06: errore u = {err_u1:.3e}, errore v = {err_v1:.3e}")
print(f"x = 1.54: errore u = {err_u2:.3e}, errore v = {err_v2:.3e}")
print(f"x = 2.02: errore u = {err_u3:.3e}, errore v = {err_v3:.3e}")


#================PLOT U================

plt.figure(figsize=(7, 6))

plt.plot(u1, y1, label="x/D = 1.06")
plt.plot(u2, y2, label="x/D = 1.54")
plt.plot(u3, y3, label="x/D = 2.02")

plt.axvline(0, color="black", linewidth=0.8)

plt.xlabel("u/U")
plt.ylabel("y/D")
plt.title("Mean streamwise velocity profiles")

plt.grid(True)
plt.legend()
plt.tight_layout()


#================PLOT V================

plt.figure(figsize=(7, 6))

plt.plot(v1, y1, label="x/D = 1.06")
plt.plot(v2, y2, label="x/D = 1.54")
plt.plot(v3, y3, label="x/D = 2.02")

plt.axvline(0, color="black", linewidth=0.8)

plt.xlabel("v/U")
plt.ylabel("y/D")
plt.title("Mean transverse velocity profiles")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()
