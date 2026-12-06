import pandas as pd
import numpy as np
import glob
import os
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# %% Impostazioni
# percorso della cartella dei CSV, prefisso dei file, dt
monitors=r"C:\Users\nizar\Desktop\Cylinder CFD\Re0100_2D\M2_dt0p020\monitors"
prefisso="Re0100_M2_dt0p020_"
mappa = {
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
t_stat=150
n_inner=10
tol=1e-5
t_fit = (12, 40)
D=1
U=1
# %% Lettura di tutti i CSV
# glob -> lista dei file -> ciclo -> dizionario {nome breve: DataFrame}
files=sorted(glob.glob(os.path.join(monitors, "*.csv")))

dati={}

for f in files:
    nome_breve=os.path.basename(f).replace(prefisso , "").replace(".csv", "")
    dati[nome_breve]=pd.read_csv(f)

  


# %% Rinomina delle colonne
# intestazioni di STAR -> nomi brevi
ind=[]
mon=[]
for nome , df in dati.items():
    df.columns=df.columns.str.split(" (", regex=False).str[0].str.replace(" Monitor", "")
    dati[nome]=df.rename(columns=mappa)

for nome, df in dati.items():
    if "t" in df.columns:
        ind=np.rint(df["t"]/0.02).astype(int)
        mon.append(df.set_index(ind).drop(columns="t"))
mon=pd.concat(mon, axis=1)
mon["t"]=mon.index*0.02
print(mon)

# %% verifica del run

reg = mon.loc[mon["t"] >= t_stat].copy()

#test cd fx  cd=2fx
diff=((mon["cd"]/(2*mon["fx"]))-1).abs().max()
max_mass_imbalance=mon["mass_imbalance"].abs().max()
max_reg_mass_imbalance=reg["mass_imbalance"].abs().max()
p_inf=reg["p_inlet"].mean()
print(f"maximum relative difference cd & fx: {diff : .4e}")
print(f"maximum mass imbalance (full run): {max_mass_imbalance: .3e}")
print(f"maximum mass imbalance (periodic regime): {max_reg_mass_imbalance: .3e}")
print(f"inlet pressure: {p_inf: .4f}")

# Convergenza interna (cl_iter)
cl_iter = dati["cl_iter"]["cl_iter"].to_numpy().reshape(-1, n_inner)  # righe = passi, colonne = iterazioni
regime = mon["t"].to_numpy() >= t_stat                                 # True per i passi a regime

# controllo di allineamento: l'ultima iterazione di ogni passo deve coincidere con cl di fine passo
print(f"allineamento cl_iter / cl: {np.abs(cl_iter[:, -1] - mon['cl'].to_numpy()).max():.1e}")

d_iter = np.diff(cl_iter, axis=1)                  # variazioni tra iterazioni successive (con segno)
n_iter = (np.abs(d_iter) > tol).sum(axis=1) + 1    # iterazioni necessarie per scendere sotto tol

print(f"passo 10 001, variazioni tra iterazioni: {d_iter[10000]}")
print(f"iterazioni necessarie a regime: mediana {np.median(n_iter[regime]):.0f}, max {n_iter[regime].max()}")
print(f"|Cl10 - Cl9| massimo a regime: {np.abs(d_iter[regime, -1]).max():.2e}")


###analisi segnale

after_start = mon["t"] > 0.5            # maschera: escludo i picchi enormi dell'avvio
t = mon.loc[after_start, "t"].to_numpy()
cl = mon.loc[after_start, "cl"].to_numpy()
i_max, _ = find_peaks(cl, prominence=1e-3)    #peak index --- position
t_max = t[i_max]
cl_max = cl[i_max]
print("==========")
print(len(t_max))
print(t_max[:5])
print(cl_max[:5])
print(t_max[-3:])
print(cl_max[-3:])

i_min, _ = find_peaks(-cl, prominence=1e-3)
t_min = t[i_min]
cl_min = cl[i_min]
print("==========")
print(len(t_max))
print(t_min[:5])
print(cl_min[:5])
print(t_min[-3:])
print(cl_min[-3:])

A = (cl_max - cl_min) / 2           # semi-ampiezza picco-picco: toglie l'effetto della media
t_A = (t_max + t_min) / 2           # istante a cui assegno l'ampiezza: a metà tra i due picchi

plt.semilogy(t_A, A, "o-")
plt.xlabel("t"); plt.ylabel("A")
plt.grid(True, which="both")
plt.show()

fit = (t_A > t_fit[0]) & (t_A < t_fit[1])        # maschera: solo il tratto rettilineo
sigma, lnA0 = np.polyfit(t_A[fit], np.log(A[fit]), 1)

t_raddoppio=np.log(2) / sigma
print("===========")
print(fit.sum())
print(sigma)
print(t_raddoppio)

A_fin = A[-10:].mean()    #ampiezza finale = media ultimi 10 
k_sat = np.argmax(A >= 0.99 * A_fin)
t_sat = t_A[k_sat]
print("============")
print(t_sat)

cd = mon.loc[after_start, "cd"].to_numpy()        # stessa maschera di t e cl: stesse posizioni
cd_ciclo = [cd[i_max[k]:i_max[k+1]].mean() for k in range(len(i_max) - 1)]  
print(cd_ciclo)

T_k = np.diff(t_max)                     # 53 periodi
St_k = D / (U * T_k)                     # con D = U = 1 è semplicemente 1/T_k
t_k = (t_max[:-1] + t_max[1:]) / 2       # istante di ogni ciclo (a metà)
print("============")
print(St_k[:3])
print(St_k[-3:])


#statistiche a regime  t>t_sta
k_reg = np.where(t_max >= t_stat)[0]     # posizioni dei massimi a regime
k0, k1 = k_reg[0], k_reg[-1]             # primo e ultimo
N = k1 - k0                              #numero di periodi tra primo picco e ultimo picco


T = (t_max[k1] - t_max[k0]) / N
St = D / (U * T)

print("===========")
print(N)
print(T)
print(St)

# Statistiche a regime (29 periodi interi)
w = slice(i_max[k0], i_max[k1])


cd_mean = cd[w].mean()
cd_amp  = (cd[w].max() - cd[w].min()) / 2
cl_amp  = (cl[w].max() - cl[w].min()) / 2
cl_rms  = np.sqrt(np.mean(cl[w]**2))
cl_mean = cl[w].mean()
print(f"finestra: {N} periodi, t = {t_max[k0]:.2f} - {t_max[k1]:.2f}")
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