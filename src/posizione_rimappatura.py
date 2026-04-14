import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation as R

# ---------------------------------------------------------
# 1. Configurazione Iniziale
# ---------------------------------------------------------
FILE_INPUT = "scansioni_prova/dati_sonda_01.csv"
FILE_OUTPUT = "scansioni_prova/posizione_imu_01.csv"
GRAVITA_MS2 = 9.81

# Lettura dei dati
df = pd.read_csv(FILE_INPUT)

# Calcolo del tempo trascorso tra ogni lettura (delta_t) in secondi
df['dt_sec'] = df['Tempo_ms'].diff().fillna(0) / 1000.0

# ---------------------------------------------------------
# 2. Preparazione dei Vettori (Fisica e Geometria)
# ---------------------------------------------------------

# --- MODIFICA CHIAVE: RIMAPPATURA ASSI IN PYTHON ---
# Dobbiamo ricreare lo stesso sistema di riferimento usato per calcolare gli angoli
virt_ax = df['Az_g']  # L'asse "X" virtuale è l'asse "Z" reale
virt_ay = df['Ay_g']
virt_az = -df['Ax_g']

# Estraiamo le accelerazioni usando gli assi VIRTUALI e convertendole in m/s^2
a_body = np.vstack((virt_ax, virt_ay, virt_az)).T * GRAVITA_MS2

# Estraiamo gli angoli di Eulero (Attenzione ai nomi esatti delle colonne del CSV)
angoli = np.vstack((df['Yaw_deg'], df['Pitch_deg'], df['Roll_deg'])).T

# Creiamo le matrici di rotazione per tutti i campioni in un colpo solo (Yaw, Pitch, Roll)
rotazioni = R.from_euler('zyx', angoli, degrees=True)

# Ruotiamo tutte le accelerazioni dal sistema della sonda al sistema globale (Terra)
a_earth = rotazioni.apply(a_body)

# CALIBRAZIONE: Calcoliamo la media dell'accelerazione sui primi 5 campioni.
# Questo vettore sottrarrà la gravità e i piccoli offset.
bias_statico = np.mean(a_earth[:5], axis=0)

# Sottraiamo il bias per ottenere l'accelerazione netta (dinamica)
a_lineare = a_earth - bias_statico

# ---------------------------------------------------------
# 3. Doppia Integrazione (Calcolo step-by-step)
# ---------------------------------------------------------
# Liste per salvare i risultati passo dopo passo
pos_x, pos_y, pos_z = [0.0], [0.0], [0.0]

# Variabili di stato correnti (iniziamo fermi a velocità zero)
vel_x, vel_y, vel_z = 0.0, 0.0, 0.0

dt_array = df['dt_sec'].values

print("Calcolo cinematica pura in corso...")
for i in range(1, len(df)):
    delta_t = dt_array[i]
    
    # Preleviamo l'accelerazione netta per questo specifico step
    ax = a_lineare[i, 0]
    ay = a_lineare[i, 1]
    az = a_lineare[i, 2]
    
    # STEP 1: Aggiorniamo la velocità (v = v0 + a*t)
    vel_x += ax * delta_t
    vel_y += ay * delta_t
    vel_z += az * delta_t
    
    # STEP 2: Aggiorniamo la posizione (p = p0 + v*t)
    px = pos_x[-1] + (vel_x * delta_t)
    py = pos_y[-1] + (vel_y * delta_t)
    pz = pos_z[-1] + (vel_z * delta_t)
    
    # Salviamo i nuovi dati
    pos_x.append(px)
    pos_y.append(py)
    pos_z.append(pz)

# ---------------------------------------------------------
# 4. Salvataggio Risultati
# ---------------------------------------------------------
# Salviamo anche la velocità per diagnostica
df['Vel_X_ms'] = [0.0] + [ (pos_x[i] - pos_x[i-1])/dt_array[i] for i in range(1, len(pos_x)) ] 
df['Pos_X_m'] = pos_x
df['Pos_Y_m'] = pos_y
df['Pos_Z_m'] = pos_z

df.to_csv(FILE_OUTPUT, index=False)

print("-" * 60)
print(f"File salvato: {FILE_OUTPUT}")
print(f"Posizione Finale stimata dall'IMU:")
print(f"X: {pos_x[-1]:.4f} m | Y: {pos_y[-1]:.4f} m | Z: {pos_z[-1]:.4f} m")