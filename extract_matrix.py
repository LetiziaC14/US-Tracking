import h5py
import numpy as np
from scipy.spatial.transform import Rotation

# 1. Caricamento del file (sostituisci con il tuo percorso)
file_path = "C:\\Users\\letiz\\Documents\\Huvant\\US-Tracking\\train_data\\000\\LH_Par_C_DtP.h5"

with h5py.File(file_path, 'r') as f:
    tforms = f['tforms'][:]  # Shape attesa: [N, 4, 4]

# ==========================================
# CASO A: Scomposizione di un SINGOLO frame (es. Frame 0)
# ==========================================
print("--- SCOMPOSIZIONE FRAME 0 ---")
matrice_singola = tforms[0]

# Estrai la Traslazione (X, Y, Z) - Prime 3 righe, 4a colonna (indice 3)
traslazione_singola = matrice_singola[0:3, 3]
x, y, z = traslazione_singola
print(f"Posizione (X, Y, Z): {x:.2f}, {y:.2f}, {z:.2f} mm")

# Estrai la Matrice di Rotazione 3x3 - Prime 3 righe, prime 3 colonne
rotazione_3x3_singola = matrice_singola[0:3, 0:3]

# Converti la matrice 3x3 in Angoli di Eulero (Gradi)
rot = Rotation.from_matrix(rotazione_3x3_singola)
angoli_gradi = rot.as_euler('xyz', degrees=True)
print(f"Inclinazione (Roll, Pitch, Yaw): {angoli_gradi[0]:.2f}°, {angoli_gradi[1]:.2f}°, {angoli_gradi[2]:.2f}°\n")


# ==========================================
# CASO B: Scomposizione massiva (TUTTI i frame)
# ==========================================
print("--- ESTRAZIONE MASSIVA (TUTTO LO SCAN) ---")

# Estrai tutte le traslazioni in un colpo solo.
# Sintassi: [tutti i frame, righe da 0 a 2, colonna 3]
tutte_le_traslazioni = tforms[:, 0:3, 3]  
# Shape risultante: [N, 3] -> (N frame, 3 coordinate)

# Estrai tutte le matrici di rotazione 3x3
tutte_le_rotazioni_3x3 = tforms[:, 0:3, 0:3] 
# Shape risultante: [N, 3, 3]

# Converti tutte le matrici 3x3 in angoli di Eulero in un solo passaggio
rot_massiva = Rotation.from_matrix(tutte_le_rotazioni_3x3)
tutti_gli_angoli = rot_massiva.as_euler('xyz', degrees=True)
# Shape risultante: [N, 3] -> (N frame, 3 angoli)

print(f"Shape array Traslazioni: {tutte_le_traslazioni.shape}")
print(f"Shape array Angoli: {tutti_gli_angoli.shape}")

# Esempio di utilizzo dei dati massivi (es. Frame 50)
idx = 50
print(f"\nVerifica Frame {idx}:")
print(f"Posizione Z: {tutte_le_traslazioni[idx, 2]:.2f} mm")
print(f"Rotazione attorno all'asse X (Roll): {tutti_gli_angoli[idx, 0]:.2f}°")