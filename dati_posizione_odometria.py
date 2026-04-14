import math
import pandas as pd

# Input/Output
FILE_INPUT = "scansioni_prova/dati_sonda_01.csv"
FILE_OUTPUT = "scansioni_prova/posizione_vincolata_01.csv"

# Vincolo noto: lunghezza fisica totale della sonda inserita.
DISTANZA_TOTALE_MM = 180.0

# Correzioni geometriche
USA_OFFSET_INIZIALE = True
CENTRA_BIAS_ANGOLI = True


def pick_column(df, candidates):
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"Colonna non trovata. Attese una tra: {candidates}")


def wrap_deg(angle):
    return ((angle + 180.0) % 360.0) - 180.0


# 1. Lettura Dati e Preparazione
df = pd.read_csv(FILE_INPUT)
if len(df) < 2:
    raise ValueError("Servono almeno 2 righe per stimare una traiettoria.")

pitch_col = pick_column(df, ["Pitch", "Pitch_deg"])
yaw_col = pick_column(df, ["Yaw", "Yaw_deg"])

pitch_values = df[pitch_col].astype(float).tolist()
yaw_values = df[yaw_col].astype(float).tolist()

pitch_ref = pitch_values[0] if USA_OFFSET_INIZIALE else 0.0
yaw_ref = yaw_values[0] if USA_OFFSET_INIZIALE else 0.0

pitch_rel = [wrap_deg(v - pitch_ref) for v in pitch_values]
yaw_rel = [wrap_deg(v - yaw_ref) for v in yaw_values]

if CENTRA_BIAS_ANGOLI:
    mean_pitch = sum(pitch_rel) / len(pitch_rel)
    mean_yaw = sum(yaw_rel) / len(yaw_rel)
    pitch_rel = [v - mean_pitch for v in pitch_rel]
    yaw_rel = [v - mean_yaw for v in yaw_rel]

# ---------------------------------------------------------
# FASE 1: Calcolo background della traiettoria (Forma)
# ---------------------------------------------------------
raw_x = [0.0]
raw_y = [0.0]
raw_z = [0.0]

for i in range(1, len(df)):
    p = math.radians(pitch_rel[i])
    y = math.radians(yaw_rel[i])

    dir_x = math.cos(p) * math.sin(y)
    dir_y = math.sin(p)
    dir_z = math.cos(p) * math.cos(y)

    # Accumulo vettori unitari
    raw_x.append(raw_x[-1] + dir_x)
    raw_y.append(raw_y[-1] + dir_y)
    raw_z.append(raw_z[-1] + dir_z)

# Calcolo della lunghezza totale virtuale
final_norm = math.sqrt(raw_x[-1]**2 + raw_y[-1]**2 + raw_z[-1]**2)
if final_norm == 0:
    raise ValueError("Direzione finale nulla: impossibile normalizzare la traiettoria.")

# ---------------------------------------------------------
# FASE 2: Scalatura e Stampa a schermo
# ---------------------------------------------------------
scale = DISTANZA_TOTALE_MM / final_norm

percorso_x = [v * scale for v in raw_x]
percorso_y = [v * scale for v in raw_y]
percorso_z = [v * scale for v in raw_z]

print(f"Traiettoria vincolata a {DISTANZA_TOTALE_MM} mm:\n")
print(f"{'Riga':<5} | {'Pitch_rel':<10} | {'Yaw_rel':<10} | {'X (mm)':<10} | {'Y (mm)':<10} | {'Z (mm)':<10}")
print("-" * 72)

for i in range(1, len(df)):
    # Stampa direttamente i valori in millimetri reali
    print(f"{i:<5} | {pitch_rel[i]:<10.2f} | {yaw_rel[i]:<10.2f} | {percorso_x[i]:<10.3f} | {percorso_y[i]:<10.3f} | {percorso_z[i]:<10.3f}")

# Salvataggio nel file CSV
df["Pos_X_mm"] = percorso_x
df["Pos_Y_mm"] = percorso_y
df["Pos_Z_mm"] = percorso_z
df.to_csv(FILE_OUTPUT, index=False)

print("-" * 72)
print(f"Calcolo terminato. File salvato in: {FILE_OUTPUT}")
print(f"Distanza radiale finale esatta: {math.sqrt(percorso_x[-1]**2 + percorso_y[-1]**2 + percorso_z[-1]**2):.2f} mm")
print(
    "Coordinate finali: "
    f"X={percorso_x[-1]:.2f} mm | Y={percorso_y[-1]:.2f} mm | Z={percorso_z[-1]:.2f} mm"
)