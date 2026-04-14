import math
import pandas as pd

# ---------------------------------------------------------
# CONFIGURAZIONE
# ---------------------------------------------------------
FILE_INPUT = "scansioni_prova/dati_sonda_01.csv"
FILE_OUTPUT = "scansioni_prova/posizione_vincolata_curve_01.csv"

# Vincolo noto: lunghezza fisica totale del cavo inserito.
DISTANZA_TOTALE_MM = 140.0

# Flag di correzione dati
USA_OFFSET_INIZIALE = True         # Fa partire la traiettoria da 0,0 angolare
RIMUOVI_BIAS_MEDIO_PITCH = True    # Sottrae la media al Pitch
COMPENSA_DERIVA_YAW = True         # Applica il De-trending lineare allo Yaw 

# ---------------------------------------------------------
# FUNZIONI DI UTILITA'
# ---------------------------------------------------------
def pick_column(df, candidates):
    """Cerca la colonna corretta tra i possibili nomi nel CSV."""
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"Colonna non trovata. Attese una tra: {candidates}")

def wrap_deg(angle):
    """Mantiene gli angoli nel range [-180, +180]."""
    return ((angle + 180.0) % 360.0) - 180.0

# ---------------------------------------------------------
# 1. LETTURA DATI E PREPARAZIONE
# ---------------------------------------------------------
df = pd.read_csv(FILE_INPUT)
if len(df) < 2:
    raise ValueError("Servono almeno 2 righe per stimare una traiettoria.")

# Estraiamo solo Pitch e Yaw (il Roll non influisce sulla direzione spaziale)
pitch_col = pick_column(df, ["Pitch", "Pitch_deg"])
yaw_col = pick_column(df, ["Yaw", "Yaw_deg"])

pitch_values = df[pitch_col].astype(float).tolist()
yaw_values = df[yaw_col].astype(float).tolist()

# Rimozione offset iniziale (zero al primo campione)
pitch_ref = pitch_values[0] if USA_OFFSET_INIZIALE else 0.0
yaw_ref = yaw_values[0] if USA_OFFSET_INIZIALE else 0.0

pitch_rel = [wrap_deg(v - pitch_ref) for v in pitch_values]
yaw_rel = [wrap_deg(v - yaw_ref) for v in yaw_values]

# Correzione Pitch: Rimozione del bias statico medio
if RIMUOVI_BIAS_MEDIO_PITCH:
    mean_pitch = sum(pitch_rel) / len(pitch_rel)
    pitch_rel = [v - mean_pitch for v in pitch_rel]

# Correzione Yaw: De-trending lineare per compensare la deriva del giroscopio
if COMPENSA_DERIVA_YAW:
    errore_totale_yaw = yaw_rel[-1] - yaw_rel[0]
    N = len(yaw_rel)
    yaw_rel_corretto = []
    
    for i, y in enumerate(yaw_rel):
        tasso_di_deriva = (errore_totale_yaw / (N - 1)) * i
        yaw_rel_corretto.append(wrap_deg(y - tasso_di_deriva))
        
    yaw_rel = yaw_rel_corretto

# ---------------------------------------------------------
# 2. FASE 1: CALCOLO BACKGROUND DELLA TRAIETTORIA (Forma)
# ---------------------------------------------------------
raw_x = [0.0]
raw_y = [0.0]
raw_z = [0.0]

for i in range(1, len(df)):
    p = math.radians(pitch_rel[i])
    y = math.radians(yaw_rel[i])

    # X è l'asse verticale (parallelo alla gravità)
    # Y e Z formano il piano orizzontale di avanzamento
    dir_x = math.sin(p)
    dir_y = math.cos(p) * math.sin(y)
    dir_z = math.cos(p) * math.cos(y)

    # Accumulo vettori unitari
    raw_x.append(raw_x[-1] + dir_x)
    raw_y.append(raw_y[-1] + dir_y)
    raw_z.append(raw_z[-1] + dir_z)

# Calcoliamo la lunghezza dell'arco virtuale (numero di campioni = passi)
# Questo permette di scalare correttamente anche i tubi curvi.
virtual_arc_length = len(df) - 1 

if virtual_arc_length <= 0:
    raise ValueError("Nessun dato utile per calcolare la traiettoria.")

# ---------------------------------------------------------
# 3. FASE 2: SCALATURA E SALVATAGGIO
# ---------------------------------------------------------
# Scaliamo distribuendo i 180.0 mm reali su tutta la curva percorsa
scale = DISTANZA_TOTALE_MM / virtual_arc_length

percorso_x = [v * scale for v in raw_x]
percorso_y = [v * scale for v in raw_y]
percorso_z = [v * scale for v in raw_z]

# Stampa a schermo dei risultati
print(f"Traiettoria (Curva) vincolata a {DISTANZA_TOTALE_MM} mm di cavo inserito:\n")
print(f"{'Riga':<5} | {'Pitch_rel':<10} | {'Yaw_rel':<10} | {'X (vert)':<10} | {'Y (oriz)':<10} | {'Z (prof)':<10}")
print("-" * 75)

step_stampa = max(1, len(df) // 20) 

for i in range(1, len(df), step_stampa):
    print(f"{i:<5} | {pitch_rel[i]:<10.2f} | {yaw_rel[i]:<10.2f} | {percorso_x[i]:<10.3f} | {percorso_y[i]:<10.3f} | {percorso_z[i]:<10.3f}")
if (len(df) - 1) % step_stampa != 0: 
    i = len(df) - 1
    print(f"{i:<5} | {pitch_rel[i]:<10.2f} | {yaw_rel[i]:<10.2f} | {percorso_x[i]:<10.3f} | {percorso_y[i]:<10.3f} | {percorso_z[i]:<10.3f}")

# Salvataggio nel file CSV originale
df["Pos_X_mm"] = percorso_x
df["Pos_Y_mm"] = percorso_y
df["Pos_Z_mm"] = percorso_z
df.to_csv(FILE_OUTPUT, index=False)

print("-" * 75)
print(f"Calcolo terminato. File salvato in: {FILE_OUTPUT}")

# Distanza in linea d'aria (Corda) per verifica
distanza_aria = math.sqrt(percorso_x[-1]**2 + percorso_y[-1]**2 + percorso_z[-1]**2)
print(f"Distanza finale in linea d'aria (Corda): {distanza_aria:.2f} mm")
print(
    "Coordinate punta finale: "
    f"X={percorso_x[-1]:.2f} mm | Y={percorso_y[-1]:.2f} mm | Z={percorso_z[-1]:.2f} mm"
)