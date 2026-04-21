import math
import logging
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------
# FUNZIONI DI UTILITA' INTERNE
# ---------------------------------------------------------
def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str:
    """Cerca la colonna corretta tra i possibili nomi nel CSV."""
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"Colonna non trovata. Attese una tra: {candidates}")

def _wrap_deg(angle: float) -> float:
    """Mantiene gli angoli nel range [-180, +180]."""
    return ((angle + 180.0) % 360.0) - 180.0

# ---------------------------------------------------------
# FUNZIONE PRINCIPALE DELLA PIPELINE
# ---------------------------------------------------------
def calculate_position(imu_file: Path, output_file: Path, config: dict) -> Path:
    """
    Calcola l'odometria basata sulla lunghezza dell'arco della curva
    e salva la traiettoria spaziale 3D.
    """
    logging.info(f"Avvio calcolo odometria (metodo arco-curva) dal file: {imu_file.name}")
    
    # 1. LETTURA CONFIGURAZIONI
    odom_cfg = config.get("odometry", {})
    distanza_totale_mm = odom_cfg.get("distanza_totale_mm", 240.0)
    usa_offset = odom_cfg.get("usa_offset_iniziale", True)
    rimuovi_bias_pitch = odom_cfg.get("rimuovi_bias_medio_pitch", False)
    compensa_deriva_yaw = odom_cfg.get("compensa_deriva_yaw", True)

    # 2. LETTURA DATI
    df = pd.read_csv(imu_file)
    if len(df) < 2:
        raise ValueError("Servono almeno 2 righe per stimare una traiettoria.")

    pitch_col = _pick_column(df, ["Pitch", "Pitch_deg"])
    yaw_col = _pick_column(df, ["Yaw", "Yaw_deg"])
    
    roll_col = None
    for candidate in ["Roll", "Roll_deg"]:
        if candidate in df.columns:
            roll_col = candidate
            break

    pitch_values = df[pitch_col].astype(float).tolist()
    yaw_values = df[yaw_col].astype(float).tolist()
    roll_values = df[roll_col].astype(float).tolist() if roll_col else [0.0] * len(df)

    # 3. CORREZIONI ANGOLARI
    pitch_ref = pitch_values[0] if usa_offset else 0.0
    yaw_ref = yaw_values[0] if usa_offset else 0.0

    pitch_rel = [_wrap_deg(v - pitch_ref) for v in pitch_values]
    yaw_rel = [_wrap_deg(v - yaw_ref) for v in yaw_values]

    if rimuovi_bias_pitch:
        mean_pitch = sum(pitch_rel) / len(pitch_rel)
        pitch_rel = [_wrap_deg(v - mean_pitch) for v in pitch_rel]

    if compensa_deriva_yaw:
        errore_totale_yaw = yaw_rel[-1] - yaw_rel[0]
        N = len(yaw_rel)
        yaw_rel_corretto = []
        for i, y in enumerate(yaw_rel):
            tasso_di_deriva = (errore_totale_yaw / (N - 1)) * i
            yaw_rel_corretto.append(_wrap_deg(y - tasso_di_deriva))
        yaw_rel = yaw_rel_corretto

    roll_ref = roll_values[0] if usa_offset else 0.0
    roll_rel = [_wrap_deg(v - roll_ref) for v in roll_values]

    # 4. CALCOLO BACKGROUND DELLA TRAIETTORIA (Forma)
    raw_x, raw_y, raw_z = [0.0], [0.0], [0.0]

    for i in range(1, len(df)):
        p = math.radians(pitch_rel[i])
        y = math.radians(yaw_rel[i])

        # Assegnazione assi
        dir_x = math.sin(p)
        dir_y = math.cos(p) * math.sin(y)
        dir_z = math.cos(p) * math.cos(y)

        raw_x.append(raw_x[-1] + dir_x)
        raw_y.append(raw_y[-1] + dir_y)
        raw_z.append(raw_z[-1] + dir_z)

    # 5. SCALATURA SULL'ARCO DELLA CURVA
    virtual_arc_length = len(df) - 1 

    if virtual_arc_length <= 0:
        raise ValueError("Nessun dato utile per calcolare la traiettoria.")

    scale = distanza_totale_mm / virtual_arc_length

    percorso_x = [v * scale for v in raw_x]
    percorso_y = [v * scale for v in raw_y]
    percorso_z = [v * scale for v in raw_z]

    # 6. SALVATAGGIO NEL CSV
    df["Pitch_raw_deg"] = pitch_values
    df["Yaw_raw_deg"] = yaw_values
    df["Roll_raw_deg"] = roll_values
    df["Pitch_corr_deg"] = pitch_rel
    df["Yaw_corr_deg"] = yaw_rel
    df["Roll_corr_deg"] = roll_rel
    df["Pos_X_mm"] = percorso_x
    df["Pos_Y_mm"] = percorso_y
    df["Pos_Z_mm"] = percorso_z
    
    # Creazione cartella se non esiste e salvataggio
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    # Diagnostica Finale
    distanza_aria = math.sqrt(percorso_x[-1]**2 + percorso_y[-1]**2 + percorso_z[-1]**2)
    logging.info(f"Odometria curva completata. Cavo inserito: {distanza_totale_mm} mm")
    logging.info(f"Distanza finale in linea d'aria (Corda): {distanza_aria:.2f} mm")
    logging.info(f"Coordinate punta finale: X={percorso_x[-1]:.2f} Y={percorso_y[-1]:.2f} Z={percorso_z[-1]:.2f}")
    
    return output_file