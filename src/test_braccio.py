import cv2
import numpy as np
import pandas as pd
import pyvista as pv
import math
import sys

# =====================================================================
# --- PARAMETRI DI CONFIGURAZIONE E SETUP ---
# =====================================================================
VIDEO_PATH = 'scansione_eco.avi'
CSV_PATH = 'dati_allineati_finali.csv'

# Parametri Geometrici della Scansione (da misurare sul paziente)
LUNGHEZZA_BRACCIO_MM = 150.0  # Lunghezza totale della "strisciata" in millimetri

# Ottimizzazione e Pulizia Immagine
SOGLIA_PIXEL = 0.08     # Filtro per rimuovere lo sfondo nero (valori da 0 a 1)
SCALA_IMMAGINE = 0.3    # Ridimensionamento frame (30%) per non saturare la RAM

# =====================================================================
# --- INIZIALIZZAZIONE ---
# =====================================================================
print("1. Inizializzazione dati e caricamento file...")
try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    print(f"Errore: Il file {CSV_PATH} non è stato trovato.")
    sys.exit()

cap = cv2.VideoCapture(VIDEO_PATH)

# Variabili di accumulo per il render finale
nube_punti_totale = []
colori_totali = []

frame_corrente = 0
totale_frame_csv = len(df)

# Calcolo del "passo" costante basato sulla lunghezza totale
passo_frame = LUNGHEZZA_BRACCIO_MM / totale_frame_csv

# Variabili ODOMETRIA: Tracciamento globale della posizione della sonda nello spazio 3D
posizione_x_attuale = 0.0
posizione_y_attuale = 0.0
posizione_z_attuale = 0.0

print(f"2. Elaborazione Odometria 3D avviata (Passo stimato: {passo_frame:.2f} mm/frame)...")

# =====================================================================
# --- CICLO DI ELABORAZIONE DEI FRAME ---
# =====================================================================
while True:
    ret, frame = cap.read()
    
    # Interrompiamo se il video finisce o se non ci sono più righe nel CSV
    if not ret or frame_corrente >= totale_frame_csv:
        break

    # 1. Lettura Angoli dal CSV
    riga_dati = df.iloc[frame_corrente]
    pitch = riga_dati['Pitch_deg']
    roll = riga_dati['Roll_deg']
    yaw = riga_dati['Yaw_deg']

    # 2. Elaborazione Immagine (Estrazione Tessuti)
    frame_ridotto = cv2.resize(frame, (0, 0), fx=SCALA_IMMAGINE, fy=SCALA_IMMAGINE)
    gray_frame = cv2.cvtColor(frame_ridotto, cv2.COLOR_BGR2GRAY)
    altezza, larghezza = gray_frame.shape

    # 3. Creazione Griglia di Punti Locali (Il fotogramma piatto)
    pivot_x = larghezza / 2.0  # Centriamo l'immagine sull'asse X
    X, Y = np.meshgrid(np.arange(larghezza), np.arange(altezza))
    X = X.flatten()
    Y = Y.flatten()
    
    # Impostiamo le coordinate locali del frame 2D
    X_3D_local = X - pivot_x
    Y_3D_local = Y            # L'asse Y dell'immagine è la profondità dell'ecografia
    Z_3D_local = np.zeros_like(X)

    # 4. Filtraggio dei pixel neri (Rumore)
    intensita = gray_frame.flatten() / 255.0
    mask = intensita > SOGLIA_PIXEL
    X_3D_local = X_3D_local[mask]
    Y_3D_local = Y_3D_local[mask]
    Z_3D_local = Z_3D_local[mask]
    colori = intensita[mask]

    punti_locali = np.vstack((X_3D_local, Y_3D_local, Z_3D_local)).T

    if len(punti_locali) == 0:
        frame_corrente += 1
        continue

    # 5. MATRICE DI ROTAZIONE ESP32
    p = math.radians(pitch)
    r = math.radians(roll)
    y_rad = math.radians(yaw)

    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    Rz = np.array([[math.cos(y_rad), -math.sin(y_rad), 0], [math.sin(y_rad), math.cos(y_rad), 0], [0, 0, 1]])

    Matrice_Rotazione = Rz @ Ry @ Rx
    
    # Ruotiamo l'orientamento del fotogramma
    punti_ruotati = np.dot(punti_locali, Matrice_Rotazione.T)

    # =================================================================
    # 6. MOTORE DI ODOMETRIA 3D (Calcolo Traiettoria)
    # =================================================================
    # Scomponiamo il vettore del passo sui 3 assi usando Pitch e Yaw
    delta_z = passo_frame * math.cos(p) * math.cos(y_rad)  # Avanzamento
    delta_x = passo_frame * math.cos(p) * math.sin(y_rad)  # Sterzata laterale
    delta_y = passo_frame * math.sin(p)                    # Pendenza del muscolo

    # Aggiorniamo la posizione globale della testina della sonda
    posizione_z_attuale += delta_z
    posizione_x_attuale += delta_x
    posizione_y_attuale += delta_y 

    # Trasliamo fisicamente tutti i pixel del frame nella nuova posizione nello spazio
    punti_ruotati[:, 2] += posizione_z_attuale
    punti_ruotati[:, 0] += posizione_x_attuale
    punti_ruotati[:, 1] += posizione_y_attuale
    # =================================================================

    # Salviamo i punti per il render
    nube_punti_totale.append(punti_ruotati)
    colori_totali.append(colori)

    if frame_corrente % 25 == 0:
        print(f"   > Frame {frame_corrente}/{totale_frame_csv} posizionato a Z:{posizione_z_attuale:.1f} X:{posizione_x_attuale:.1f} Y:{posizione_y_attuale:.1f}")

    frame_corrente += 1

cap.release()

# =====================================================================
# --- RENDER GRAFICO CON PYVISTA ---
# =====================================================================
print("3. Compilazione Nuvola di Punti e Avvio Render...")
punti_finali = np.vstack(nube_punti_totale)
colori_finali = np.concatenate(colori_totali)

cloud = pv.PolyData(punti_finali)

# Mappatura in scala di grigi per simulare l'ecografia reale
colori_rgb = np.stack((colori_finali * 255, colori_finali * 255, colori_finali * 255), axis=-1).astype(np.uint8)
cloud['RGB'] = colori_rgb

# Creazione della Finestra 3D
plotter = pv.Plotter(title="Ricostruzione Volumetrica - Odometria 3D")
plotter.add_points(cloud, scalars='RGB', rgb=True, point_size=1.5, opacity=0.8) 

#plotter.add_axes()
#plotter.show_bounds(grid='front', location='outer')
plotter.show()
