import cv2
import numpy as np
import pandas as pd
import pyvista as pv
import math
import sys

# --- PARAMETRI DI CONFIGURAZIONE ---
VIDEO_PATH = 'C:\\Users\\letiz\\Documents\\Huvant\\US-Tracking\\scansione_eco.avi'
CSV_PATH = 'C:\\Users\\letiz\\Documents\\Huvant\\US-Tracking\\dati_allineati_finali.csv'

# Ottimizzazione
SOGLIA_PIXEL = 0.08     # Filtro rumore nero (0-1)
SCALA_IMMAGINE = 0.3    # Riduzione risoluzione per salvaguardare la RAM

print("1. Inizializzazione Lettura Dati per Fanning...")
try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    print(f"Errore: File {CSV_PATH} non trovato.")
    sys.exit()

cap = cv2.VideoCapture(VIDEO_PATH)

nube_punti_totale = []
colori_totali = []

frame_corrente = 0
totale_frame_csv = len(df)

print("2. Elaborazione Volumetrica Radiale in corso...")

while True:
    ret, frame = cap.read()
    
    if not ret or frame_corrente >= totale_frame_csv:
        break

    # Estrazione degli angoli per questo frame
    riga_dati = df.iloc[frame_corrente]
    pitch = riga_dati['Pitch_deg']
    roll = riga_dati['Roll_deg']
    yaw = riga_dati['Yaw_deg']

    # Riduzione e conversione
    frame_ridotto = cv2.resize(frame, (0, 0), fx=SCALA_IMMAGINE, fy=SCALA_IMMAGINE)
    gray_frame = cv2.cvtColor(frame_ridotto, cv2.COLOR_BGR2GRAY)
    altezza, larghezza = gray_frame.shape

    # --- SPOSTAMENTO DEL FULCRO (PIVOT POINT) ---
    # Definiamo il centro della sonda (metà larghezza, riga più in alto)
    pivot_x = larghezza / 2.0
    pivot_y = 0.0

    # Creazione della griglia di coordinate
    X, Y = np.meshgrid(np.arange(larghezza), np.arange(altezza))
    X = X.flatten()
    Y = Y.flatten()
    
    # Allineiamo i pixel al nuovo fulcro:
    # La profondità (asse Z nello spazio 3D) corrisponde alla Y dell'immagine 2D.
    # L'asse Y 3D lo lasciamo a 0 perché il piano è inizialmente piatto.
    X_3D = X - pivot_x
    Y_3D = np.zeros_like(X)
    Z_3D = Y - pivot_y  # I pixel più in basso avranno una Z maggiore (più profondi)

    intensita = gray_frame.flatten() / 255.0
    
    mask = intensita > SOGLIA_PIXEL
    X_3D = X_3D[mask]
    Y_3D = Y_3D[mask]
    Z_3D = Z_3D[mask]
    colori = intensita[mask]

    punti = np.vstack((X_3D, Y_3D, Z_3D)).T

    if len(punti) == 0:
        frame_corrente += 1
        continue

    # --- MATRICE DI ROTAZIONE (MPU6050) ---
    p = math.radians(pitch)
    r = math.radians(roll)
    y = math.radians(yaw)

    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])

    Matrice_Rotazione = Rz @ Ry @ Rx
    
    # Ruotiamo i punti attorno al nuovo perno
    punti_ruotati = np.dot(punti, Matrice_Rotazione.T)

    nube_punti_totale.append(punti_ruotati)
    colori_totali.append(colori)

    if frame_corrente % 25 == 0:
        print(f"   Frame {frame_corrente}/{totale_frame_csv} elaborato...")

    frame_corrente += 1

cap.release()

print("3. Compilazione della Nuvola di Punti 3D...")
punti_finali = np.vstack(nube_punti_totale)
colori_finali = np.concatenate(colori_totali)

# --- RENDER GRAFICO CON PYVISTA ---
print("4. Avvio visualizzazione grafica...")
cloud = pv.PolyData(punti_finali)

colori_rgb = np.stack((colori_finali * 255, colori_finali * 255, colori_finali * 255), axis=-1).astype(np.uint8)
cloud['RGB'] = colori_rgb

plotter = pv.Plotter(title="Ricostruzione 3D - Modalità Fanning")
plotter.add_points(cloud, scalars='RGB', rgb=True, point_size=1.5) 

#plotter.add_axes()
#plotter.show_bounds(grid='front', location='outer')
plotter.show()
