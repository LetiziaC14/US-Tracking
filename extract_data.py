import h5py
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# 1. Inserisci il percorso del file .h5 che hai scaricato
file_path = r"C:\Users\letiz\Documents\Huvant\US-Tracking\train_data\000\RH_Par_C_PtD.h5"  # <-- MODIFICA QUI

# 2. Caricamento dei dati
print(f"Caricamento del file: {file_path}")
with h5py.File(file_path, 'r') as f:
    # Carica l'array dei frame in memoria
    # Shape attesa: [N, 480, 640]
    frames = f['frames'][:]
    
num_frames = frames.shape[0]
print(f"Trovati {num_frames} frame con risoluzione {frames.shape[1]}x{frames.shape[2]}.")

# 3. Configurazione dell'interfaccia Matplotlib
fig, ax = plt.subplots(figsize=(8, 6))
# Lascia spazio in basso per lo slider
plt.subplots_adjust(bottom=0.25)

# Visualizza il primo frame iniziale (indice 0)
# Utilizziamo la colormap 'gray' standard per le ecografie
img_display = ax.imshow(frames[0], cmap='gray', vmin=0, vmax=255)
ax.set_title(f"Scan Ecografico - Frame 0 / {num_frames - 1}")
ax.axis('off')

# 4. Creazione dello Slider
ax_slider = plt.axes([0.15, 0.1, 0.7, 0.03])
slider = Slider(
    ax=ax_slider,
    label='Indice Frame',
    valmin=0,
    valmax=num_frames - 1,
    valinit=0,
    valstep=1
)

# 5. Funzione di aggiornamento
def update(val):
    # Ottieni il valore attuale dello slider
    idx = int(slider.val)
    # Aggiorna i dati dell'immagine
    img_display.set_data(frames[idx])
    # Aggiorna il titolo
    ax.set_title(f"Scan Ecografico - Frame {idx} / {num_frames - 1}")
    # Ridisegna la figura
    fig.canvas.draw_idle()

# Collega l'evento di movimento dello slider alla funzione di aggiornamento
slider.on_changed(update)

# Avvia l'interfaccia
plt.show()