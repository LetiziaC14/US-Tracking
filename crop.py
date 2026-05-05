import cv2
import os

# Configurazione percorsi
input_folder = r'C:\Users\letiz\Documents\Huvant\US-Tracking\data\01_raw\scansione_rene_5\frames_scansione_eco'
output_folder = r'C:\Users\letiz\Documents\Huvant\US-Tracking\data\01_raw\scansione_rene_5\frames_scansione_eco_crop'

# Crea la cartella di output se non esiste
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

def batch_crop_from_first():
    # 1. Filtra solo i file immagine validi
    valid_ext = ('.png', '.jpg', '.jpeg', '.webp')
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(valid_ext)]

    if not image_files:
        print("Nessuna immagine trovata nella cartella di input.")
        return

    # 2. Carica la prima immagine per il setup
    first_filename = image_files[0]
    first_img_path = os.path.join(input_folder, first_filename)
    first_img = cv2.imread(first_img_path)

    if first_img is None:
        print(f"Errore nella lettura della prima immagine: {first_filename}")
        return

    # 3. Interfaccia per il ritaglio manuale
    print(f"Definisci l'area di ritaglio sulla prima immagine ({first_filename}).")
    print("Trascina per selezionare, premi 'INVIO' per confermare.")
    
    roi = cv2.selectROI("Imposta Crop Iniziale", first_img, fromCenter=False, showCrosshair=True)
    x, y, w, h = roi
    cv2.destroyAllWindows()

    # 4. Verifica che la selezione sia valida
    if w == 0 or h == 0:
        print("Selezione annullata o non valida. Operazione interrotta.")
        return

    print(f"\nCoordinate acquisite: x={x}, y={y}, w={w}, h={h}")
    print("Applicazione del ritaglio in batch...\n")

    # 5. Applica il ritaglio a tutte le immagini (inclusa la prima)
    for filename in image_files:
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"Impossibile leggere {filename}, salto il file.")
            continue
            
        # Estrai le dimensioni dell'immagine corrente
        img_h, img_w = img.shape[:2]
        
        # Slicing sicuro: evita crash se un'immagine successiva è più piccola delle coordinate di crop
        y_start = int(y)
        y_end = int(min(y + h, img_h))
        x_start = int(x)
        x_end = int(min(x + w, img_w))
        
        # Esegui il ritaglio solo se le coordinate rientrano nell'immagine
        if y_start < img_h and x_start < img_w:
            cropped_img = img[y_start:y_end, x_start:x_end]
            save_path = os.path.join(output_folder, f"crop_{filename}")
            cv2.imwrite(save_path, cropped_img)
            print(f"Salvato: {save_path}")
        else:
            print(f"Errore: il crop è fuori dai limiti per l'immagine {filename}.")

    print("\nElaborazione batch completata.")

if __name__ == "__main__":
    batch_crop_from_first()