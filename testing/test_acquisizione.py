import logging
from pathlib import Path

# Importiamo solo il modulo che vogliamo testare
from src.acquisition import run_acquisition

# Attiviamo i log per vedere cosa succede
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def main():
    print("=== TEST ISOLATO MODULO ACQUISIZIONE ===")
    
    # Definiamo due file temporanei da salvare direttamente qui nella cartella principale
    csv_di_prova = Path("test_output.csv")
    video_di_prova = Path("test_output.avi")

    print("In attesa di connessione... Premi il tasto sull'ESP32 per avviare.")
    print("Se la finestra video non si apre, cambia 'camera_index' da 1 a 0 nel codice.")
    print("Premi 'q' sulla finestra video in caso di emergenza per forzare l'uscita.\n")

    # Avviamo la funzione nuda e cruda
    run_acquisition(
        output_csv=csv_di_prova,
        output_video=video_di_prova,
        host="0.0.0.0",
        port=4210,
        camera_index=1  # <--- Cambia questo se la webcam/grabber non parte
    )

    print("\n=== TEST CONCLUSO ===")
    print("Controlla nella cartella se i file 'test_output.csv' e 'test_output.avi' sono validi.")

if __name__ == "__main__":
    main()