import logging
from pathlib import Path
from networkx import config
import argparse
import logging
import sys
import yaml
from pathlib import Path

# Importiamo solo il modulo che vogliamo testare
from src import visualization
from src.acquisition import run_acquisition
from src.visualization import render_3d 
# Attiviamo i log per vedere cosa succede
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
def load_config(config_path: Path) -> dict:
    """Legge il file YAML e lo converte in un dizionario Python."""
    if not config_path.exists():
        raise FileNotFoundError(f"File di configurazione non trovato in: {config_path}")
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def main():
    print("=== TEST ISOLATO MODULO Visualizzazione ===")
    
    # Definiamo due file temporanei da salvare direttamente qui nella cartella principale
    ROOT_DIR = Path(__file__).resolve().parent
    config_path = ROOT_DIR / "configs" / "config.yaml"
    config = load_config(config_path)
    print("In attesa di connessione... Premi il tasto sull'ESP32 per avviare.")
    print("Se la finestra video non si apre, cambia 'camera_index' da 1 a 0 nel codice.")
    print("Premi 'q' sulla finestra video in caso di emergenza per forzare l'uscita.\n")
    odom_csv = Path("data\\02_intermediate\\scansione_rene_5\\odometria.csv")
    frames_dir = Path("data\\02_intermediate\\scansione_rene_5\\cvc")
    render_img = Path("test_output\\render_finale_3d.stl")
    # Avviamo la funzione nuda e cruda
    visualization.render_3d(
            aligned_csv=odom_csv, 
            frames_dir=frames_dir, 
            output_image=render_img, 
            config=config
        )

    print("\n=== TEST CONCLUSO ===")
    print("Controlla nella cartella se i file 'test_output.csv' e 'test_output.avi' sono validi.")

if __name__ == "__main__":
    main()