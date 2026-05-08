import argparse
import logging
import sys
import yaml
import shutil
import time
from pathlib import Path

# =====================================================================
# 1. RISOLUZIONE DEL PERCORSO ROOT
# =====================================================================
# Calcola il percorso assoluto della cartella che contiene questo script
ROOT_DIR = Path(__file__).resolve().parent

# Aggiunge la root al PYTHONPATH in modo che Python trovi sempre la cartella 'src'
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# =====================================================================
# 2. IMPORT DEI MODULI DELLA PIPELINE
# =====================================================================
from src import acquisition, odometry, preprocessing, segmentation, visualization

# Configurazione globale del logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')

def load_config(config_path: Path) -> dict:
    """Legge il file YAML e lo converte in un dizionario Python."""
    if not config_path.exists():
        raise FileNotFoundError(f"File di configurazione non trovato in: {config_path}")
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def _clear_directory(directory: Path):
    """Svuota una directory mantenendo la directory stessa."""
    if not directory.exists():
        return

    def _remove_item_with_retries(item: Path, max_retries: int = 6):
        for attempt in range(max_retries):
            try:
                if not item.exists():
                    return
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                # Tipico su Windows quando file/cartelle sono temporaneamente lockati.
                pass
            except OSError as exc:
                # WinError 145: directory not empty
                # WinError 32: file in use
                # WinError 5: access denied (transitorio)
                if getattr(exc, "winerror", None) not in {145, 32, 5}:
                    raise
            time.sleep(0.15 * (attempt + 1))
        raise OSError(f"Impossibile rimuovere '{item}' dopo {max_retries} tentativi.")

    # Più passate per gestire file che appaiono durante la cancellazione.
    for _ in range(4):
        items = list(directory.iterdir())
        if not items:
            return
        for item in items:
            _remove_item_with_retries(item)

def run_pipeline(trial_name: str, skip_acquisition: bool):
    # Caricamento della configurazione centralizzata
    config_path = ROOT_DIR / "configs" / "config.yaml"
    config = load_config(config_path)
    
    # Creazione dinamica delle cartelle per la prova corrente
    base_dir = ROOT_DIR / "data" / "01_raw" / trial_name
    inter_dir = ROOT_DIR / "data" / "02_intermediate" / trial_name
    out_dir = ROOT_DIR / "data" / "03_outputs" / trial_name
    
    base_dir.mkdir(parents=True, exist_ok=True)
    inter_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per ogni esecuzione si rigenerano completamente intermedi e output del trial.
    _clear_directory(inter_dir)
    _clear_directory(out_dir)
    logging.info(f"Cartelle pulite: {inter_dir} e {out_dir}")
    
    # Definizione standardizzata dei percorsi dei file
    imu_csv = base_dir / "dati_sensore.csv"
    video_file = base_dir / "scansione_eco.avi"
    odom_csv = inter_dir / "odometria.csv"
    raw_frames_dir = inter_dir / "raw_frames"
    frames_dir = inter_dir / "segmentation_frames"
    preprocessing_dir = inter_dir / "preprocessing_frames"
    render_img = out_dir / "render_finale_3d.stl"

    logging.info(f"=== INIZIO PIPELINE PER: {trial_name} ===")

    try:
        # FASE 1: Acquisizione Duale (UDP + Video)
        if not skip_acquisition:
            logging.info("Apertura flussi video e sensori. In attesa del pulsante ESP32...")
            acquisition.run_acquisition(
                output_csv=imu_csv, 
                output_video=video_file,
                host=config["acquisition"]["host"], 
                port=config["acquisition"]["port"],
                camera_index=config["acquisition"].get("camera_index", 0)
            )
        else:
            logging.info(f"Acquisizione saltata (--skip-acq). Utilizzo i dati esistenti in {base_dir}")

        # FASE 2: Odometria (IMU -> Traiettoria 3D)
        logging.info("Calcolo odometria in corso...")
        odometry.calculate_position(
            imu_file=imu_csv, 
            output_file=odom_csv, 
            config=config
        )

        # FASE 3: Estrazione frame dal video di acquisizione
        logging.info("Estrazione frame grezzi dal video di acquisizione...")
        segmentation.extract_video_frames(
            video_file=video_file,
            out_dir=raw_frames_dir,
        )

        # FASE 3.1: Preprocessing dei frame grezzi
        logging.info("Preprocessing in corso...")
        preprocessing_config = dict(config["preprocessing"])
        manual_crop_enabled = preprocessing_config.get(
            "manual_crop",
            config.get("segmentation", {}).get("manual_crop", False)
        )

        if manual_crop_enabled:
            logging.info("manual_crop=true: seleziona il crop manuale sul primo frame.")
            selected_crop_box = preprocessing.select_manual_crop_box(raw_frames_dir)
            if selected_crop_box is None:
                raise RuntimeError("Crop manuale annullato o non valido.")
            preprocessing_config["crop_box"] = selected_crop_box
            logging.info(f"Crop manuale applicato a tutti i frame: {selected_crop_box}")

        preprocessing.run_preprocessing(
            input_dir=raw_frames_dir,
            output_dir=preprocessing_dir,
            config=preprocessing_config
        )

        # Assicuriamo che la segmentazione usi i frame preprocessati
        config["segmentation"]["input_frames_dir"] = str(preprocessing_dir)

        # FASE 4: AI Segmentazione (Preprocessed Frames -> Maschere PNG)
        logging.info("Segmentazione AI in corso sui frame preprocessati...")
        segmentation.run_inference(
            video_file=video_file,
            weights_path=ROOT_DIR / config["segmentation"]["weights_path"],
            output_dir=frames_dir,
            config=config
        )

        # FASE 5: Costruzione e Rendering Scena 3D
        logging.info("Generazione ambiente 3D...")
        visualization.render_3d(
            aligned_csv=odom_csv, 
            frames_dir=frames_dir, 
            output_image=render_img, 
            config=config
        )

        logging.info(f"=== PIPELINE COMPLETATA CON SUCCESSO. Risultati in {out_dir} ===")

    except Exception as e:
        logging.error(f"Pipeline interrotta a causa di un errore critico: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avvia la pipeline di Sensor Fusion Ecografica")
    parser.add_argument(
        "--trial", 
        type=str, 
        required=True, 
        help="Nome univoco della prova (es. scansione_rene_01). Creerà le relative cartelle."
    )
    parser.add_argument(
        "--skip-acq", 
        action="store_true", 
        help="Salta la fase di acquisizione dal vivo. Utile per rielaborare dati già acquisiti."
    )
    
    args = parser.parse_args()
    run_pipeline(args.trial, args.skip_acq)
