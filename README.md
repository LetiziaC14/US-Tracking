# Tracciamento Spaziale Sincronizzato per Sonde Ecografiche (Echo-IMU Sync)

## 📌 Introduzione
Questo progetto fornisce un'architettura hardware e software per tracciare la posizione spaziale di una sonda ecografica durante una scansione clinica. Il sistema acquisisce il segnale video analogico in uscita dalla macchina e sincronizza in tempo reale con i dati inerziali catturati da un circuito esterno applicato sulla sonda.

## 🎯 Obiettivo
L'obiettivo è creare una corrispondenza temporale precisa e affidabile tra i due flussi di dati :
1. Le immagini ecografiche in uscita dal macchinario.
2. L'orientamento spaziale della sonda (accelerazione e rotazione calcolati tramite IMU).

## 🔌 Architettura del Circuito
* **Modulo Sensore (PCB 2 - Fissato sulla Sonda):**
  * **Componente principale:** Modulo IMU GY-521 (Accelerometro e Giroscopio MPU6050).
  * **Interfaccia:** Connettore JST a 4 pin.
  
* **Modulo Logico e di Controllo (PCB 1 - Remoto):**
  * **Microcontrollore:** Arduino Nano ESP32 per l'elaborazione dei dati grezzi.
  * **Interfaccia Visiva:** Display OLED SSD1306 per il monitoraggio dello stato del sistema in tempo reale.
  * **Trigger Hardware:** Un pulsante tattico esterno collegato al pin D2 dell'ESP32. La sua pressione genera un interrupt che invia il segnale di "Start/Stop" al PC per allineare temporalmente l'acquisizione video e dati.

* **Modulo di Acquisizione Video (RCA to USB Capture UVC):**
  * **Funzione:** Un Frame Grabber hardware che preleva il segnale video analogico Composito dall'uscita `VIDEO OUT` e lo converte in formato digitale.
  * **Standard UVC (USB Video Class):** L'utilizzo di questo standard permette al computer operativo di riconoscere nativamente il macchinario ecografico come una "webcam" standard plug-and-play.

* **Cablaggio e Interfacciamento:**
  * I due PCB (Sensore e Logica) comunicano tramite protocollo I2C su un cavo flessibile a 4 fili staccabile.
  * Il Modulo Logico trasmette i dati telemetrici al PC tramite cavo USB-C (porta Seriale/COM).
  * Il Modulo Video è connesso all'ecografo tramite un cavo RCA singolo (video composito giallo) e al PC di elaborazione tramite porta USB.


## ⚙️ Architettura Software (Pipeline Python) 
La pipeline e` orchestrata da `pipeline.py` e usa i moduli in `src/`.

### 1) Acquisizione (`src/acquisition.py`)
- Due thread paralleli:
- thread UDP: riceve pacchetti e marker da ESP32.
- thread video: acquisisce frame da OpenCV e visualizza live.
- La scrittura su file parte solo dopo `MARKER_START`.
- Alla ricezione di `MARKER_STOP` entrambi i thread terminano.
- Output:
- `data/01_raw/<trial>/dati_sensore.csv`
- `data/01_raw/<trial>/scansione_eco.avi`
- `data/01_raw/<trial>/log_tempi_video.csv`

### 2) Odometria (`src/odometry.py`)
- Converte i dati grezzi dell'IMU (Pitch, Roll, Yaw) in una traiettoria spaziale 3D (X, Y, Z). Applica filtri per rimuovere il bias, compensare la deriva del giroscopio e calcolare il percorso basandosi sulla lunghezza dell'arco della curva inserita `distanza_totale_mm`.
- Output principale: `data/02_intermediate/<trial>/odometria.csv`.


### 3) Segmentazione (`src/segmentation.py`)
- Modello: `Segformer (mit_b0)` via `segmentation_models_pytorch`, 3 classi.
- Inferenza frame-by-frame con resize a `image_size`.
- ROI:
- manuale (`cv2.selectROI`) oppure da `crop_roi` in config;
- auto-crop stimato da profili di intensita` su frame campionati (se usato).
- Post-processing:
- recupero secondaria struttura con soglia probabilistica + morfologia + connected components;
- merge opzionale foreground in due-classi (foreground/background).
- Output attuale salvato: preview RGB `*_pred_mask_vis.png`.

### 4) Ricostruzione 3D e STL (`src/visualization.py`)
- Smoothing temporale/spaziale della traiettoria:
- median+mean rolling + EMA per angoli e posizioni;
- limitazione step angolare massimo;
- Costruzione volume 3D da maschere binarie.
- mantenimento delle `N` componenti piu` grandi (`components_to_keep`) con soglia voxel (`min_component_voxels`).
- smoothing mesh (`laplacian` o `taubin`);


## Esecuzione
```bash
python pipeline.py --trial scansione_rene_5
```

Per rielaborare dati gia` acquisiti:
```bash
python pipeline.py --trial scansione_rene_5 --skip-acq
```

## Struttura Progetto
```text
US-Tracking/
|-- arduino/
|-- configs/
|   `-- config.yaml
|-- data/
|   |-- 01_raw/
|   |-- 02_intermediate/
|   `-- 03_outputs/
|-- models/
|-- src/
|   |-- acquisition.py
|   |-- odometry.py
|   |-- segmentation.py
|   `-- visualization.py
|-- pipeline.py
`-- requirements.txt
```

Installa:
```bash
pip install -r requirements.txt
```