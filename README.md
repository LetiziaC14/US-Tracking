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
Il lato PC è gestito da una pipeline modulare scritta in Python, progettata per l'elaborazione dei dati grezzi, l'applicazione dell'Intelligenza Artificiale e la generazione dell'ambiente 3D finale. Il sistema è governato centralmente da un file `configs/config.yaml`.

La pipeline si divide in 4 moduli principali:
1. **Acquisizione (`acquisition.py`):** Utilizza il multi-threading per ascoltare i pacchetti UDP dall'ESP32 e registrare i frame dalla scheda di acquisizione USB. L'avvio e l'arresto della registrazione sono comandati direttamente dall'hardware (pressione del tasto sull'ESP32).
2. **Odometria (`odometry.py`):** Converte i dati grezzi dell'IMU (Pitch, Roll, Yaw) in una traiettoria spaziale 3D (X, Y, Z). Applica filtri per rimuovere il bias, compensare la deriva del giroscopio e calcolare il percorso basandosi sulla lunghezza dell'arco della curva inserita.
3. **Segmentazione AI (`segmentation.py`):** Sfrutta un modello di Deep Learning allo stato dell'arte (**Segformer**) per l'inferenza semantica sulle immagini ecografiche. Include un'interfaccia interattiva per definire manualmente la Region of Interest (ROI) (crop) prima di avviare l'elaborazione, garantendo la massima precisione sui tessuti.
4. **Rendering 3D (`visualization.py`):** Unisce la traiettoria spaziale (Odometria) con le maschere predittive dell'AI utilizzando `PyVista`. Mappa ogni frame bidimensionale segmentato lungo il percorso 3D calcolato, generando la ricostruzione volumetrica finale.

---
## 💻 Esecuzione
L'intera pipeline viene gestita da riga di comando. Prima di iniziare, assicurati di aver aperto il terminale e di esserti posizionato nella cartella principale del progetto (`US-Tracking/`).

```bash
python pipeline.py --trial nome_della_prova
```

## 📂 Struttura del Progetto
Il repository è organizzato per mantenere una rigorosa separazione tra codice, configurazioni e dati clinici/sperimentali.

```text
progetto_ecografo/
├── arduino/                     # Firmware C++ per ESP32
├── configs/
│   └── config.yaml             
├── data/                       
│   ├── 01_raw/                  # Video .avi e CSV Sensori grezzi
│   ├── 02_intermediate/         # odometria calcolata
│   └── 03_outputs/              
├── models/
│   └── best_model.pth           # Pesi pre-addestrati 
├── src/                         
│   ├── __init__.py
│   ├── acquisition.py           
│   ├── odometry.py              
│   ├── segmentation.py          
│   └── visualization.py         
├── pipeline.py                  
└── requirements.txt             