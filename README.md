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
  * **Funzione:** Un Frame Grabber hardware (adattatore) che preleva il segnale video analogico Composito dall'uscita `VIDEO OUT` (dotata di adattatore BNC-RCA) posta sul retro dell'ecografo Aloka e lo converte in formato digitale.
  * **Standard UVC (USB Video Class):** L'utilizzo di questo standard permette al computer operativo di riconoscere nativamente il macchinario ecografico come una "webcam" standard plug-and-play, senza richiedere driver proprietari (es. compatibilità nativa con OBS o librerie Python).
  * **Integrazione PC:** Consente allo script Python di utilizzare librerie standard di computer vision (OpenCV) per estrarre i singoli fotogrammi in tempo reale, intercettandoli esattamente nel momento in cui vengono generati per applicarvi il timestamp di sistema.

* **Cablaggio e Interfacciamento:**
  * I due PCB (Sensore e Logica) comunicano tramite protocollo I2C su un cavo flessibile a 4 fili staccabile.
  * Il Modulo Logico trasmette i dati telemetrici al PC tramite cavo USB-C (porta Seriale/COM).
  * Il Modulo Video è connesso all'ecografo tramite un cavo RCA singolo (video composito giallo) e al PC di elaborazione tramite porta USB.
