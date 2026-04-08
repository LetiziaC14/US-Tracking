import cv2
import serial
import time
import threading
import csv
import sys

# --- CONFIGURAZIONI HARDWARE ---
INDICE_WEBCAM = 1          # Modifica se la chiavetta video ha un indice diverso
PORTA_SERIALE = 'COM3'     # INSERISCI LA TUA PORTA COM ESATTA (es. 'COM3', 'COM5')
BAUD_RATE = 115200

# --- VARIABILI GLOBALI CONDIVISE ---
is_recording = False
is_running = True

def thread_sensore_seriale():
    """Thread dedicato alla ricezione cablata dei dati dall'ESP32 tramite porta COM"""
    global is_recording, is_running
    
    try:
        # Apertura della porta seriale
        ser = serial.Serial(PORTA_SERIALE, BAUD_RATE, timeout=1.0)
        print(f"[Sensore] Seriale connessa su {PORTA_SERIALE} a {BAUD_RATE} baud.")
    except serial.SerialException as e:
        print(f"[Errore Sensore] Impossibile aprire la porta {PORTA_SERIALE}. Controlla il cavo o Gestione Dispositivi.")
        is_running = False
        return

    # Apertura del file CSV per il salvataggio dei dati inerziali
    with open('dati_sensore_cablato.csv', mode='w', newline='') as file_csv:
        writer = csv.writer(file_csv)
        # Intestazione con il Timestamp del PC come ancoraggio primario
        writer.writerow(['Timestamp_PC', 'Tempo_ESP_ms', 'Pitch_deg', 'Roll_deg', 'Yaw_deg', 'Ax_g', 'Ay_g', 'Az_g'])
        
        while is_running:
            try:
                if ser.in_waiting > 0:
                    # Lettura e pulizia della stringa in arrivo
                    linea_grezza = ser.readline().decode('utf-8', errors='ignore').strip()
                    timestamp_pc = time.time() # Tempo assoluto del PC

                    # Ignora le righe vuote
                    if not linea_grezza:
                        continue
                    
                    # --- LOGICA DI TRIGGER (Legge le stampe esatte di Arduino) ---
                    if "START:" in linea_grezza:
                        is_recording = True
                        print("\n[Sistema] >>> REGISTRAZIONE AVVIATA (Via Cavo) <<<")
                        # Flush del buffer seriale per evitare dati vecchi accumulati
                        ser.reset_input_buffer() 
                        continue
                    elif "STOP:" in linea_grezza:
                        is_recording = False
                        print("\n[Sistema] <<< REGISTRAZIONE FERMATA (Via Cavo) <<<")
                        continue
                    
                    # --- SALVATAGGIO DATI ---
                    if is_recording:
                        # Assicuriamoci che la stringa contenga dati validi (almeno 6 virgole)
                        if linea_grezza.count(',') >= 6:
                            dati_parsati = linea_grezza.split(',')
                            writer.writerow([timestamp_pc] + dati_parsati)
                            
            except Exception as e:
                print(f"[Errore Lettura Seriale] {e}")
                break
                
    ser.close()
    print("[Sensore] Thread Seriale terminato.")

def thread_acquisizione_video():
    """Thread dedicato all'estrazione continua dei frame dall'adattatore USB analogico"""
    global is_recording, is_running
    
    cap = cv2.VideoCapture(INDICE_WEBCAM)
    # Forzatura risoluzione PAL/NTSC tipica dei frame grabber RCA
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 576)
    
    if not cap.isOpened():
        print(f"[Errore Video] Impossibile aprire la scheda di acquisizione all'indice {INDICE_WEBCAM}.")
        is_running = False
        return

    print("[Video] Scheda di acquisizione pronta.")
    
    fourcc = cv2.VideoWriter.fourcc(*'XVID')
    out_video = None
    frame_counter = 0
    stato_precedente_registrazione = False
    
    # File per la sincronizzazione dei tempi del video
    with open('log_tempi_video_cablato.csv', mode='w', newline='') as file_log_video:
        log_writer = csv.writer(file_log_video)
        log_writer.writerow(['Numero_Frame', 'Timestamp_PC'])
        
        while is_running:
            ret, frame = cap.read()
            timestamp_frame = time.time() # Tempo assoluto del PC al frame
            
            if not ret:
                continue

            # Apertura dinamica del file video al ricevimento del trigger START
            if is_recording and not stato_precedente_registrazione:
                out_video = cv2.VideoWriter('scansione_eco_cablata.avi', fourcc, 25.0, (frame.shape[1], frame.shape[0]))
                frame_counter = 0
                stato_precedente_registrazione = True
                
            # Chiusura dinamica al trigger STOP
            elif not is_recording and stato_precedente_registrazione:
                if out_video is not None:
                    out_video.release()
                stato_precedente_registrazione = False

            # Scrittura su disco durante la registrazione
            if is_recording:
                out_video.write(frame)
                log_writer.writerow([frame_counter, timestamp_frame])
                frame_counter += 1
                
                # Feedback visivo: Bollino rosso nell'angolo in alto a sinistra
                cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)

            # Mostra l'interfaccia a schermo
            cv2.imshow('Ecografo - Live View (USB Seriale)', frame)
            
            # Chiusura sicura globale tramite il tasto 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                is_running = False
                break

    cap.release()
    if out_video is not None:
        out_video.release()
    cv2.destroyAllWindows()
    print("[Video] Thread terminato.")

# --- INIZIALIZZAZIONE SISTEMA MULTITHREADING ---
if __name__ == "__main__":
    print("Avvio sistema Master. Controlla che il PCB 1 sia collegato via USB.")
    print("Premi il tasto 'q' sulla finestra video per chiudere il programma in sicurezza.\n")
    
    t_seriale = threading.Thread(target=thread_sensore_seriale)
    t_video = threading.Thread(target=thread_acquisizione_video)
    
    t_seriale.start()
    t_video.start()
    
    # Attendiamo la chiusura dei thread
    t_video.join()
    t_seriale.join()
    
    print("Sincronizzazione conclusa. File generati con successo. Uscita.")
    sys.exit()
