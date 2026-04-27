import cv2
import socket
import time
import threading
import csv
import sys

# --- CONFIGURAZIONI ---
INDICE_WEBCAM = 1      # Cambia a 0 se la finestra continua a non aprirsi
UDP_IP = "0.0.0.0"     # Ascolta da qualsiasi dispositivo in rete
UDP_PORT = 4210

# --- VARIABILI GLOBALI CONDIVISE ---
is_recording = False
is_running = True

def thread_sensore_udp():
    """Thread dedicato alla ricezione wireless dei dati dall'ESP32"""
    global is_recording, is_running
    
    # Configurazione Socket UDP
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    # Impostiamo un timeout per permettere al ciclo di chiudersi in sicurezza
    sock.settimeout(1.0) 
    
    print(f"[Sensore] Server UDP in ascolto sulla porta {UDP_PORT}...")
    
    with open('dati_sensore.csv', mode='w', newline='') as file_csv:
        writer = csv.writer(file_csv)
        writer.writerow(['Timestamp_PC', 'Tempo_ESP_ms', 'Pitch_deg', 'Roll_deg', 'Yaw_deg', 'Ax_g', 'Ay_g', 'Az_g'])
        
        while is_running:
            try:
                data, addr = sock.recvfrom(1024)
                timestamp_pc = time.time() 
                
                linea = data.decode('utf-8').strip()
                
                # --- LOGICA DI TRIGGER ---
                if linea == "MARKER_START":
                    is_recording = True
                    print("\n[Sistema] >>> REGISTRAZIONE AVVIATA <<<")
                    continue
                elif linea == "MARKER_STOP":
                    is_recording = False
                    print("\n[Sistema] <<< REGISTRAZIONE FERMATA <<<")
                    continue
                
                # --- SALVATAGGIO DATI ---
                if is_recording:
                    dati_parsati = linea.split(',')
                    writer.writerow([timestamp_pc] + dati_parsati)
                    
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[Errore UDP] {e}")
                
    sock.close()
    print("[Sensore] Thread UDP terminato.")

def thread_acquisizione_video():
    """Thread dedicato all'estrazione continua dei frame dall'adattatore USB"""
    global is_recording, is_running
    
    # ---> MODIFICA APPLICATA QUI <---
    # Aggiunto cv2.CAP_DSHOW per forzare l'uso di DirectShow ed evitare blocchi su Windows
    cap = cv2.VideoCapture(INDICE_WEBCAM, cv2.CAP_DSHOW)
    
    # Forza una risoluzione standard per i frame grabber analogici (RCA/S-Video)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 576)
    
    if not cap.isOpened():
        print(f"[Errore Video] Impossibile aprire la scheda all'indice {INDICE_WEBCAM}. Prova a cambiare INDICE_WEBCAM a 0.")
        is_running = False
        return

    print("[Video] Scheda di acquisizione pronta.")
    
    fourcc = cv2.VideoWriter.fourcc(*'XVID')
    out_video = None
    frame_counter = 0
    stato_precedente_registrazione = False
    
    with open('log_tempi_video.csv', mode='w', newline='') as file_log_video:
        log_writer = csv.writer(file_log_video)
        log_writer.writerow(['Numero_Frame', 'Timestamp_PC'])
        
        while is_running:
            ret, frame = cap.read()
            timestamp_frame = time.time() 
            
            # Se il fotogramma è vuoto, ignora il ciclo per evitare crash
            if not ret:
                continue

            # Apertura del file video al trigger
            if is_recording and not stato_precedente_registrazione:
                out_video = cv2.VideoWriter('scansione_eco.avi', fourcc, 25.0, (frame.shape[1], frame.shape[0]))
                frame_counter = 0
                stato_precedente_registrazione = True
                
            # Chiusura del file video al trigger
            elif not is_recording and stato_precedente_registrazione:
                if out_video is not None:
                    out_video.release()
                stato_precedente_registrazione = False

            # Salvataggio effettivo su disco
            if is_recording:
                out_video.write(frame)
                log_writer.writerow([frame_counter, timestamp_frame])
                frame_counter += 1
                # Bollino rosso per feedback visivo
                cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)

            # Disegna la finestra a schermo
            cv2.imshow('Ecografo - Live View', frame)
            
            # Tasto 'q' per uscire
            if cv2.waitKey(1) & 0xFF == ord('q'):
                is_running = False
                break

    cap.release()
    if out_video is not None:
        out_video.release()
    cv2.destroyAllWindows()
    print("[Video] Thread terminato.")

# --- AVVIO DEL SISTEMA ---
if __name__ == "__main__":
    print("Avvio sistema... Premi 'q' sulla finestra video per spegnere.")
    
    t_udp = threading.Thread(target=thread_sensore_udp)
    t_video = threading.Thread(target=thread_acquisizione_video)
    
    t_udp.start()
    t_video.start()
    
    t_video.join()
    t_udp.join()
    
    print("Spegnimento completato in sicurezza.")
    sys.exit()
  