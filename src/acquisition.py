import cv2
import socket
import time
import threading
import csv
import logging
from pathlib import Path

def run_acquisition(output_csv: Path, output_video: Path, host: str, port: int, camera_index: int):
    """
    Acquisisce contemporaneamente dati UDP (ESP32) e Video (Webcam/Grabber).
    Utilizza i thread per non bloccare il video in attesa dei pacchetti di rete.
    """
    # Eventi per sincronizzare i thread in modo sicuro
    is_recording = threading.Event()
    is_running = threading.Event()
    is_running.set()  # Stato iniziale: il sistema è in esecuzione

    def thread_sensore_udp():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((host, port))
        sock.settimeout(1.0)
        
        logging.info(f"[UDP] In ascolto su {host}:{port}...")
        
        with open(output_csv, mode='w', newline='') as file_csv:
            writer = csv.writer(file_csv)
            writer.writerow(['Timestamp_PC', 'Tempo_ESP_ms', 'Pitch_deg', 'Roll_deg', 'Yaw_deg', 'Ax_g', 'Ay_g', 'Az_g'])
            
            while is_running.is_set():
                try:
                    data, addr = sock.recvfrom(1024)
                    timestamp_pc = time.time()
                    linea = data.decode('utf-8').strip()
                    
                    if linea == "MARKER_START":
                        is_recording.set()
                        logging.info(">>> REGISTRAZIONE AVVIATA DAL PULSANTE <<<")
                        continue
                    elif linea == "MARKER_STOP":
                        is_recording.clear()
                        is_running.clear() # Diciamo a tutti i thread di fermarsi
                        logging.info("<<< REGISTRAZIONE FERMATA. Chiusura acquisizione. <<<")
                        break
                    
                    if is_recording.is_set():
                        writer.writerow([timestamp_pc] + linea.split(','))
                        
                except socket.timeout:
                    continue
                except Exception as e:
                    logging.error(f"[Errore UDP] {e}")
                    
        sock.close()
        logging.info("[UDP] Thread terminato.")

    def thread_acquisizione_video():
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 576)
        
        if not cap.isOpened():
            logging.error(f"[Video] Impossibile aprire la scheda all'indice {camera_index}.")
            is_running.clear()
            return

        logging.info("[Video] Scheda pronta. In attesa del MARKER_START...")
        
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_video = None
        stato_precedente_registrazione = False
        
        # Log dei tempi video (salvato nella stessa cartella dell'output video)
        log_tempi_path = output_video.with_name("log_tempi_video.csv")
        frame_counter = 0

        with open(log_tempi_path, mode='w', newline='') as file_log_video:
            log_writer = csv.writer(file_log_video)
            log_writer.writerow(['Numero_Frame', 'Timestamp_PC'])
            
            while is_running.is_set():
                ret, frame = cap.read()
                timestamp_frame = time.time()
                
                if not ret:
                    continue

                registrando_ora = is_recording.is_set()

                # Apertura file video al momento del trigger
                if registrando_ora and not stato_precedente_registrazione:
                    out_video = cv2.VideoWriter(str(output_video), fourcc, 25.0, (frame.shape[1], frame.shape[0]))
                    frame_counter = 0
                    stato_precedente_registrazione = True
                    
                # Scrittura su file se in registrazione
                if registrando_ora and out_video is not None:
                    out_video.write(frame)
                    log_writer.writerow([frame_counter, timestamp_frame])
                    frame_counter += 1
                    cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1) # Bollino rosso

                cv2.imshow('Ecografo - Live View', frame)
                
                # Uscita di emergenza con 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logging.warning("Acquisizione interrotta manualmente (Tasto Q).")
                    is_running.clear()
                    break

        # Pulizia risorse video
        cap.release()
        if out_video is not None:
            out_video.release()
        cv2.destroyAllWindows()
        logging.info("[Video] Thread terminato.")

    # Avvio coordinato dei thread
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    t_udp = threading.Thread(target=thread_sensore_udp)
    t_video = threading.Thread(target=thread_acquisizione_video)
    
    t_udp.start()
    t_video.start()
    
    # Aspettiamo che finiscano (quando is_running diventa False)
    t_udp.join()
    t_video.join()
    
    logging.info("Modulo di acquisizione concluso correttamente.")