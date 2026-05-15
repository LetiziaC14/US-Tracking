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
        # Parametri di robustezza stream video.
        warmup_seconds = 1.2
        warmup_discard_frames = 40
        max_consecutive_read_failures = 40
        max_consecutive_dark_frames = 30
        dark_mean_threshold = 12.0
        dark_std_threshold = 8.0
        reopen_cooldown_s = 0.35

        def _frame_is_unusable(frame) -> bool:
            if frame is None:
                return True
            if frame.ndim == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            mean, std = cv2.meanStdDev(gray)
            mean_v = float(mean[0][0])
            std_v = float(std[0][0])
            return mean_v < dark_mean_threshold and std_v < dark_std_threshold

        def _open_capture():
            cap_local = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            cap_local.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
            cap_local.set(cv2.CAP_PROP_FRAME_HEIGHT, 576)
            cap_local.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap_local.isOpened():
                return None

            # Warm-up: lascia stabilizzare il grabber e scarta i primi frame.
            deadline = time.time() + warmup_seconds
            discarded = 0
            while time.time() < deadline or discarded < warmup_discard_frames:
                ret, _ = cap_local.read()
                if ret:
                    discarded += 1
                else:
                    time.sleep(0.01)
            return cap_local

        cap = _open_capture()
        if cap is None:
            logging.error(f"[Video] Impossibile aprire la scheda all'indice {camera_index}.")
            is_running.clear()
            return

        logging.info("[Video] Scheda pronta. In attesa del MARKER_START...")
        
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_video = None
        stato_precedente_registrazione = False
        consecutive_read_failures = 0
        consecutive_dark_frames = 0
        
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
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= max_consecutive_read_failures:
                        logging.warning("[Video] Troppi read falliti consecutivi. Riapertura stream...")
                        cap.release()
                        time.sleep(reopen_cooldown_s)
                        cap = _open_capture()
                        consecutive_read_failures = 0
                        consecutive_dark_frames = 0
                        if cap is None:
                            logging.error("[Video] Riapertura stream fallita.")
                            is_running.clear()
                            break
                    continue

                consecutive_read_failures = 0

                if _frame_is_unusable(frame):
                    consecutive_dark_frames += 1
                    if consecutive_dark_frames >= max_consecutive_dark_frames:
                        logging.warning("[Video] Frame neri/sbiaditi persistenti. Riapertura stream...")
                        cap.release()
                        time.sleep(reopen_cooldown_s)
                        cap = _open_capture()
                        consecutive_dark_frames = 0
                        consecutive_read_failures = 0
                        if cap is None:
                            logging.error("[Video] Riapertura stream fallita.")
                            is_running.clear()
                            break
                    continue
                else:
                    consecutive_dark_frames = 0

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
