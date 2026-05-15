import socket
import os

UDP_IP = "0.0.0.0" # Ascolta da tutte le reti
UDP_PORT = 4210

# Messaggi per la discovery dinamica
DISCOVERY_MSG = "SEARCH_SERVER"
SERVER_ACK = "HERE_I_AM"

# Setup del socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
# Questa riga permette di riavviare lo script senza l'errore "Porta già in uso"
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) 
sock.bind((UDP_IP, UDP_PORT))

print(f"Server avviato. In attesa di dati sulla porta {UDP_PORT}...\n")

# Creazione sicura del percorso se non esiste
percorso_file = "data\\scansioni_prova\\dati_sonda_01.csv"
os.makedirs(os.path.dirname(percorso_file), exist_ok=True)

with open(percorso_file, "a") as f:
    # Scrivi l'intestazione SOLO se il file è completamente vuoto/nuovo
    if os.stat(percorso_file).st_size == 0:
        f.write("Tempo_ms,Pitch_deg,Roll_deg,Yaw_deg,Ax_g,Ay_g,Az_g\n")

    try:
        while True:
            data, addr = sock.recvfrom(1024)
            # .strip() rimuove gli a capo o gli spazi vuoti accidentali
            linea = data.decode('utf-8').strip() 

            # --- 1. GESTIONE RICERCA RETE ---
            if linea == DISCOVERY_MSG:
                print(f"[RETE] Richiesta da ESP32 ({addr[0]}). Invio conferma...")
                sock.sendto(SERVER_ACK.encode('utf-8'), addr)
                continue # Salta il resto del ciclo, non scrivere nel CSV

            # --- 2. GESTIONE MARKER START/STOP ---
            if linea == "MARKER_START":
                print("\n>>> INIZIO ACQUISIZIONE DATI <<<")
                continue
            elif linea == "MARKER_STOP":
                print(">>> FINE ACQUISIZIONE DATI <<<\n")
                continue

            # --- 3. SALVATAGGIO DATI REALI IMU ---
            # Se arriva qui, significa che è una vera riga di dati numerici
            print(f"Ricevuto da {addr[0]}: {linea}")
            f.write(linea + "\n")
            f.flush()

    except KeyboardInterrupt:
        print("\n[!] Salvataggio interrotto dall'utente.")