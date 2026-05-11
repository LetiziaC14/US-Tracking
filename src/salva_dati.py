import socket

UDP_IP = "0.0.0.0" # Ascolta da tutte le reti
UDP_PORT = 4210

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

print(f"Server avviato. In attesa di dati sulla porta {UDP_PORT}...")

with open("data\\scansioni_prova\\dati_sonda_01.csv", "a") as f:
    # Scrivi intestazione se il file è nuovo
    f.write("Tempo_ms,Pitch_deg,Roll_deg,Yaw_deg,Ax_g,Ay_g,Az_g\n")
    try:
        while True:
            data, addr = sock.recvfrom(1024)
            linea = data.decode('utf-8')
            print(f"Ricevuto da {addr}: {linea}")
            f.write(linea + "\n")
            f.flush()
    except KeyboardInterrupt:
        print("\nSalvataggio interrotto.")
