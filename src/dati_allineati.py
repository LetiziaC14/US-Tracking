import pandas as pd
import sys

print("Avvio sincronizzazione dei file...")

# --- 1. CARICAMENTO DATI ---
try:
    df_video = pd.read_csv('log_tempi_video.csv')
    df_sensore = pd.read_csv('dati_sensore.csv')
except FileNotFoundError:
    print("Errore: Impossibile trovare i file CSV di input.")
    print("Assicurati che 'log_tempi_video.csv' e 'dati_sensore.csv' siano in questa cartella.")
    sys.exit()

# --- 2. ORDINAMENTO CRONOLOGICO ---
# Requisito matematico fondamentale per la funzione merge_asof
df_video = df_video.sort_values('Timestamp_PC')
df_sensore = df_sensore.sort_values('Timestamp_PC')

# --- 3. ALLINEAMENTO NEAREST NEIGHBOR ---
# Per ogni riga del video, cerca la riga del sensore con il Timestamp_PC più vicino in assoluto
try:
    df_sincronizzato = pd.merge_asof(
        df_video, 
        df_sensore, 
        on='Timestamp_PC', 
        direction='nearest'
    )
except Exception as e:
    print(f"Errore durante la fusione dei dati: {e}")
    sys.exit()

# --- 4. SALVATAGGIO ---
output_file = 'dati_allineati_finali.csv'
df_sincronizzato.to_csv(output_file, index=False)

print("Allineamento completato con successo!")
print(f"È stato generato il file definitivo: {output_file}")
