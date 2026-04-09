#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <MPU6050_light.h>

// ===== CONFIGURAZIONE WIFI E UDP =====
const char* ssid = "Xiaomi_11";
const char* password = "00000000";
const char* pcIP = "10.69.111.117"; // <--- METTI QUI L'IP DEL TUO PC (es. 192.168.1.15)
const int udpPort = 4210;

WiFiUDP udp;

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
MPU6050 mpu(Wire);

#define BTN_PIN 4
#define DEBOUNCE_MS 50

bool acquiring = false;
unsigned long acqStartTime = 0;
bool lastBtnState = HIGH;
unsigned long lastDebounceTime = 0;
unsigned long lastUpdate = 0;
#define UPDATE_INTERVAL_MS 150

float offsetPitch = 0, offsetRoll = 0, offsetYaw = 0;
bool wifiConnected = false;

// --- GESTIONE PULSANTE ---
bool buttonPressed() {
  bool reading = digitalRead(BTN_PIN);
  if (reading != lastBtnState) {
    lastDebounceTime = millis();
    lastBtnState = reading;
  }
  if ((millis() - lastDebounceTime) > DEBOUNCE_MS) {
    if (reading == LOW) return true;
  }
  return false;
}

// --- GESTIONE DISPLAY ---
void displayMsg(const char* line1, const char* line2 = nullptr) {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 10);
  display.println(line1);
  if (line2) display.println(line2);
  display.display();
}

// --- CONNESSIONE WIFI ---
void connectWiFi() {
  Serial.println("\n--- TENTATIVO CONNESSIONE WIFI ---");
  WiFi.disconnect(true);
  delay(1000);
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    wifiConnected = true;
    Serial.println("\n[OK] WiFi Connesso!");
    Serial.print("IP ESP32: "); Serial.println(WiFi.localIP());
    udp.begin(udpPort);
    displayMsg("WiFi OK!", WiFi.localIP().toString().c_str());
  } else {
    wifiConnected = false;
    Serial.print("\n[ERRORE] WiFi Fallito. Stato: "); Serial.println(WiFi.status());
    displayMsg("WiFi FALLITO", "Procedo Offline");
  }
  delay(2000);
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println(F("\n--- AVVIO SISTEMA ---"));

  // Inizializzazione I2C su pin standard ESP32 (SDA=21, SCL=22)
  Wire.begin(A5, A4); 
  pinMode(BTN_PIN, INPUT_PULLUP);

  // Inizializzazione Display (senza bloccare il codice)
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println(F("AVVISO: Display non trovato a 0x3C. Proseguo..."));
  }
  display.clearDisplay();
  display.display();

  // Connessione WiFi
  connectWiFi();

  // Inizializzazione MPU6050
  byte status = mpu.begin();
  if (status != 0) {
    Serial.print(F("ERRORE MPU6050: ")); Serial.println(status);
    displayMsg("ERRORE MPU", "Controlla cavi");
    while (1); 
  }

  Serial.println(F("Calibrazione... Tieni fermo!"));
  displayMsg("Calibrazione...", "Tieni fermo!");
  mpu.calcGyroOffsets();

  // Calcolo offset iniziali
  mpu.update();
  offsetPitch = mpu.getAngleX();
  offsetRoll  = mpu.getAngleY();
  offsetYaw   = mpu.getAngleZ();

  Serial.println(F("SISTEMA PRONTO. Premi il pulsante per acquisire."));
  displayMsg("PRONTO!", "Premi per START");
}

void loop() {
  mpu.update();

if (buttonPressed()) {
    if (!acquiring) {
      acquiring = true;
      acqStartTime = millis();
      Serial.println(F("START: Tempo_ms,Pitch,Roll,Yaw,Ax,Ay,Az"));
      displayMsg("ACQUISIZIONE", "In corso...");
      
      // ---> INIZIO CODICE AGGIUNTO PER IL TRIGGER PYTHON <---
      if (wifiConnected) {
        udp.beginPacket(pcIP, udpPort);
        udp.print("MARKER_START");
        udp.endPacket();
      }
      // ---> FINE CODICE AGGIUNTO <---

    } else {
      acquiring = false;
      Serial.println(F("STOP: Fine dati."));
      displayMsg("STOP", "Premi per nuovo");
      
      // ---> INIZIO CODICE AGGIUNTO PER LO STOP PYTHON <---
      if (wifiConnected) {
        udp.beginPacket(pcIP, udpPort);
        udp.print("MARKER_STOP");
        udp.endPacket();
      }
    }
    delay(400); 
  }

  if (acquiring && (millis() - lastUpdate > UPDATE_INTERVAL_MS)) {
    lastUpdate = millis();

    unsigned long t = millis() - acqStartTime;
    float P   = mpu.getAngleX() - offsetPitch;
    float R   = mpu.getAngleY() - offsetRoll;
    float Yaw = mpu.getAngleZ() - offsetYaw;
    float Ax  = mpu.getAccX();
    float Ay  = mpu.getAccY();
    float Az  = mpu.getAccZ();

    // Creazione stringa CSV
    String dataRow = String(t) + "," + String(P,2) + "," + String(R,2) + "," + 
                     String(Yaw,2) + "," + String(Ax,4) + "," + 
                     String(Ay,4) + "," + String(Az,4);

    // Output Seriale
    Serial.println(dataRow);

    // Invio WiFi (UDP) verso il PC
    if (wifiConnected) {
      udp.beginPacket(pcIP, udpPort);
      udp.print(dataRow);
      udp.endPacket();
    }

    // Aggiornamento Display (opzionale se collegato)
    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("T: "); display.print(t / 1000.0, 1);
    display.setCursor(0, 15);
    display.print("P:"); display.print(P, 1);
    display.setCursor(65, 15);
    display.print("R:"); display.print(R, 1);
    display.display();
  }
}