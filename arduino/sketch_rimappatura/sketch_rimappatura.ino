#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WiFiManager.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <MPU6050_light.h>

// ===== CONFIGURAZIONE RETE (NO IP FISSO) =====
const int udpPort = 4210;
IPAddress pcIP(0, 0, 0, 0); 
WiFiUDP udp;

const char* DISCOVERY_MSG = "SEARCH_SERVER";
const char* SERVER_ACK = "HERE_I_AM";
bool wifiConnected = false;

// ===== HARDWARE =====
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
MPU6050 mpu(Wire);

#define BTN_PIN 4
#define DEBOUNCE_MS 50

// ===== VARIABILI DI STATO E TEMPO =====
bool acquiring = false;
unsigned long acqStartTime = 0;
bool lastBtnState = HIGH;
unsigned long lastDebounceTime = 0;
unsigned long lastUpdate = 0;
#define UPDATE_INTERVAL_MS 40

float myPitch = 0, myRoll = 0, myYaw = 0;
float offsetPitch = 0, offsetRoll = 0, offsetYaw = 0;
unsigned long lastFilterTime = 0; 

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

// --- WIFIMANAGER (HOTSPOT SETUP) ---
void connectWiFi() {
  Serial.println(F("\n--- AVVIO WIFIMANAGER ---"));
  displayMsg("Connetti a WiFi:", "Setup-IMU");
  
  WiFiManager wm;
  // wm.resetSettings(); // Decommenta e carica se vuoi forzare l'ESP32 a dimenticare la rete
  bool res = wm.autoConnect("Setup-IMU");

  if (res) {
    wifiConnected = true;
    Serial.println(F("\n[OK] WiFi Connesso!"));
    Serial.print(F("IP ESP32: ")); Serial.println(WiFi.localIP());
    udp.begin(udpPort);
    displayMsg("WiFi OK!", WiFi.localIP().toString().c_str());
  } else {
    wifiConnected = false;
    Serial.println(F("\n[ERRORE] WiFi Fallito."));
    displayMsg("WiFi FALLITO", "Procedo Offline");
  }
  delay(2000);
}

// --- RICERCA PC SULLA RETE (UDP BROADCAST) ---
bool findServer() {
  displayMsg("RICERCA PC...", "Attendi 3s");
  Serial.println(F("\n--- Ricerca PC sulla rete ---"));
  
  while(udp.parsePacket()) udp.flush(); // Pulisce il buffer

  // Invia a tutti sulla rete (255.255.255.255)
  udp.beginPacket(IPAddress(255, 255, 255, 255), udpPort);
  udp.print(DISCOVERY_MSG);
  udp.endPacket();

  unsigned long startWait = millis();
  while (millis() - startWait < 3000) {
    int packetSize = udp.parsePacket();
    if (packetSize) {
      char reply[32];
      int len = udp.read(reply, 31);
      reply[len] = 0;

      if (String(reply) == SERVER_ACK) {
        pcIP = udp.remoteIP(); // Salva l'IP del PC
        Serial.print(F("[OK] PC Trovato! IP: ")); Serial.println(pcIP);
        return true;
      }
    }
    delay(10);
  }
  Serial.println(F("[ERRORE] PC non trovato."));
  return false;
}

void setup() {
  Serial.begin(115200);
  
  // FONDAMENTALE PER NANO ESP32: Aspetta l'apertura del Monitor Seriale
  while (!Serial) { delay(10); } 
  delay(500);
  Serial.println(F("\n--- AVVIO SISTEMA ---"));

  // 1. Inizializzazione Pin I2C proprietari del Nano ESP32
  Wire.begin(A5, A4); 
  pinMode(BTN_PIN, INPUT_PULLUP);

  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println(F("AVVISO: Display non trovato a 0x3C. Proseguo..."));
  }
  display.clearDisplay();
  display.display();

  // 2. Inizializzazione Sensore (PRIMA DI ACCENDERE IL WIFI)
  byte status = mpu.begin();
  if (status != 0) {
    Serial.print(F("ERRORE MPU6050: ")); Serial.println(status);
    displayMsg("ERRORE MPU", "Controlla cavi");
    while (1) { delay(10); } 
  }

  // 3. Connessione Rete
  connectWiFi();

  // 4. Riscaldamento e Calibrazione Sensore
  Serial.println(F("Attendere stabilizzazione sensore (3s)..."));
  displayMsg("Riscaldamento...", "Attendi 3 sec");
  delay(3000);

  Serial.println(F("Calibrazione Giroscopio... Tieni fermo!"));
  displayMsg("Calibrazione...", "Tieni fermo!");
  mpu.calcGyroOffsets();

  // Prima lettura per settare gli angoli iniziali
  mpu.update();
  float init_ax = mpu.getAccZ();    
  float init_ay = mpu.getAccY();    
  float init_az = -mpu.getAccX();   

  myPitch = atan2(-init_ax, sqrt(init_ay * init_ay + init_az * init_az)) * 180.0 / PI;
  myRoll  = atan2(init_ay, init_az) * 180.0 / PI;
  myYaw   = 0;
  
  offsetPitch = myPitch;
  offsetRoll  = myRoll;
  offsetYaw   = myYaw;
  
  lastFilterTime = micros();

  Serial.println(F("SISTEMA PRONTO. Premi il pulsante per acquisire."));
  displayMsg("PRONTO!", "Premi per START");
}

void loop() {
  mpu.update();

  unsigned long now = micros();
  float dt = (now - lastFilterTime) / 1000000.0;
  lastFilterTime = now;

  float ax = mpu.getAccX();
  float ay = mpu.getAccY();
  float az = mpu.getAccZ();
  float gx = mpu.getGyroX();
  float gy = mpu.getGyroY();
  float gz = mpu.getGyroZ();

  // Rimappatura assi
  float virt_ax = az;
  float virt_ay = ay;
  float virt_az = -ax;
  float virt_gx = gz;
  float virt_gy = gy;
  float virt_gz = -gx;

  float accPitch = atan2(-virt_ax, sqrt(virt_ay * virt_ay + virt_az * virt_az)) * 180.0 / PI;
  float accRoll  = atan2(virt_ay, virt_az) * 180.0 / PI;

  // Filtro complementare
  myPitch = 0.98 * (myPitch + virt_gy * dt) + 0.02 * accPitch;
  myRoll  = 0.98 * (myRoll  + virt_gx * dt) + 0.02 * accRoll;
  myYaw   = myYaw + virt_gz * dt;

  // Gestione Pulsante
  if (buttonPressed()) {
    if (!acquiring) {
      if (wifiConnected) {
        if (findServer()) { // Cerca il PC
          acquiring = true;
          acqStartTime = millis();
          
          offsetPitch = myPitch;
          offsetRoll  = myRoll;
          myYaw = 0;
          offsetYaw = 0;

          Serial.println(F("START: Tempo_ms,Pitch,Roll,Yaw,Ax,Ay,Az"));
          displayMsg("ACQUISIZIONE", pcIP.toString().c_str());
          
          // Invia il marker di inizio al PC
          udp.beginPacket(pcIP, udpPort);
          udp.print("MARKER_START");
          udp.endPacket();
        } else {
           displayMsg("ERRORE PC", "Nessuna Risp.");
           Serial.println(F("PC non trovato, acquisizione annullata."));
        }
      } else {
        displayMsg("ERRORE WIFI", "Non connesso");
      }
    } else {
      acquiring = false;
      Serial.println(F("STOP: Fine dati."));
      displayMsg("STOP", "Premi per nuovo");
      
      // Invia il marker di fine al PC
      if (wifiConnected && pcIP[0] != 0) {
        udp.beginPacket(pcIP, udpPort);
        udp.print("MARKER_STOP");
        udp.endPacket();
      }
    }
    delay(400); 
  }

  // Invio Dati
  if (acquiring && (millis() - lastUpdate > UPDATE_INTERVAL_MS)) {
    lastUpdate = millis();
    unsigned long t = millis() - acqStartTime;
    
    float P = myPitch - offsetPitch;
    float R = myRoll  - offsetRoll;
    float Y = myYaw   - offsetYaw;

    // Crea la stringa CSV
    String dataRow = String(t) + "," + String(P,2) + "," + String(R,2) + "," + 
                     String(Y,2) + "," + String(ax,4) + "," + 
                     String(ay,4) + "," + String(az,4);

    Serial.println(dataRow);

    if (wifiConnected && pcIP[0] != 0) {
      udp.beginPacket(pcIP, udpPort);
      udp.print(dataRow);
      udp.endPacket();
    }

    // Aggiornamento Display OLED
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