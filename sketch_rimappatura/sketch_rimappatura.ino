#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <MPU6050_light.h>

// ===== CONFIGURAZIONE WIFI E UDP =====
const char* ssid = "Xiaomi_11";
const char* password = "00000000";
const char* pcIP = "10.69.111.117"; // <--- METTI QUI L'IP DEL TUO PC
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
#define UPDATE_INTERVAL_MS 40

// --- VARIABILI PER CALCOLO ANGOLI RIMAPPATI ---
float myPitch = 0, myRoll = 0, myYaw = 0;
float offsetPitch = 0, offsetRoll = 0, offsetYaw = 0;
unsigned long lastFilterTime = 0; // ORA USATO CON MICROS()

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

  // Inizializzazione I2C
  Wire.begin(A5, A4); 
  pinMode(BTN_PIN, INPUT_PULLUP);

  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println(F("AVVISO: Display non trovato a 0x3C. Proseguo..."));
  }
  display.clearDisplay();
  display.display();

  connectWiFi();

  byte status = mpu.begin();
  if (status != 0) {
    Serial.print(F("ERRORE MPU6050: ")); Serial.println(status);
    displayMsg("ERRORE MPU", "Controlla cavi");
    while (1); 
  }

  // --- MIGLIORIA 1: WARM-UP TERMICO ---
  Serial.println(F("Attendere stabilizzazione sensore (3s)..."));
  displayMsg("Riscaldamento...", "Attendi 3 sec");
  delay(3000); // Lascia che il sensore si stabilizzi elettricamente e termicamente

  Serial.println(F("Calibrazione Giroscopio... Tieni fermo!"));
  displayMsg("Calibrazione...", "Tieni fermo!");
  mpu.calcGyroOffsets(); // Esegue la calibrazione statica standard

  // --- INIZIALIZZAZIONE ANGOLI RIMAPPATI ---
  mpu.update();
  float init_ax = mpu.getAccZ();    // virt_ax
  float init_ay = mpu.getAccY();    // virt_ay
  float init_az = -mpu.getAccX();   // virt_az

  myPitch = atan2(-init_ax, sqrt(init_ay * init_ay + init_az * init_az)) * 180.0 / PI;
  myRoll  = atan2(init_ay, init_az) * 180.0 / PI;
  myYaw   = 0;
  
  offsetPitch = myPitch;
  offsetRoll  = myRoll;
  offsetYaw   = myYaw;
  
  lastFilterTime = micros(); // <-- MIGLIORIA 2: INIZIALIZZA IN MICROSECONDI

  Serial.println(F("SISTEMA PRONTO. Premi il pulsante per acquisire."));
  displayMsg("PRONTO!", "Premi per START");
}

void loop() {
  mpu.update();

  // --- MIGLIORIA 2: INTEGRAZIONE AD ALTA PRECISIONE ---
  unsigned long now = micros(); // Uso i microsecondi invece dei millisecondi
  float dt = (now - lastFilterTime) / 1000000.0; // Converto in secondi mantenendo altissima precisione decimale
  lastFilterTime = now;

  // 1. Estrazione dati (questi sono già parzialmente compensati da calcGyroOffsets)
  float ax = mpu.getAccX();
  float ay = mpu.getAccY();
  float az = mpu.getAccZ();
  float gx = mpu.getGyroX();
  float gy = mpu.getGyroY();
  float gz = mpu.getGyroZ();

  // 2. Rimappatura software
  float virt_ax = az;
  float virt_ay = ay;
  float virt_az = -ax;
  float virt_gx = gz;
  float virt_gy = gy;
  float virt_gz = -gx;

  // 3. Calcolo angoli dall'accelerometro
  float accPitch = atan2(-virt_ax, sqrt(virt_ay * virt_ay + virt_az * virt_az)) * 180.0 / PI;
  float accRoll  = atan2(virt_ay, virt_az) * 180.0 / PI;

  // 4. Fusione sensori (Filtro Complementare)
  myPitch = 0.98 * (myPitch + virt_gy * dt) + 0.02 * accPitch;
  myRoll  = 0.98 * (myRoll  + virt_gx * dt) + 0.02 * accRoll;
  myYaw   = myYaw + virt_gz * dt; // La precisione di dt qui riduce enormemente la deriva fittizia

  // --- GESTIONE PULSANTE E TRASMISSIONE ---
  if (buttonPressed()) {
    if (!acquiring) {
      acquiring = true;
      acqStartTime = millis();
      
      offsetPitch = myPitch;
      offsetRoll  = myRoll;
      myYaw = 0;
      offsetYaw = 0;

      Serial.println(F("START: Tempo_ms,Pitch,Roll,Yaw,Ax,Ay,Az"));
      displayMsg("ACQUISIZIONE", "In corso...");
      
      if (wifiConnected) {
        udp.beginPacket(pcIP, udpPort);
        udp.print("MARKER_START");
        udp.endPacket();
      }
    } else {
      acquiring = false;
      Serial.println(F("STOP: Fine dati."));
      displayMsg("STOP", "Premi per nuovo");
      
      if (wifiConnected) {
        udp.beginPacket(pcIP, udpPort);
        udp.print("MARKER_STOP");
        udp.endPacket();
      }
    }
    delay(400); 
  }

  // --- INVIO DATI ---
  if (acquiring && (millis() - lastUpdate > UPDATE_INTERVAL_MS)) {
    lastUpdate = millis();

    unsigned long t = millis() - acqStartTime;
    
    float P = myPitch - offsetPitch;
    float R = myRoll  - offsetRoll;
    float Y = myYaw   - offsetYaw;

    String dataRow = String(t) + "," + String(P,2) + "," + String(R,2) + "," + 
                     String(Y,2) + "," + String(ax,4) + "," + 
                     String(ay,4) + "," + String(az,4);

    Serial.println(dataRow);

    if (wifiConnected) {
      udp.beginPacket(pcIP, udpPort);
      udp.print(dataRow);
      udp.endPacket();
    }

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