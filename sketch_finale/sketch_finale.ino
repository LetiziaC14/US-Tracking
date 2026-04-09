#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <MPU6050_light.h>

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64

// Il display è collegato ai pin A5 (SDA) e A4 (SCL)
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
float offsetAx = 0, offsetAy = 0, offsetAz = 0;

bool buttonPressed() {
  bool reading = digitalRead(BTN_PIN);
  if (reading != lastBtnState) {
    lastDebounceTime = millis();
    lastBtnState = reading;
  }
  if ((millis() - lastDebounceTime) > DEBOUNCE_MS) {
    if (reading == LOW) {
      return true;
    }
  }
  return false;
}

void displayMsg(const char* line1, const char* line2 = nullptr) {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 20);
  display.println(line1);
  if (line2) display.println(line2);
  display.display();
}

void setup() {
  Serial.begin(115200);
  
  // MODIFICA FONDAMENTALE PER I TUOI COLLEGAMENTI SU NANO ESP32:
  // Parametri: Wire.begin(SDA, SCL);
  // Dato che hai invertito i cavi, forziamo A5 come SDA e A4 come SCL
  Wire.begin(A5, A4); 

  pinMode(BTN_PIN, INPUT_PULLUP);

  // Proviamo l'indirizzo standard 0x3C, se fallisce proviamo 0x3D
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3D)) {
      Serial.println(F("ERRORE: Display non trovato. Controlla alimentazione e pin A4/A5!"));
      for (;;); 
    }
  }
  
  display.clearDisplay();
  displayMsg("Avvio...");

  byte status = mpu.begin();
  if (status != 0) {
    delay(500);
    status = mpu.begin();
  }
  
  if (status != 0) {
    Serial.print(F("ERRORE MPU6050, codice: "));
    Serial.println(status);
    displayMsg("Errore MPU!", "Controlla cavi");
    while (1);
  }

  displayMsg("Calibrazione...", "Tieni fermo!");
  Serial.println(F("Calibrazione in corso..."));
  mpu.calcGyroOffsets();

  mpu.update();
  offsetPitch = mpu.getAngleX();
  offsetRoll  = mpu.getAngleY();
  offsetYaw   = mpu.getAngleZ();
  offsetAx    = mpu.getAccX();
  offsetAy    = mpu.getAccY();
  offsetAz    = mpu.getAccZ();

  displayMsg("Pronto!", "Premi per START");
  Serial.println(F("Sistema pronto."));
}

void loop() {
  mpu.update();

  if (buttonPressed()) {
    if (!acquiring) {
      acquiring = true;
      acqStartTime = millis();
      displayMsg("Acquisizione", "in corso...");
      Serial.println(F("Tempo_ms,Pitch_deg,Roll_deg,Yaw_deg,Ax_g,Ay_g,Az_g"));
    } else {
      acquiring = false;
      Serial.println(F("Fine acquisizione."));
      displayMsg("STOP!", "Premi per nuovo");
    }
    delay(200); // Piccolo delay per evitare letture multiple del tasto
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

    // Output Seriale (CSV)
    Serial.print(t);      Serial.print(F(","));
    Serial.print(P, 2);   Serial.print(F(","));
    Serial.print(R, 2);   Serial.print(F(","));
    Serial.print(Yaw, 2); Serial.print(F(","));
    Serial.print(Ax, 4);  Serial.print(F(","));
    Serial.print(Ay, 4);  Serial.print(F(","));
    Serial.println(Az, 4);

    // Aggiornamento Display
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.print(F("T: ")); display.print(t / 1000.0, 1); display.print(F("s [REC]"));
    display.drawLine(0, 10, 127, 10, SSD1306_WHITE);

    display.setCursor(0, 15);
    display.print(F("P:")); display.print(P, 1);
    display.setCursor(65, 15);
    display.print(F("R:")); display.print(R, 1);

    display.setCursor(0, 30);
    display.print(F("Ax:")); display.print(Ax, 2);
    display.setCursor(65, 30);
    display.print(F("Ay:")); display.print(Ay, 2);
    display.setCursor(0, 45);
    display.print(F("Az:")); display.print(Az, 2);

    display.display();
  }
}