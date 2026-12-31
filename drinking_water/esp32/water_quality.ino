// ESP32 + pH (PH-4502C), TDS analog, turbidity analog, DS18B20.
// Library: OneWire, DallasTemperature. KALIBRASI DULU: konstanta di bawah hanya nilai awal.
#include <WiFi.h>
#include <HTTPClient.h>
#include <OneWire.h>
#include <DallasTemperature.h>

const char* SSID = "ISI_SSID";
const char* PASS = "ISI_PASSWORD";
const char* URL  = "http://IP_LAPTOP:8000/predict";

const int PIN_PH = 34, PIN_TDS = 35, PIN_TURB = 32, PIN_TEMP = 4;   // ADC1 (aman saat WiFi aktif)
const float PH_SLOPE = -5.70, PH_OFFSET = 21.34;   // kalibrasi dengan buffer pH 4 dan 7
const float TURB_V_CLEAR = 2.50, TURB_NTU_PER_V = 400.0;  // kalibrasi dengan standar NTU

OneWire oneWire(PIN_TEMP);
DallasTemperature ds(&oneWire);

float volt(int pin) {               // rata-rata 30 sampel
  uint32_t s = 0;
  for (int i = 0; i < 30; i++) { s += analogReadMilliVolts(pin); delay(10); }
  return s / 30.0 / 1000.0;
}

void setup() {
  Serial.begin(115200);
  ds.begin();
  WiFi.begin(SSID, PASS);
  while (WiFi.status() != WL_CONNECTED) delay(500);
}

void loop() {
  ds.requestTemperatures();
  float t = ds.getTempCByIndex(0);
  if (t == DEVICE_DISCONNECTED_C) { Serial.println("DS18B20 lepas"); delay(5000); return; }

  float ph = PH_SLOPE * volt(PIN_PH) + PH_OFFSET;
  float v  = volt(PIN_TDS) / (1.0 + 0.02 * (t - 25.0));     // kompensasi suhu
  float tds = (133.42*v*v*v - 255.86*v*v + 857.39*v) * 0.5;
  float ntu = max(0.0f, (TURB_V_CLEAR - volt(PIN_TURB)) * TURB_NTU_PER_V);

  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(URL);
    http.addHeader("Content-Type", "application/json");
    char body[128];
    snprintf(body, sizeof(body), "{\"ph\":%.2f,\"turbidity\":%.2f,\"tds\":%.1f,\"temp\":%.2f}", ph, ntu, tds, t);
    int code = http.POST(body);
    Serial.printf("%s -> %d %s\n", body, code, http.getString().c_str());
    http.end();
  }
  delay(10000);
}
