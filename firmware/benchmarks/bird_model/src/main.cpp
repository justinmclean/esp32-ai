// Times the bird model: one 3 s window (64 x 298 log-mel, int8) through ESP-DL, as the app
// will run it every 1.5 s. Input is random: the time does not depend on the values.
#include <M5Unified.h>
#include "esp_timer.h"
#include "dl_model_base.hpp"

extern const uint8_t model_start[] asm("_binary_model_bird_espdl_start");
static dl::Model *model;
static dl::TensorBase *in, *out;

static float timed(dl::runtime_mode_t mode, int n) {
  int8_t *q = (int8_t *)in->get_element_ptr();
  int64_t total = 0;
  for (int k = 0; k < n; k++) {
    for (int i = 0; i < in->get_size(); i++) q[i] = (int8_t)(esp_random() & 0xff) / 4;
    int64_t t0 = esp_timer_get_time();
    model->run(mode);
    total += esp_timer_get_time() - t0;
  }
  return total / 1000.0f / n;
}

static void bench() {
  Serial.printf("free internal %u, psram %u; first run...\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  Serial.flush();
  int64_t t0 = esp_timer_get_time();
  model->run(dl::RUNTIME_MODE_SINGLE_CORE);   // first run warms the cache
  Serial.printf("first run done, %.2f ms\n", (esp_timer_get_time() - t0) / 1000.0f);
  Serial.flush();
  float one = timed(dl::RUNTIME_MODE_SINGLE_CORE, 20);   // one core: the app keeps the other for mic, screen and SD
  Serial.printf("TIME %.2f ms (one core, mean of 20)\n", one);
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setCursor(0, 0);
  M5.Display.printf("Bird model\n%.1f ms\n", one);
}

static void profile() {
  auto info = model->get_module_info();
  uint32_t total = 0;
  Serial.println("PROFILE");
  for (auto &kv : info) {
    Serial.printf("%s\t%s\t%u\n", kv.first.c_str(), kv.second.type.c_str(), (unsigned)kv.second.latency);
    total += kv.second.latency;
  }
  Serial.printf("TOTAL\t%u\nEND\n", (unsigned)total);
  model->profile_memory();
}

void setup() {
  M5.begin();
  Serial.begin(115200);
  M5.Display.setTextSize(2);
  M5.Display.println("Loading...");
  delay(3000);   // time for the USB serial port to reconnect before anything is printed
  Serial.println("loading model");
  model = new dl::Model((const char *)model_start, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 100 * 1024);
  in = model->get_inputs().begin()->second;
  out = model->get_outputs().begin()->second;
  Serial.printf("input %d values, output %d values\n", (int)in->get_size(), (int)out->get_size());
  bench();
}

void loop() {
  while (Serial.available()) {
    int c = Serial.read();
    if (c == 'r') bench();
    if (c == 'p') profile();
  }
  delay(10);
}
