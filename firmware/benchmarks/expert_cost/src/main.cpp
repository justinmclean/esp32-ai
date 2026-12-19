// What each added expert costs per window on the CoreS3 (see platformio.ini).
// The backbone's output is 176 numbers; an expert turns them into its bird's score.
#include <M5Unified.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "dl_model_base.hpp"

extern const uint8_t expert_start[] asm("_binary_model_expert_espdl_start");
constexpr int D = 176, MAXN = 1000, REPS = 20;
static int8_t emb[D];                 // stands in for the backbone's 8-bit output
static const int emb_exp = -4;        // its scale: value = q * 2^emb_exp
static float out_f[MAXN];

struct DlExpert { dl::Model *m; dl::TensorBase *in, *out; };
static DlExpert dlx[MAXN];
static int n_dl = 0;
static float *wf;                     // plain C, float: MAXN x D weights
static float bf[MAXN];
static int8_t *wq;                    // plain C, 8-bit: MAXN x D weights, one scale each
static float wq_scale[MAXN];

static float time_dl(int n) {         // as the app's classify(): rescale into each expert, run, softmax
  int64_t t0 = esp_timer_get_time();
  for (int r = 0; r < REPS; r++)
    for (int k = 0; k < n; k++) {
      DlExpert &e = dlx[k];
      int8_t *dst = (int8_t *)e.in->get_element_ptr();
      float s = ldexpf(1.0f, emb_exp - e.in->get_exponent());
      for (int i = 0; i < D; i++) {
        int v = (int)lrintf(emb[i] * s);
        dst[i] = v < -128 ? -128 : v > 127 ? 127 : v;
      }
      e.m->run(dl::RUNTIME_MODE_SINGLE_CORE);
      const int8_t *o = (const int8_t *)e.out->get_element_ptr();
      float so = ldexpf(1.0f, e.out->get_exponent()), a = o[0] * so, b = o[e.out->get_size() - 1] * so;
      out_f[k] = 1.0f / (1.0f + expf(b - a));
    }
  return (esp_timer_get_time() - t0) / 1000.0f / REPS;
}

static float time_float(int n) {      // one table: the 176 numbers to float once, a dot product per expert
  int64_t t0 = esp_timer_get_time();
  static float x[D];
  for (int r = 0; r < REPS; r++) {
    float s = ldexpf(1.0f, emb_exp);
    for (int i = 0; i < D; i++) x[i] = emb[i] * s;
    for (int k = 0; k < n; k++) {
      const float *w = wf + k * D;
      float acc = bf[k];
      for (int i = 0; i < D; i++) acc += w[i] * x[i];
      out_f[k] = 1.0f / (1.0f + expf(-acc));
    }
  }
  return (esp_timer_get_time() - t0) / 1000.0f / REPS;
}

static float time_int8(int n) {       // the same in 8-bit: integer dot product, one scale per expert
  int64_t t0 = esp_timer_get_time();
  for (int r = 0; r < REPS; r++)
    for (int k = 0; k < n; k++) {
      const int8_t *w = wq + k * D;
      int32_t acc = 0;
      for (int i = 0; i < D; i++) acc += w[i] * emb[i];
      out_f[k] = 1.0f / (1.0f + expf(-(acc * wq_scale[k] + bf[k])));
    }
  return (esp_timer_get_time() - t0) / 1000.0f / REPS;
}

void setup() {
  M5.begin();
  Serial.begin(115200);
  delay(3000);   // time for the USB serial port to reconnect
  Serial.println("expert_cost: loading");
  for (int i = 0; i < D; i++) emb[i] = (int8_t)((i * 37) % 200 - 100);
  wf = (float *)heap_caps_malloc(MAXN * D * 4, MALLOC_CAP_SPIRAM);
  wq = (int8_t *)heap_caps_malloc(MAXN * D, MALLOC_CAP_SPIRAM);
  for (int k = 0; k < MAXN; k++) {
    bf[k] = 0.01f * k, wq_scale[k] = 1e-4f;
    for (int i = 0; i < D; i++) wf[k * D + i] = ((k + i) % 13 - 6) * 0.01f, wq[k * D + i] = (int8_t)((k * 7 + i) % 255 - 127);
  }
  size_t before = heap_caps_get_free_size(MALLOC_CAP_8BIT);
  for (n_dl = 0; n_dl < MAXN; n_dl++) {
    if (heap_caps_get_free_size(MALLOC_CAP_8BIT) < 300 * 1024) break;   // stop before memory runs out
    dl::Model *m = new dl::Model((const char *)expert_start, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    dlx[n_dl] = {m, m->get_inputs().begin()->second, m->get_outputs().begin()->second};
  }
  Serial.printf("loaded %d ESP-DL experts: %u bytes of memory each\n", n_dl,
                (unsigned)((before - heap_caps_get_free_size(MALLOC_CAP_8BIT)) / n_dl));
}

void loop() {
  Serial.println("RESULT experts  esp-dl_ms  plain_float_ms  plain_int8_ms   (per window, mean of 20)");
  for (int n : {1, 10, 100, 300, 1000}) {
    if (n > n_dl) { Serial.printf("RESULT %4d  (only %d ESP-DL experts fitted)\n", n, n_dl); continue; }
    Serial.printf("RESULT %4d  %8.3f  %8.3f  %8.3f\n", n, time_dl(n), time_float(n), time_int8(n));
  }
  Serial.println("DONE");
  delay(10000);
}
