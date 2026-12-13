// Is each TinyMoE matvec bound by compute or by reading its weights? Times the vector
// kernels of runtime/moe_s3.h on the same weights in internal SRAM, PSRAM and flash
// (memory-mapped, as TinyMoE keeps its head and pinned experts), and the raw read speed of
// each. Prints one line per measurement, then "done".
#include <Arduino.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_async_memcpy.h"
#include "esp_cache.h"
#include "moe.h"
#include "moe_s3.h"

struct Shape { const char *name; int bits, rows, cols; };
// TinyMoE's experts (3-bit, D 384, F 768) and a slice of its 4-bit output head (32000 x 384).
static const Shape SHAPES[] = {
  {"q3 expert w1 768x384", 3, 768, 384},
  {"q3 expert w2 384x768", 3, 384, 768},
  {"q4 head 256x384", 4, 256, 384},
};
static const int REPS = 7;

static size_t codeBytes(const Shape &s) { return (size_t)s.rows * s.cols * s.bits / 8; }
static size_t allBytes(const Shape &s) { return codeBytes(s) + (size_t)s.rows * s.cols / 32 * 2; }

static uint8_t *evict;                         // read between runs so nothing starts cached
static void flushCache() {
  volatile uint32_t sink = 0;
  for (int i = 0; i < 131072; i += 32) sink += evict[i];
}

static float x[MOE_S3_MAX_COLS], y[2048];

// Median of REPS runs, in microseconds.
template <typename F> static int64_t timeIt(F f) {
  int64_t t[REPS];
  for (int r = 0; r < REPS; r++) {
    flushCache();
    int64_t t0 = esp_timer_get_time();
    f();
    t[r] = esp_timer_get_time() - t0;
  }
  for (int i = 1; i < REPS; i++)
    for (int j = i; j > 0 && t[j] < t[j - 1]; j--) { int64_t s = t[j]; t[j] = t[j - 1]; t[j - 1] = s; }
  return t[REPS / 2];
}

static int64_t readUs(const uint8_t *p, size_t n) {
  return timeIt([&] {
    volatile uint32_t sink = 0;
    const uint32_t *w = (const uint32_t *)p;
    uint32_t s = 0;
    for (size_t i = 0; i < n / 4; i++) s += w[i];
    sink = s;
  });
}

static int64_t dotUs(const Shape &s, const uint8_t *w) {
  return timeIt([&] {
    if (s.bits == 3) moe_s3_dots3(w, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 128);
    else moe_s3_dots4(w, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 32);
    for (int r0 = MOE_S3_BLOCK; r0 < s.rows; r0 += MOE_S3_BLOCK) {
      const uint8_t *wr = w + (size_t)r0 * s.cols * s.bits / 8;
      if (s.bits == 3) moe_s3_dots3(wr, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 128);
      else moe_s3_dots4(wr, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 32);
    }
  });
}

static int64_t matvecUs(const Shape &s, const uint8_t *w) {
  return timeIt([&] {
    if (s.bits == 3) moe_s3_matvec3(w, s.rows, s.cols, x, y);
    else moe_s3_matvec4(w, s.rows, s.cols, x, y);
  });
}

// Random codes; every scale fp16 1.0, so no scale takes moe_s3_f16's slow path.
static void fill(uint8_t *w, const Shape &s) {
  uint32_t seed = 12345;
  for (size_t i = 0; i < codeBytes(s); i++) { seed = seed * 1664525u + 1013904223u; w[i] = seed >> 24; }
  for (size_t i = codeBytes(s); i < allBytes(s); i += 2) { w[i] = 0x00; w[i + 1] = 0x3C; }
}

static void line(const char *what, const char *where, int64_t us, size_t bytes) {
  Serial.printf("%-22s %-6s %8lld us  %6.2f MB/s of weights\n", what, where, (long long)us,
                bytes / (double)us);
}

static void runShapes(const uint8_t *flash) {
  for (const Shape &s : SHAPES) {
    size_t n = allBytes(s);
    uint8_t *sram = (uint8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint8_t *psram = (uint8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM);
    Serial.printf("\n%s: %u bytes (%u of codes)\n", s.name, (unsigned)n, (unsigned)codeBytes(s));
    if (psram) fill(psram, s);
    if (sram) fill(sram, s);
    if (sram) {
      line("read", "sram", readUs(sram, n), n);
      line("dot kernel", "sram", dotUs(s, sram), codeBytes(s));
      line("matvec", "sram", matvecUs(s, sram), n);
    } else Serial.println("no room in internal SRAM");
    if (psram) {
      line("read", "psram", readUs(psram, n), n);
      line("dot kernel", "psram", dotUs(s, psram), codeBytes(s));
      line("matvec", "psram", matvecUs(s, psram), n);
    }
    if (flash) {   // TinyMoE's own core.bin bytes: scales are arbitrary, so codes only
      line("read", "flash", readUs(flash, n), n);
      line("dot kernel", "flash", dotUs(s, flash), codeBytes(s));
    }
    free(sram);
    free(psram);
  }
}

// Can a DMA copy into internal SRAM hide the PSRAM reads? The 2-bit kernel on weights in
// PSRAM, against a pipeline where the DMA engine copies the next block of rows into one SRAM
// buffer while the kernel works on the other. A block of rows, copied as its codes then its
// scales, is a matrix of its own, so each block is a separate matvec call. Then: does a DMA
// copy from PSRAM slow the kernel reading flash at the same time (they share one bus)?
static async_memcpy_handle_t dma;
static volatile int dmaDone;
static bool IRAM_ATTR dmaCb(async_memcpy_handle_t, async_memcpy_event_t *, void *) {
  dmaDone = dmaDone + 1;
  return false;
}
static void dmaWait(int n) { while (dmaDone < n) {} }

static void runDma(const uint8_t *flash) {
  async_memcpy_config_t cfg = ASYNC_MEMCPY_DEFAULT_CONFIG();
  cfg.backlog = 16;
  cfg.dma_burst_size = 32;
  if (esp_async_memcpy_install(&cfg, &dma) != ESP_OK) { Serial.println("\nDMA: install failed"); return; }
  static const Shape Q2[] = {{"q2 dense w1 768x384", 2, 768, 384}, {"q2 dense w2 384x768", 2, 384, 768}};
  for (const Shape &s : Q2) {
    size_t n = allBytes(s), rowB = (size_t)s.cols * 2 / 8, rowS = (size_t)s.cols / 32 * 2;
    uint8_t *psram = (uint8_t *)heap_caps_aligned_alloc(64, n, MALLOC_CAP_SPIRAM);
    uint8_t *sram = (uint8_t *)heap_caps_aligned_alloc(64, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
    if (!psram || !sram) { Serial.println("DMA: no memory"); free(psram); free(sram); continue; }
    fill(psram, s);
    fill(sram, s);
    esp_cache_msync(psram, n, ESP_CACHE_MSYNC_FLAG_DIR_C2M);
    Serial.printf("\n%s, 2-bit: %u bytes\n", s.name, (unsigned)n);
    line("matvec", "psram", timeIt([&] { moe_s3_matvec2(psram, s.rows, s.cols, x, y); }), n);
    line("matvec", "sram", timeIt([&] { moe_s3_matvec2(sram, s.rows, s.cols, x, y); }), n);
    line("DMA copy only", "->sram", timeIt([&] {
      dmaDone = 0;
      esp_async_memcpy(dma, sram, psram, n, dmaCb, nullptr);
      dmaWait(1);
    }), n);
    static float ref[2048], got[2048];
    moe_s3_matvec2(psram, s.rows, s.cols, x, ref);
    for (int R : {32, 64, 128, 256}) {
      if (s.rows % R) continue;
      size_t cb = R * rowB, sb = R * rowS;
      uint8_t *buf[2] = {sram, sram + cb + sb};   // two blocks fit in the matrix-sized buffer
      auto issue = [&](int b, uint8_t *dst) {
        esp_async_memcpy(dma, dst, psram + (size_t)b * cb, cb, nullptr, nullptr);
        esp_async_memcpy(dma, dst + cb, psram + (size_t)s.rows * rowB + (size_t)b * sb, sb, dmaCb, nullptr);
      };
      int nb = s.rows / R;
      int64_t us = timeIt([&] {
        dmaDone = 0;
        issue(0, buf[0]);
        for (int b = 0; b < nb; b++) {
          dmaWait(b + 1);                        // block b is in buf[b & 1]
          if (b + 1 < nb) issue(b + 1, buf[(b + 1) & 1]);
          moe_s3_matvec2(buf[b & 1], R, s.cols, x, got + b * R);
        }
      });
      float diff = 0;
      for (int i = 0; i < s.rows; i++) diff = fmaxf(diff, fabsf(got[i] - ref[i]));
      char what[32];
      snprintf(what, sizeof what, "DMA pipeline %d rows", R);
      Serial.printf("%-22s %-6s %8lld us  %6.2f MB/s of weights, max diff %g\n", what, "psram",
                    (long long)us, n / (double)us, diff);
    }
    free(psram);
    free(sram);
  }
  if (!flash) return;
  // The flash read while DMA streams PSRAM into SRAM: queue enough copies to outlast it.
  Shape s = {"q2 dense w1 768x384", 2, 768, 384};
  size_t codes = codeBytes(s);
  uint8_t *src = (uint8_t *)heap_caps_aligned_alloc(64, 65536, MALLOC_CAP_SPIRAM);
  uint8_t *dst = (uint8_t *)heap_caps_aligned_alloc(64, 65536, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA);
  if (!src || !dst) { Serial.println("DMA: no memory for the bus test"); return; }
  auto flashDots = [&] {
    for (int r0 = 0; r0 < s.rows; r0 += MOE_S3_BLOCK)
      moe_s3_dots2(flash + (size_t)r0 * s.cols / 4, moe_s3_xq, moe_s3_d, MOE_S3_BLOCK, s.cols / 128);
  };
  Serial.printf("\nflash while DMA reads PSRAM (%u bytes of 2-bit codes)\n", (unsigned)codes);
  line("dot kernel", "flash", timeIt(flashDots), codes);
  line("dot kernel + DMA", "flash", timeIt([&] {
    dmaDone = 0;
    for (int i = 0; i < 12; i++) esp_async_memcpy(dma, dst, src, 65536, dmaCb, nullptr);
    flashDots();
    int64_t t = esp_timer_get_time();
    dmaWait(12);
    if (esp_timer_get_time() - t < 50) Serial.println("  (DMA finished before the kernel: queue more)");
  }), codes);
  free(src);
  free(dst);
}

void setup() {
  Serial.begin(115200);
  delay(3000);
  Serial.printf("\nkernels: CPU %d MHz, vector selftest %s\n", getCpuFrequencyMhz(),
                moe_s3_selftest() == 0 ? "ok" : "FAILED");
  evict = (uint8_t *)heap_caps_malloc(131072, MALLOC_CAP_SPIRAM);
  uint32_t seed = 99;
  for (int i = 0; i < MOE_S3_MAX_COLS; i++) { seed = seed * 1664525u + 1013904223u; x[i] = (int32_t)seed / 2147483648.0f; }
  moe_s3_quant(x, MOE_S3_MAX_COLS);

  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  const void *fbase = nullptr;
  esp_partition_mmap_handle_t h;
  if (!part || esp_partition_mmap(part, 0, 1 << 20, ESP_PARTITION_MMAP_DATA, &fbase, &h) != ESP_OK) fbase = nullptr;
  const uint8_t *flash = (const uint8_t *)fbase;

  runShapes(flash);
  runDma(flash);
  Serial.println("\ndone");
}

void loop() { delay(1000); }
