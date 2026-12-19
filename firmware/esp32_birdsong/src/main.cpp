// Bird song spotter for the M5Stack CoreS3: listens through the built-in mic, names birds (or
// "none") every 1.5 s from the last 3 s, and logs calls and bouts to the SD card.
// Plan: drafts/idea-bird-song.md. Model and filterbank: research/birds/app_files.py.
//
// The model is a backbone (3 s of sound to 176 numbers, run once per window) and experts (those
// numbers to their birds, plus "none"). The backbone and one expert for each of 20 Sydney birds are
// built in (research/birds/app_files.py --experts). More birds are added without reflashing: an expert's .espdl and a .txt of its
// answers, one per line with "none" last, in /birds/experts on the SD card (app_files.py --sd
// writes both). Every expert runs on every window; the most confident bird wins. A bird's
// picture is read from /birds/pics/<name>.jpg on the card when it is shown.
//
// A call is a run of windows naming the same bird at CONF or more, at least 2 in a row (the
// windows overlap by 1.5 s, so a real call reaches 2; a lone window is more often a mistake); one line per call in
// /calls.csv. A bout is that bird's calls less than BOUT_GAP s apart; one line per bout in
// /bouts.csv, written once BOUT_GAP s pass with no call.
//
// Serial (115200): a "W" line per window. Commands:
//   t <seconds>  set the clock (local time as seconds since 1970)
//   d            dump the last window: audio, the model's int8 input and its answer
//   s            screenshot: the screen's pixels
//   l            switch between the main page and the list (as a tap does)
#include <M5Unified.h>
#include <SD.h>
#include <SPI.h>
#include <time.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_dsp.h"
#include "dl_model_base.hpp"
#include "mel.h"
#include "images.h"   // research/birds/app_images.py: 16 px thumbnails for the list page

extern const uint8_t backbone_start[] asm("_binary_generated_backbone_espdl_start");
#include "experts.h"   // research/birds/app_files.py --experts: the built-in experts, one per bird
constexpr int MAX_EXPERTS = 32, MAX_BIRDS = 64, PIC = 140;
struct Expert { dl::Model *m; dl::TensorBase *in, *out; int first, n; };   // its birds are first..first+n-1
static Expert experts[MAX_EXPERTS];
static int n_experts = 0, n_birds = 0;
static const char *bird_name[MAX_BIRDS];

constexpr int SR = 24000, NFFT = 512, HOP = 240, WIN = 3 * SR, STEP = SR * 3 / 2;
constexpr int FRAMES = 1 + (WIN - NFFT) / HOP;   // 298
constexpr int CHUNK = 1200;                      // 50 ms per mic request
constexpr int RING = 4 * STEP;                   // 6 s of audio
constexpr float CONF = 0.6f;                     // least confidence that counts as a bird (0.5 gave twice the false calls)
constexpr int BOUT_GAP = 30;                     // seconds between calls that still make one bout
constexpr int N_BUILTIN = N_ANSWERS - 1;          // the built-in birds, one expert each, with thumbnails

static int16_t *ring;                            // PSRAM
static volatile uint32_t written = 0;            // samples complete in the ring, counted from boot
static int16_t *audio;                           // the current window, PSRAM
static float *db;                                // N_MELS x FRAMES log-mel, PSRAM
static int8_t *q_copy;                           // the model's input, kept: ESP-DL reuses the input buffer
static float hann[NFFT];
static float fft[2 * NFFT] __attribute__((aligned(16)));
static float power[N_BINS];

static dl::Model *backbone;
static dl::TensorBase *in, *emb;                 // the backbone's input and output
static float probs[N_ANSWERS];                   // each built-in bird's chance, then none's, for "d"
static int answer = -1;                          // the most confident bird of any expert, else -1
static float conf = 0;
static float feat_ms, net_ms;

static M5Canvas screen(&M5.Display);
static bool sd_ok = false;

// ---------- clock: local time, set over serial and kept in the RTC ----------
static time_t base_time = 0;
static uint32_t base_ms = 0;

static time_t now_s() { return base_time + (millis() - base_ms) / 1000; }
static bool clock_set() { return base_time > 1700000000; }

static void read_rtc() {
  auto dt = M5.Rtc.getDateTime();
  struct tm t = {};
  t.tm_year = dt.date.year - 1900, t.tm_mon = dt.date.month - 1, t.tm_mday = dt.date.date;
  t.tm_hour = dt.time.hours, t.tm_min = dt.time.minutes, t.tm_sec = dt.time.seconds;
  base_time = mktime(&t);   // TZ is UTC on the board, so this is the local time as written
  base_ms = millis();
}

static void set_clock(time_t s) {
  struct tm t;
  gmtime_r(&s, &t);
  M5.Rtc.setDateTime(&t);
  base_time = s;
  base_ms = millis();
}

static void stamp(time_t s, char *buf, size_t n) {
  struct tm t;
  gmtime_r(&s, &t);
  strftime(buf, n, "%Y-%m-%d %H:%M:%S", &t);
}

// ---------- microphone: a task keeps two 50 ms requests queued into the ring ----------
static void mic_task(void *) {
  for (uint32_t k = 0;; k++) {
    M5.Mic.record(ring + (k * CHUNK) % RING, CHUNK, SR);   // waits for a free slot (2 queued)
    if (k >= 2) written = (k - 1) * CHUNK;                 // slot k-2 was freed: chunks 0..k-2 done
  }
}

// ---------- features: the same log-mel as research/birds/train.py's Features ----------
static void features() {
  for (int f = 0; f < FRAMES; f++) {
    const int16_t *x = audio + f * HOP;
    for (int n = 0; n < NFFT; n++) fft[2 * n] = x[n] / 32768.0f * hann[n], fft[2 * n + 1] = 0;
    dsps_fft2r_fc32(fft, NFFT);
    dsps_bit_rev_fc32(fft, NFFT);
    for (int b = 0; b < N_BINS; b++) power[b] = fft[2 * b] * fft[2 * b] + fft[2 * b + 1] * fft[2 * b + 1];
    const float *w = MEL_W;
    for (int m = 0; m < N_MELS; m++) {
      float s = 0;
      for (int i = 0; i < MEL_LEN[m]; i++) s += w[i] * power[MEL_START[m] + i];
      w += MEL_LEN[m];
      db[m * FRAMES + f] = 10.0f * log10f(s + 1e-6f);
    }
  }
  double mean = 0;
  for (int i = 0; i < N_MELS * FRAMES; i++) mean += db[i];
  mean /= N_MELS * FRAMES;
  int8_t *q = (int8_t *)in->get_element_ptr();
  float scale = ldexpf(1.0f, -in->get_exponent()) / 20.0f;
  for (int i = 0; i < N_MELS * FRAMES; i++) {   // [1, 64, 298, 1]: one channel, so the same order
    int v = (int)lrintf((db[i] - (float)mean) * scale);
    q[i] = v < -128 ? -128 : v > 127 ? 127 : v;
  }
  memcpy(q_copy, q, N_MELS * FRAMES);
}

static void run_expert(Expert &e, float *p) {   // the backbone's output into e; p: e's n+1 answers
  const int8_t *src = (const int8_t *)emb->get_element_ptr();
  int8_t *dst = (int8_t *)e.in->get_element_ptr();
  float k = ldexpf(1.0f, emb->get_exponent() - e.in->get_exponent());   // each has its own scale
  for (int i = 0; i < emb->get_size(); i++) {
    int v = (int)lrintf(src[i] * k);
    dst[i] = v < -128 ? -128 : v > 127 ? 127 : v;
  }
  e.m->run(dl::RUNTIME_MODE_SINGLE_CORE);
  const int8_t *o = (const int8_t *)e.out->get_element_ptr();
  float s = ldexpf(1.0f, e.out->get_exponent()), mx = -1e9f, sum = 0;
  for (int i = 0; i <= e.n; i++) p[i] = o[i] * s, mx = fmaxf(mx, p[i]);
  for (int i = 0; i <= e.n; i++) sum += p[i] = expf(p[i] - mx);
  for (int i = 0; i <= e.n; i++) p[i] /= sum;
}

static void classify() {
  static float p[MAX_BIRDS + 1];
  int64_t t0 = esp_timer_get_time();
  features();
  int64_t t1 = esp_timer_get_time();
  backbone->run(dl::RUNTIME_MODE_SINGLE_CORE);
  answer = -1, conf = 0;
  float top = 0;                // the highest chance any expert gives its bird
  for (int k = 0; k < n_experts; k++) {
    Expert &e = experts[k];
    run_expert(e, p);
    int best = 0;
    for (int i = 1; i <= e.n; i++)
      if (p[i] > p[best]) best = i;
    for (int i = 0; i < e.n; i++) {
      top = fmaxf(top, p[i]);
      if (e.first + i < N_BUILTIN) probs[e.first + i] = p[i];
    }
    if (best < e.n && p[best] > conf) answer = e.first + best, conf = p[best];   // best == e.n is none
  }
  probs[N_BUILTIN] = 1 - top;
  if (answer < 0) conf = 1 - top;   // shown with "none"
  int64_t t2 = esp_timer_get_time();
  feat_ms = (t1 - t0) / 1000.0f, net_ms = (t2 - t1) / 1000.0f;
}

// ---------- calls and bouts ----------
struct Call { int bird = -1; time_t start = 0, end = 0; float best = 0; } call;
struct Bout { bool on = false; time_t start = 0, end = 0; int calls = 0; } bouts[MAX_BIRDS];
static int n_calls[MAX_BIRDS], n_bouts[MAX_BIRDS];
static int last_bird = -1;                       // the bird whose picture is shown
static time_t last_heard = 0;

static void append(const char *path, const char *header, const char *line) {
  Serial.printf("LOG %s %s\n", path, line);
  if (!sd_ok) return;
  bool fresh = !SD.exists(path);
  File f = SD.open(path, FILE_APPEND);
  if (!f) { sd_ok = false; return; }
  if (fresh) f.println(header);
  f.println(line);
  f.close();
}

static void end_bout(int b) {
  char s[24], line[96];
  stamp(bouts[b].start, s, sizeof s);
  snprintf(line, sizeof line, "%s,%s,%d,%d", s, bird_name[b], (int)(bouts[b].end - bouts[b].start), bouts[b].calls);
  append("/bouts.csv", "start,bird,seconds,calls", line);
  bouts[b].on = false;
  n_bouts[b]++;
}

static void end_call() {
  if (call.bird < 0) return;
  int b = call.bird;
  char s[24], line[96];
  stamp(call.start, s, sizeof s);
  snprintf(line, sizeof line, "%s,%s,%.1f,%.2f", s, bird_name[b], (float)(call.end - call.start), call.best);
  append("/calls.csv", "start,bird,seconds,confidence", line);
  n_calls[b]++;
  if (bouts[b].on && call.start - bouts[b].end >= BOUT_GAP) end_bout(b);
  if (!bouts[b].on) bouts[b] = {true, call.start, call.end, 0};
  bouts[b].end = call.end;
  bouts[b].calls++;
  call.bird = -1;
}

static int heard = -1;   // the bird named by this window and the one before, else -1

static void track(time_t t) {   // t: when the window ended; it covers t-3 s to t
  static int prev = -1;         // the bird the previous window named at CONF or more, else -1
  static float prev_conf = 0;
  int now = answer >= 0 && conf >= CONF ? answer : -1;
  heard = now >= 0 && now == prev ? now : -1;
  if (call.bird >= 0 && heard != call.bird) end_call();
  if (heard >= 0) {
    last_bird = heard, last_heard = t;
    if (call.bird < 0) call = {heard, t - 4, t, prev_conf};   // the previous window began 4.5 s ago (whole seconds)
    call.end = t;
    call.best = fmaxf(call.best, conf);
  }
  prev = now, prev_conf = now >= 0 ? conf : 0;
  for (int b = 0; b < n_birds; b++)
    if (bouts[b].on && b != call.bird && t - bouts[b].end >= BOUT_GAP) end_bout(b);
}

// ---------- screen ----------
// Main page: the bird heard now (or last) large, with today's counts for it. Tap for a page
// with today's counts for all 8; it goes back by itself after LIST_MS.
constexpr uint16_t c565(uint32_t rgb) {   // 0xRRGGBB to RGB565, so fills and text read colours the same way
  return ((rgb >> 8) & 0xF800) | ((rgb >> 5) & 0x07E0) | ((rgb >> 3) & 0x001F);
}
constexpr uint16_t BG = c565(0x0E1216), CARD = c565(0x1B232B), DIM = c565(0x8A96A3), TEXT = c565(0xE8EDF2),
                   LIVE = c565(0x4CD07D), TRACK = c565(0x2C3742), WARN = c565(0xE0A030), BAD = c565(0xE05050),
                   FAINT = c565(0x56626E), ROW = c565(0x24402E);
constexpr uint32_t LIST_MS = 20000;
static bool list_page = false;
static uint32_t list_since = 0;
static float level_db = -90;   // loudness of the last 1.5 s, dB below full scale

static void text(const char *s, int x, int y, const lgfx::IFont *f, uint16_t c, textdatum_t d = top_left) {
  screen.setFont(f);
  screen.setTextColor(c);
  screen.setTextDatum(d);
  screen.drawString(s, x, y);
}

static void hhmm(time_t t, char *buf, size_t n) {
  char s[24];
  stamp(t, s, sizeof s);
  snprintf(buf, n, "%.5s", s + 11);
}

static uint8_t *pic = nullptr;   // the shown bird's picture, read from the card when the bird changes
static size_t pic_len = 0;
static int pic_bird = -1;

static void load_pic(int b) {
  if (b == pic_bird) return;
  pic_bird = b;
  heap_caps_free(pic);
  pic = nullptr, pic_len = 0;
  if (!sd_ok) return;
  char path[64];
  snprintf(path, sizeof path, "/birds/pics/%s.jpg", bird_name[b]);
  File f = SD.open(path, FILE_READ);
  if (!f) return;
  pic_len = f.size();
  pic = (uint8_t *)heap_caps_malloc(pic_len, MALLOC_CAP_SPIRAM);
  if (pic) f.read(pic, pic_len);
  f.close();
}

static void footer() {   // mic level, then the time and SD state
  screen.fillRoundRect(8, 198, 304, 36, 8, CARD);
  text("mic", 18, 210, &fonts::FreeSans9pt7b, DIM);
  float f = (level_db + 80) / 70;   // -80 dB empty, -10 dB full
  f = f < 0 ? 0 : f > 1 ? 1 : f;
  screen.fillRoundRect(52, 212, 130, 10, 5, TRACK);
  if (f > 0) screen.fillRoundRect(52, 212, 6 + (int)(124 * f), 10, 5, f > 0.85f ? WARN : LIVE);
  char s[40], t[8] = "--:--";
  if (clock_set()) hhmm(now_s(), t, sizeof t);
  text(t, 304, 206, &fonts::FreeSansBold12pt7b, TEXT, top_right);
  text(sd_ok ? "SD" : "no SD", 196, 210, &fonts::FreeSans9pt7b, sd_ok ? DIM : BAD);
}

static void draw_main() {
  char s[40];
  bool now = heard >= 0;
  screen.fillRoundRect(8, 8, 150, 150, 10, CARD);
  if (last_bird >= 0) {
    load_pic(last_bird);
    if (pic) screen.drawJpg(pic, pic_len, 13, 13, PIC, PIC);
    if (now) for (int i = 0; i < 3; i++) screen.drawRoundRect(8 + i, 8 + i, 150 - 2 * i, 150 - 2 * i, 10, LIVE);
    text(bird_name[last_bird], 170, 12, &fonts::FreeSansBold12pt7b, TEXT);
    if (now) {
      text("Hearing now", 170, 42, &fonts::FreeSansBold9pt7b, LIVE);
      float c = conf;
      screen.fillRoundRect(170, 66, 110, 8, 4, TRACK);
      screen.fillRoundRect(170, 66, 8 + (int)(102 * c), 8, 4, LIVE);
      snprintf(s, sizeof s, "%.0f%%", c * 100);
      text(s, 312, 62, &fonts::FreeSans9pt7b, DIM, top_right);
    } else {
      char t[8] = "";
      if (clock_set()) hhmm(last_heard, t, sizeof t);
      snprintf(s, sizeof s, "Heard %s", t);
      text(s, 170, 42, &fonts::FreeSans9pt7b, DIM);
    }
    text("Today", 170, 96, &fonts::FreeSans9pt7b, DIM);
    snprintf(s, sizeof s, "%d call%s", n_calls[last_bird], n_calls[last_bird] == 1 ? "" : "s");
    text(s, 170, 116, &fonts::FreeSansBold9pt7b, TEXT);
    snprintf(s, sizeof s, "%d bout%s", n_bouts[last_bird], n_bouts[last_bird] == 1 ? "" : "s");
    text(s, 170, 136, &fonts::FreeSansBold9pt7b, TEXT);
  } else {
    text("No bird", 83, 66, &fonts::FreeSansBold9pt7b, DIM, top_center);
    text("yet", 83, 86, &fonts::FreeSansBold9pt7b, DIM, top_center);
    text("Listening...", 170, 12, &fonts::FreeSansBold12pt7b, TEXT);
    snprintf(s, sizeof s, "for %d birds", n_birds);
    text(s, 170, 42, &fonts::FreeSans9pt7b, DIM);
  }
  int calls = 0, kinds = 0;
  for (int b = 0; b < n_birds; b++) calls += n_calls[b], kinds += n_calls[b] > 0;
  snprintf(s, sizeof s, "Today: %d call%s, %d bird%s", calls, calls == 1 ? "" : "s", kinds, kinds == 1 ? "" : "s");
  text(s, 10, 170, &fonts::FreeSans9pt7b, DIM);
  text("tap for list", 312, 173, &fonts::Font2, FAINT, top_right);
}

static void draw_list() {
  screen.fillRoundRect(8, 8, 304, 184, 10, CARD);
  text("Today", 18, 14, &fonts::FreeSansBold9pt7b, TEXT);
  text("calls", 250, 14, &fonts::FreeSans9pt7b, DIM, top_right);
  text("bouts", 302, 14, &fonts::FreeSans9pt7b, DIM, top_right);
  int rows[8], n = 0;   // room for 8: with more birds, those heard today first
  for (int pass = 0; pass < 2; pass++)
    for (int b = 0; b < n_birds && n < 8; b++)
      if (n_birds <= 8 ? pass == 0 : (n_calls[b] > 0) == (pass == 0)) rows[n++] = b;
  for (int r = 0; r < n; r++) {
    int b = rows[r], y = 38 + r * 19;
    if (b == heard) screen.fillRoundRect(12, y - 2, 296, 19, 4, ROW);
    if (b < N_BUILTIN) screen.pushImage(18, y, THUMB, THUMB, (const lgfx::rgb565_t *)BIRD_THUMB[b]);
    uint16_t c = n_calls[b] ? TEXT : FAINT;
    text(bird_name[b], 42, y, &fonts::FreeSans9pt7b, c);
    char s[8];
    snprintf(s, sizeof s, "%d", n_calls[b]);
    text(s, 250, y, &fonts::FreeSans9pt7b, c, top_right);
    snprintf(s, sizeof s, "%d", n_bouts[b]);
    text(s, 302, y, &fonts::FreeSans9pt7b, c, top_right);
  }
}

static void draw() {
  if (list_page && millis() - list_since > LIST_MS) list_page = false;
  screen.fillScreen(BG);
  if (list_page) draw_list();
  else draw_main();
  footer();
  screen.pushSprite(0, 0);
}

// Today's counts and last bird, from the SD log (after a restart), and a reset at midnight.
static int today = -1;   // day number since 1970

static int bird_index(const char *name) {
  for (int b = 0; b < n_birds; b++)
    if (!strcmp(bird_name[b], name)) return b;
  return -1;
}

static void load_today() {
  memset(n_calls, 0, sizeof n_calls);
  memset(n_bouts, 0, sizeof n_bouts);
  if (!clock_set()) return;
  today = now_s() / 86400;
  if (!sd_ok) return;
  char day[24];
  stamp(now_s(), day, sizeof day);
  day[10] = 0;
  const char *files[2] = {"/calls.csv", "/bouts.csv"};
  for (int k = 0; k < 2; k++) {
    File f = SD.open(files[k], FILE_READ);
    if (!f) continue;
    while (f.available()) {
      String line = f.readStringUntil('\n');
      if (!line.startsWith(day)) continue;
      int c1 = line.indexOf(','), c2 = line.indexOf(',', c1 + 1);
      int b = bird_index(line.substring(c1 + 1, c2).c_str());
      if (b < 0) continue;
      if (k == 0) {
        n_calls[b]++;
        struct tm t = {};
        sscanf(line.c_str(), "%d-%d-%d %d:%d:%d", &t.tm_year, &t.tm_mon, &t.tm_mday, &t.tm_hour, &t.tm_min, &t.tm_sec);
        t.tm_year -= 1900, t.tm_mon -= 1;
        last_bird = b, last_heard = mktime(&t);
      } else {
        n_bouts[b]++;
      }
    }
    f.close();
  }
}

static void new_day() {
  if (clock_set() && now_s() / 86400 != today) load_today();
}

// ---------- serial ----------
static void screenshot() {   // "IMG 320 240" then RGB565 pixels, as the sprite holds them (byte-swapped)
  Serial.printf("IMG %d %d\n", (int)screen.width(), (int)screen.height());
  Serial.write((const uint8_t *)screen.getBuffer(), screen.width() * screen.height() * 2);
  Serial.print("\nEND\n");
}

static void dump() {
  Serial.printf("DUMP %d %d %d\n", WIN, N_MELS * FRAMES, in->get_exponent());
  Serial.write((const uint8_t *)audio, WIN * 2);
  Serial.write((const uint8_t *)q_copy, N_MELS * FRAMES);
  Serial.print("\nPROBS");
  for (int i = 0; i < N_ANSWERS; i++) Serial.printf(" %.4f", probs[i]);
  Serial.print("\nEND\n");
}

// ---------- experts ----------
static void add_expert(dl::Model *m, const char *const *names, int n_answers, const char *what) {
  dl::TensorBase *i = m->get_inputs().begin()->second, *o = m->get_outputs().begin()->second;
  int n = n_answers - 1;
  if (n < 1 || i->get_size() != emb->get_size() || o->get_size() != n_answers || i->get_dtype() != dl::DATA_TYPE_INT8 ||
      o->get_dtype() != dl::DATA_TYPE_INT8 || n_experts == MAX_EXPERTS || n_birds + n > MAX_BIRDS) {
    Serial.printf("ERR expert %s: doesn't match the backbone or its names, or no room\n", what);
    delete m;
    return;
  }
  experts[n_experts++] = {m, i, o, n_birds, n};
  for (int b = 0; b < n; b++) bird_name[n_birds++] = names[b];
  Serial.printf("expert %s: %d birds\n", what, n);
}

static void load_sd_experts() {   // each /birds/experts/X.espdl with X.txt beside it
  File dir = SD.open("/birds/experts");
  if (!dir) return;
  for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
    String file = f.name();
    f.close();
    if (!file.endsWith(".espdl")) continue;
    String base = "/birds/experts/" + file.substring(0, file.length() - 6);
    File t = SD.open(base + ".txt", FILE_READ);
    if (!t) { Serial.printf("ERR expert %s: no .txt\n", file.c_str()); continue; }
    const char *names[MAX_BIRDS + 1];
    int k = 0;
    while (t.available() && k <= MAX_BIRDS) {
      String line = t.readStringUntil('\n');
      line.trim();
      if (line.length()) names[k++] = strdup(line.c_str());
    }
    t.close();
    add_expert(new dl::Model(("/sd" + base + ".espdl").c_str(), fbs::MODEL_LOCATION_IN_SDCARD), names, k, file.c_str());
  }
  dir.close();
}

static void poll_serial() {
  static String line;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n') { line += c; continue; }
    long long v;
    if (line == "d") dump();
    else if (line == "s") screenshot();
    else if (line == "l") { list_page = !list_page, list_since = millis(); draw(); }
    else if (sscanf(line.c_str(), "t %lld", &v) == 1) { set_clock((time_t)v); load_today(); draw(); Serial.println("OK clock"); }
    line = "";
  }
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Speaker.end();   // the speaker and mic share the I2S bus
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.drawString("Loading...", 8, 8);
  delay(2000);        // time for the USB serial port to reconnect

  ring = (int16_t *)heap_caps_malloc(RING * 2, MALLOC_CAP_SPIRAM);
  audio = (int16_t *)heap_caps_malloc(WIN * 2, MALLOC_CAP_SPIRAM);
  db = (float *)heap_caps_malloc(N_MELS * FRAMES * 4, MALLOC_CAP_SPIRAM);
  q_copy = (int8_t *)heap_caps_malloc(N_MELS * FRAMES, MALLOC_CAP_SPIRAM);
  screen.setPsram(true);
  screen.setColorDepth(16);
  screen.createSprite(320, 240);
  for (int n = 0; n < NFFT; n++) hann[n] = 0.5f - 0.5f * cosf(2 * (float)M_PI * n / NFFT);   // periodic, as torch
  dsps_fft2r_init_fc32(NULL, NFFT);

  backbone = new dl::Model((const char *)backbone_start, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 100 * 1024);
  in = backbone->get_inputs().begin()->second;
  emb = backbone->get_outputs().begin()->second;
  static const char *pair[N_BUILTIN][2];
  for (int k = 0; k < N_BUILTIN; k++) {   // one expert per built-in bird: its name, then none
    pair[k][0] = ANSWERS[k], pair[k][1] = ANSWERS[N_BUILTIN];
    add_expert(new dl::Model((const char *)BUILTIN[k], fbs::MODEL_LOCATION_IN_FLASH_RODATA), pair[k], 2, ANSWERS[k]);
  }
  SPI.begin(36, 35, 37, 4);   // SCK, MISO, MOSI, CS
  sd_ok = SD.begin(4, SPI, 25000000, "/sd", 5, false);
  if (sd_ok) load_sd_experts();

  read_rtc();

  auto mc = M5.Mic.config();
  mc.sample_rate = SR;
  mc.over_sampling = 1;
  mc.magnification = 4;
  mc.noise_filter_level = 0;
  M5.Mic.config(mc);
  M5.Mic.begin();
  xTaskCreatePinnedToCore(mic_task, "mic", 4096, NULL, 3, NULL, 0);
  load_today();
  Serial.printf("READY sd %d clock %d experts %d birds %d\n", sd_ok, clock_set(), n_experts, n_birds);
  draw();
}

void loop() {
  static uint32_t due = WIN;   // the next window ends at this sample
  M5.update();
  if (M5.Touch.getDetail().wasPressed()) { list_page = !list_page, list_since = millis(); draw(); }
  poll_serial();
  uint32_t w = written;
  if (w < due) { delay(5); return; }
  if (w - due > RING - WIN - CHUNK * 2) due = w;   // fell too far behind: skip to the newest audio
  for (int i = 0; i < WIN; i++) audio[i] = ring[(due - WIN + i) % RING];
  due += STEP;
  classify();
  double e = 0;   // loudness of the newest 1.5 s, for the mic bar
  for (int i = WIN - STEP; i < WIN; i++) e += (double)audio[i] * audio[i];
  level_db = 10 * log10f((float)(e / STEP) / (32768.0f * 32768.0f) + 1e-12f);
  new_day();
  time_t t = now_s();
  track(t);
  Serial.printf("W %lu %s %.2f  feat %.1f ms  net %.1f ms\n", (unsigned long)(w / SR), answer >= 0 ? bird_name[answer] : "none", conf, feat_ms, net_ms);
  draw();
}
