// A typing keyboard on the CoreS3's touchscreen with a bar of five next-word suggestions. The
// suggestions come from a small word model (an LSTM over whole words, trained on everyday
// conversation), loaded from the SD card into PSRAM: /models/wordpred/words.bin, written by
// tools/export.py. Typing letters narrows the suggestions to words starting with them.
//
// Serial (115200): "next WORDS" prints the top five words after WORDS and the time taken;
// "tap X Y" presses the screen there and prints the text and bar;
// "stat" and "put" are how tools/sd_upload.py copies words.bin onto the card.
#include <M5Unified.h>
#include <SPI.h>
#include <SD.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <math.h>
#include <string>
#include <vector>
#include "esp_heap_caps.h"
#include "esp_timer.h"

static const char *sdDir = "/sd/models/wordpred";
static const int K = 5;                      // suggestions in the bar

// ---- the model -----------------------------------------------------------------------------
struct Mat { int rows, cols; float *scale; int8_t *q; };
static int V, E, H, N, BOS, UNK;
static Mat emb, wih, whh, proj;
static float *bih, *bhh, *projB, *outB;
static char *wordBuf;
static std::vector<const char *> words;
static std::vector<bool> isName;             // shown only once NAME_LETTERS of it are typed
static const size_t NAME_LETTERS = 2;
static bool modelOk = false;
static bool simd = false;                    // S3 vector kernels, on once they match plain C

static void *psram(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM); }

static void freeModel() {
  void *ps[] = {emb.scale, emb.q, wih.scale, wih.q, whh.scale, whh.q, proj.scale, proj.q,
                bih, bhh, projB, outB, wordBuf};
  for (void *p : ps) heap_caps_free(p);
  emb = wih = whh = proj = Mat{};
  bih = bhh = projB = outB = nullptr;
  wordBuf = nullptr;
  words.clear();
  isName.clear();
  modelOk = simd = false;
}

static bool readMat(FILE *f, Mat &m, int rows, int cols) {
  m.rows = rows; m.cols = cols;
  m.scale = (float *)psram(rows * 4);
  m.q = (int8_t *)heap_caps_aligned_alloc(16, (size_t)rows * cols, MALLOC_CAP_SPIRAM);   // for the vector loads
  return m.scale && m.q && fread(m.scale, 4, rows, f) == (size_t)rows &&
         fread(m.q, 1, (size_t)rows * cols, f) == (size_t)rows * cols;
}

static bool readFloats(FILE *f, float *&p, int n) {
  p = (float *)psram(n * 4);
  return p && fread(p, 4, n, f) == (size_t)n;
}

static bool loadModel(char *why, size_t whyLen) {
  freeModel();
  char path[64];
  snprintf(path, sizeof path, "%s/words.bin", sdDir);
  FILE *f = fopen(path, "rb");
  if (!f) { snprintf(why, whyLen, "No %s: run tools/sd_upload.py", path + 3); return false; }
  char magic[4];
  int32_t hdr[3], nb;
  bool ok = fread(magic, 1, 4, f) == 4 && (!memcmp(magic, "WPM1", 4) || !memcmp(magic, "WPM2", 4)) && fread(hdr, 4, 3, f) == 3 &&
            fread(&nb, 4, 1, f) == 1;
  if (ok) {
    V = hdr[0]; E = hdr[1]; H = hdr[2]; N = V + 2; BOS = V; UNK = V + 1;
    wordBuf = (char *)psram(nb);
    ok = wordBuf && fread(wordBuf, 1, nb, f) == (size_t)nb;
    for (int i = 0, n = 0; ok && i < nb && n < V; n++) {
      char *w = wordBuf + i;
      i += strlen(w) + 1;
      isName.push_back(*w == 1);                   // WPM2: a name starts with a 0x01 byte
      words.push_back(*w == 1 ? w + 1 : w);
    }
    ok = ok && (int)words.size() == V;
  }
  ok = ok && readMat(f, emb, N, E) && readMat(f, wih, 4 * H, E) && readMat(f, whh, 4 * H, H) &&
       readMat(f, proj, E, H) && readFloats(f, bih, 4 * H) && readFloats(f, bhh, 4 * H) &&
       readFloats(f, projB, E) && readFloats(f, outB, N);
  fclose(f);
  if (!ok) { freeModel(); snprintf(why, whyLen, "words.bin is not a word model"); return false; }
  modelOk = true;
  return true;
}

// out[r] = scale[r] * (row r . x), for rows [r0, r1)
static void matvec(const Mat &m, const float *x, float *out, int r0, int r1) {
  for (int r = r0; r < r1; r++) {
    const int8_t *q = m.q + (size_t)r * m.cols;
    float s = 0;
    for (int k = 0; k < m.cols; k++) s += q[k] * x[k];
    out[r - r0] = s * m.scale[r];
  }
}

// ---- the S3's vector instructions (wp_dot.S) -----------------------------------------------
// They multiply int8 by int8, so the input to each matrix is rounded to int8 too, with one
// scale for the vector. An embedding row is int8 already, so the LSTM's input is exact; its
// running summary h and the scoring vector are rounded. On the Mac that changed none of the
// golden.txt suggestions and none of the taps saved. Only for E = 96 and H = 256.
extern "C" {
void wp_dot96_s8(const int8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
void wp_dot256_s8(const int8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
}
static int8_t xq[256] __attribute__((aligned(16)));
static int32_t acc[10240];                   // one sum per row; the most rows is V

static float quant8(const float *x, int n) {   // x ~ xq * scale
  float m = 1e-12f;
  for (int k = 0; k < n; k++) m = fmaxf(m, fabsf(x[k]));
  float s = m / 127.f, inv = 1.f / s;
  for (int k = 0; k < n; k++) xq[k] = (int8_t)lrintf(x[k] * inv);
  return s;
}

static void dots(const Mat &m, const int8_t *x, int32_t *out, int rows) {
  if (m.cols == 96) wp_dot96_s8(m.q, x, out, rows); else wp_dot256_s8(m.q, x, out, rows);
}

// The kernels against plain C on every row of each matrix they're used on.
static bool simdCheck() {
  if (E != 96 || H != 256 || V > (int)(sizeof acc / sizeof acc[0])) return false;
  for (int k = 0; k < 256; k++) xq[k] = (int8_t)((k * 37 + 11) % 255 - 127);
  const Mat *ms[] = {&emb, &wih, &whh};
  for (const Mat *m : ms) {
    int rows = m == &emb ? V : m->rows;
    dots(*m, xq, acc, rows);
    for (int r = 0; r < rows; r++) {
      int32_t s = 0;
      for (int k = 0; k < m->cols; k++) s += m->q[(size_t)r * m->cols + k] * xq[k];
      if (s != acc[r]) { Serial.printf("SIMD mismatch: row %d of a %d-wide matrix\n", r, m->cols); return false; }
    }
  }
  return true;
}

static inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }

struct State { std::vector<float> h, c; };
static State fresh() { return State{std::vector<float>(H, 0.f), std::vector<float>(H, 0.f)}; }

// Feed one word into the LSTM.
static void step(State &st, int w) {
  static std::vector<float> x, g, g2;
  x.resize(E); g.resize(4 * H); g2.resize(4 * H);
  if (simd) {
    wp_dot96_s8(wih.q, emb.q + (size_t)w * E, acc, 4 * H);          // the word's row: exact
    for (int j = 0; j < 4 * H; j++) g[j] = acc[j] * wih.scale[j] * emb.scale[w];
    float hs = quant8(st.h.data(), H);
    wp_dot256_s8(whh.q, xq, acc, 4 * H);
    for (int j = 0; j < 4 * H; j++) g2[j] = acc[j] * whh.scale[j] * hs;
  } else {
    for (int k = 0; k < E; k++) x[k] = emb.q[(size_t)w * E + k] * emb.scale[w];
    matvec(wih, x.data(), g.data(), 0, 4 * H);
    matvec(whh, st.h.data(), g2.data(), 0, 4 * H);
  }
  for (int j = 0; j < 4 * H; j++) g[j] += g2[j] + bih[j] + bhh[j];
  for (int j = 0; j < H; j++) {
    float i = sigm(g[j]), f = sigm(g[H + j]), c = tanhf(g[2 * H + j]), o = sigm(g[3 * H + j]);
    st.c[j] = f * st.c[j] + i * c;
    st.h[j] = o * tanhf(st.c[j]);
  }
}

// A score for every word as the next one.
static std::vector<float> scores;
static void score(const State &st) {
  static std::vector<float> z;
  z.resize(E); scores.resize(V);
  matvec(proj, st.h.data(), z.data(), 0, E);
  for (int k = 0; k < E; k++) z[k] += projB[k];
  if (simd) {
    float zs = quant8(z.data(), E);
    wp_dot96_s8(emb.q, xq, acc, V);
    for (int v = 0; v < V; v++) scores[v] = acc[v] * emb.scale[v] * zs + outB[v];
    return;
  }
  matvec(emb, z.data(), scores.data(), 0, V);
  for (int v = 0; v < V; v++) scores[v] += outB[v];
}

static int wordId(const std::string &w) {
  for (int i = 0; i < V; i++) if (w == words[i]) return i;
  return UNK;
}

// The best K words starting with prefix.
static int best(const std::string &prefix, int *out) {
  int n = 0;
  for (int v = 0; v < V; v++) {
    if (!words[v][0] || strncmp(words[v], prefix.c_str(), prefix.size())) continue;   // "": hidden
    if (isName[v] && prefix.size() < NAME_LETTERS) continue;
    int j = n < K ? n++ : K;
    if (j == K) { if (scores[v] <= scores[out[K - 1]]) continue; j = K - 1; }
    while (j > 0 && scores[out[j - 1]] < scores[v]) { out[j] = out[j - 1]; j--; }
    out[j] = v;
  }
  return n;
}

// ---- the text and the state after its words ---------------------------------------------
// text holds everything typed. The current sentence starts after the last . ! or ?; its
// finished words (followed by a space) have been fed to the model, and the letters after the
// last space are the word being typed.
static std::string text;
static State st;
static int64_t lastUs = 0;                   // time to feed the last word and score

static std::string prefix() {
  size_t i = text.find_last_of(" .!?");
  return i == std::string::npos ? text : text.substr(i + 1);
}

static void feed(int w) {
  int64_t t0 = esp_timer_get_time();
  step(st, w);
  score(st);
  lastUs = esp_timer_get_time() - t0;
}

// Work the state out again from the start of the sentence (after a backspace).
static void rebuild() {
  int64_t t0 = esp_timer_get_time();
  st = fresh();
  step(st, BOS);
  size_t s = text.find_last_of(".!?");
  std::string sent = s == std::string::npos ? text : text.substr(s + 1);
  size_t end = sent.find_last_of(' ');
  if (end != std::string::npos) {
    std::string w;
    for (size_t i = 0; i <= end; i++) {
      if (sent[i] == ' ') { if (!w.empty()) step(st, wordId(w)); w.clear(); }
      else w += sent[i];
    }
  }
  score(st);
  lastUs = esp_timer_get_time() - t0;
}

static void addWord(const std::string &w) {       // the word being typed is finished as w
  text.resize(text.size() - prefix().size());
  text += w + " ";
  feed(wordId(w));
}

// ---- the screen ----------------------------------------------------------------------------
static const int W = 320, TOP = 20, TEXT_H = 72, BAR_Y = TOP + TEXT_H, BAR_H = 30, KEY_Y = BAR_Y + BAR_H + 2;
static const int KEY_H = (240 - KEY_Y) / 4;
static const uint16_t KEY_FILL = 0x2945, KEY_EDGE = 0x52AA, BAR_FILL = 0x0210;
static const char *rows[3] = {"qwertyuiop", "asdfghjkl'", "zxcvbnm"};
static int shown[K], nShown = 0;

static void drawStatus(const char *s) {
  M5.Display.fillRect(0, 0, W, TOP, TFT_NAVY);
  M5.Display.setFont(&fonts::Font2);
  M5.Display.setTextColor(TFT_WHITE, TFT_NAVY);
  M5.Display.setTextDatum(top_left);
  M5.Display.drawString(s, 4, 3);
}

static void status(const char *fmt, ...) {
  char s[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(s, sizeof s, fmt, ap);
  va_end(ap);
  Serial.println(s);
  drawStatus(s);
}

// The text, word-wrapped, with the last lines that fit shown; sentences start with a capital.
static void drawText() {
  M5.Display.fillRect(0, TOP, W, TEXT_H, TFT_BLACK);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
  M5.Display.setTextDatum(top_left);
  std::string t = text + "_";
  bool cap = true;
  for (char &c : t) {
    if (cap && isalpha((unsigned char)c)) { c = toupper(c); cap = false; }
    if (c == '.' || c == '!' || c == '?') cap = true;
  }
  std::vector<std::string> lines(1);
  size_t i = 0;
  while (i < t.size()) {
    size_t j = t.find(' ', i);
    std::string w = t.substr(i, j == std::string::npos ? std::string::npos : j - i + 1);
    std::string tryLine = lines.back() + w;
    if (!lines.back().empty() && M5.Display.textWidth(tryLine.c_str()) > W - 8) lines.push_back(w);
    else lines.back() = tryLine;
    i = j == std::string::npos ? t.size() : j + 1;
  }
  int fh = M5.Display.fontHeight(), fit = TEXT_H / fh, from = lines.size() > (size_t)fit ? lines.size() - fit : 0;
  for (size_t k = from; k < lines.size(); k++) M5.Display.drawString(lines[k].c_str(), 4, TOP + 2 + (k - from) * fh);
}

static void drawBar() {
  M5.Display.fillRect(0, BAR_Y, W, BAR_H, BAR_FILL);
  if (!modelOk) return;
  nShown = best(prefix(), shown);
  int w = W / K;
  M5.Display.setTextDatum(middle_center);
  M5.Display.setTextColor(TFT_WHITE, BAR_FILL);
  for (int i = 0; i < nShown; i++) {
    const char *s = words[shown[i]];
    M5.Display.setFont(&fonts::Font2);
    if (M5.Display.textWidth(s) > w - 4) M5.Display.setFont(&fonts::Font0);
    M5.Display.drawString(s, i * w + w / 2, BAR_Y + BAR_H / 2);
    if (i) M5.Display.drawFastVLine(i * w, BAR_Y + 4, BAR_H - 8, KEY_EDGE);
  }
  M5.Display.setTextDatum(top_left);
}

static void key(int x, int y, int w, const char *label) {
  M5.Display.fillRoundRect(x + 1, y + 1, w - 2, KEY_H - 2, 4, KEY_FILL);
  M5.Display.drawRoundRect(x + 1, y + 1, w - 2, KEY_H - 2, 4, KEY_EDGE);
  M5.Display.setTextColor(TFT_WHITE, KEY_FILL);
  M5.Display.drawString(label, x + w / 2, y + KEY_H / 2);
}

static void drawKeys() {
  M5.Display.fillRect(0, KEY_Y, W, 240 - KEY_Y, TFT_BLACK);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextDatum(middle_center);
  char s[2] = {0, 0};
  for (int r = 0; r < 3; r++)
    for (int i = 0; rows[r][i]; i++) { s[0] = rows[r][i]; key(i * 32, KEY_Y + r * KEY_H, 32, s); }
  key(7 * 32, KEY_Y + 2 * KEY_H, 96, "del");
  key(0, KEY_Y + 3 * KEY_H, 64, "new");
  key(64, KEY_Y + 3 * KEY_H, 192, "space");
  key(256, KEY_Y + 3 * KEY_H, 64, ".");
  M5.Display.setTextDatum(top_left);
}

static void redraw() { drawText(); drawBar(); }

static void showSpeed() {
  if (modelOk) status("Next word in %d ms", (int)(lastUs / 1000));
}

static void tap(int x, int y) {
  if (!modelOk) return;
  if (y >= BAR_Y && y < BAR_Y + BAR_H) {
    int i = x / (W / K);
    if (i < nShown) { addWord(words[shown[i]]); showSpeed(); redraw(); }
    return;
  }
  if (y < KEY_Y) return;
  int r = (y - KEY_Y) / KEY_H;
  if (r < 3) {
    int i = x / 32;
    if (r == 2 && i >= 7) {                               // del
      if (text.empty()) return;
      bool inWord = !prefix().empty();
      text.pop_back();
      if (!inWord) rebuild();                             // took back a space or full stop
      showSpeed();
    } else if (i < (int)strlen(rows[r])) {
      text += rows[r][i];
    }
  } else if (x < 64) {                                    // new: clear the text
    text.clear();
    st = fresh(); feed(BOS);
    showSpeed();
  } else if (x < 256) {                                   // space: finish the word as typed
    std::string p = prefix();
    if (!p.empty()) { addWord(p); showSpeed(); }
  } else {                                                // full stop: a new sentence
    std::string p = prefix();
    if (!p.empty()) text.resize(text.size() - p.size()), text += p;
    while (!text.empty() && text.back() == ' ') text.pop_back();
    if (!text.empty()) text += ". ";
    st = fresh(); feed(BOS);
    showSpeed();
  }
  redraw();
}

// ---- copying words.bin onto the card over USB ---------------------------------------------
// The same protocol as esp32_tinymoe's: "put NAME SIZE CRC", "go", 64 KB at a time each
// answered with "ok BYTES", then "done CRC" or "bad CRC". NAME.crc keeps "SIZE CRC".
static uint32_t crcTable[256];
static uint32_t crc32(uint32_t c, const uint8_t *p, size_t n) {
  if (!crcTable[1])
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t r = i;
      for (int k = 0; k < 8; k++) r = r & 1 ? 0xEDB88320u ^ (r >> 1) : r >> 1;
      crcTable[i] = r;
    }
  c = ~c;
  while (n--) c = crcTable[(c ^ *p++) & 0xFF] ^ (c >> 8);
  return ~c;
}

static void put(const char *args) {
  char name[32];
  unsigned long size, want;
  if (sscanf(args, "%31s %lu %lx", name, &size, &want) != 3 || strcmp(name, "words.bin")) { Serial.println("err usage"); return; }
  freeModel();
  mkdir("/sd/models", 0777);
  mkdir(sdDir, 0777);
  char path[64], tmp[72], crcPath[72];
  snprintf(path, sizeof path, "%s/%s", sdDir, name);
  snprintf(tmp, sizeof tmp, "%s.tmp", path);
  snprintf(crcPath, sizeof crcPath, "%s.crc", path);
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0666);
  static uint8_t *buf;
  if (!buf) buf = (uint8_t *)psram(65536);
  if (fd < 0 || !buf) { Serial.println("err open"); return; }
  status("Receiving %s, %lu KB", name, size / 1024);
  Serial.println("go");
  uint32_t crc = 0;
  size_t done = 0;
  while (done < size) {
    size_t wantN = min((size_t)65536, (size_t)size - done), got = 0;
    uint32_t last = millis();
    while (got < wantN && millis() - last < 10000) {
      int a = Serial.available();
      if (a > 0) { got += Serial.readBytes(buf + got, min((size_t)a, wantN - got)); last = millis(); }
      else delay(1);
    }
    if (got < wantN) { close(fd); Serial.println("err timeout"); status("Upload timed out"); return; }
    if (write(fd, buf, got) != (ssize_t)got) { close(fd); Serial.println("err write"); status("SD write failed"); return; }
    crc = crc32(crc, buf, got);
    done += got;
    Serial.printf("ok %u\n", (unsigned)done);
  }
  close(fd);
  if (crc != want) { Serial.printf("bad %08lx\n", (unsigned long)crc); status("%s: checksum wrong", name); return; }
  unlink(path);
  rename(tmp, path);
  FILE *f = fopen(crcPath, "w");
  if (f) { fprintf(f, "%lu %08lx\n", size, (unsigned long)crc); fclose(f); }
  Serial.printf("done %08lx\n", (unsigned long)crc);
}

static void statFiles() {
  char path[64], crcPath[72], line[48] = "";
  snprintf(path, sizeof path, "%s/words.bin", sdDir);
  snprintf(crcPath, sizeof crcPath, "%s.crc", path);
  struct stat s;
  long size = stat(path, &s) ? -1 : (long)s.st_size;
  FILE *f = fopen(crcPath, "r");
  if (f) { fgets(line, sizeof line, f); fclose(f); }
  line[strcspn(line, "\n")] = 0;
  Serial.printf("file words.bin %ld %s\n", size, line[0] ? line : "- -");
  Serial.println("end");
}

// ---- start up and the main loop -----------------------------------------------------------
static bool sdOk = false;

static void start() {
  char why[96];
  int64_t t0 = esp_timer_get_time();
  if (!loadModel(why, sizeof why)) { status("%s", why); return; }
  float secs = (esp_timer_get_time() - t0) / 1e6;
  simd = simdCheck();
  Serial.printf("SIMD %s\n", simd ? "on" : "off");
  status("%d words, loaded in %.1f s", V, secs);
  text.clear();
  st = fresh(); feed(BOS);
  redraw();
}

// "next WORDS": the top five after WORDS, from the start of a sentence, and the time per word.
static void nextCmd(const char *args) {
  State s = fresh();
  int64_t t0 = esp_timer_get_time();
  step(s, BOS);
  int n = 1;
  char buf[256];
  strncpy(buf, args, sizeof buf - 1); buf[sizeof buf - 1] = 0;
  for (char *w = strtok(buf, " "); w; w = strtok(nullptr, " ")) { step(s, wordId(w)); n++; }
  int64_t t1 = esp_timer_get_time();
  State keep = st; std::vector<float> saved = scores;
  score(s);
  int64_t t2 = esp_timer_get_time();
  int top[K], m = best("", top);
  Serial.printf("NEXT %s|", args);
  for (int i = 0; i < m; i++) Serial.printf("%s%s", i ? " " : "", words[top[i]]);
  Serial.printf("|step %.1f ms, score %.1f ms\n", (t1 - t0) / 1000.0 / n, (t2 - t1) / 1000.0);
  scores = saved; st = keep;
}

// "bench": is the vector unit waiting on PSRAM? Times plain C and the vector kernel over the
// same 64 KB of w_ih rows, in PSRAM (bigger than the 32 KB cache, so it misses every
// pass) and in an internal RAM copy.
static void benchCmd() {
  const int rows = 682, n = rows * 96, reps = 20;   // 65,472 bytes of w_ih
  int8_t *in = (int8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!in) { Serial.println("BENCH no internal RAM"); return; }
  memcpy(in, wih.q, n);
  for (int k = 0; k < 96; k++) xq[k] = (int8_t)((k * 37 + 11) % 255 - 127);
  const int8_t *src[2] = {wih.q, in};
  const char *where[2] = {"PSRAM", "internal"};
  for (int m = 0; m < 2; m++) {
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < reps; i++)
      for (int r = 0; r < rows; r++) {
        const int8_t *q = src[m] + (size_t)r * 96;
        int32_t s = 0;
        for (int k = 0; k < 96; k++) s += q[k] * xq[k];
        acc[r] = s;
      }
    int64_t t1 = esp_timer_get_time();
    for (int i = 0; i < reps; i++) wp_dot96_s8(src[m], xq, acc, rows);
    int64_t t2 = esp_timer_get_time();
    double c = (t1 - t0) / (double)reps, v = (t2 - t1) / (double)reps;
    Serial.printf("BENCH %s: C %.0f us (%.1f MB/s), SIMD %.0f us (%.1f MB/s), %.1fx\n",
                  where[m], c, n / c, v, n / v, c / v);
  }
  heap_caps_free(in);
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.setRxBufferSize(65536);              // room for a whole upload chunk
  Serial.begin(115200);
  M5.Display.fillScreen(TFT_BLACK);
  drawKeys();
  SPI.begin(36, 35, 37, 4);                       // the card shares its bus with the screen
  sdOk = SD.begin(4, SPI, 25000000, "/sd", 5, false);
  if (!sdOk) { status("No SD card"); return; }
  start();
}

void loop() {
  M5.update();
  auto t = M5.Touch.getDetail();
  if (t.wasPressed()) tap(t.x, t.y);
  static char line[512];
  static size_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c != '\n') { if (n < sizeof line - 1) line[n++] = c; continue; }
    line[n] = 0; n = 0;
    if (!strncmp(line, "put ", 4)) {
      if (sdOk) { put(line + 4); start(); } else Serial.println("err no card");
    } else if (!strncmp(line, "simd ", 5) && modelOk) {  // "simd on" / "simd off", to compare speeds
      simd = !strcmp(line + 5, "on") && simdCheck();
      rebuild();
      Serial.printf("SIMD %s\n", simd ? "on" : "off");
    } else if (!strcmp(line, "bench") && modelOk) {
      benchCmd();
    } else if (!strcmp(line, "info")) {
      Serial.printf("INFO screen %dx%d rotation %d\n", (int)M5.Display.width(), (int)M5.Display.height(), (int)M5.Display.getRotation());
    } else if (!strcmp(line, "stat")) {
      if (sdOk) statFiles(); else Serial.println("err no card");
    } else if (!strncmp(line, "next", 4) && modelOk) {
      nextCmd(line[4] ? line + 5 : "");
    } else if (!strncmp(line, "tap ", 4) && modelOk) {     // press the screen at X Y, for testing
      int x, y;
      if (sscanf(line + 4, "%d %d", &x, &y) == 2) tap(x, y);
      Serial.printf("TEXT %s|", text.c_str());
      for (int i = 0; i < nShown; i++) Serial.printf("%s%s", i ? " " : "", words[shown[i]]);
      Serial.printf("|%d ms\n", (int)(lastUs / 1000));
    }
  }
  delay(5);
}
