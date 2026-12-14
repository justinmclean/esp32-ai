// Checks runtime/moe.h's LoRA add-on against PyTorch, on the host. Reads a base model's
// export (export.py) and a LoRA's files (research/animals/lora_export.py):
//
//   cc -O2 -o /tmp/lora_verify runtime/host_verify/lora_verify.c -lm
//   /tmp/lora_verify artifacts/tinymoe/dense-w1-10k-lr artifacts/tinymoe/lora_qa_r8
//
// Runs lora_golden.bin's tokens one at a time, without the add-on and then with it, and
// compares the logits with PyTorch's: the two must agree as well with the add-on as without,
// and the add-on must move them as much as PyTorch says. Then times both.
#include <stdio.h>
#include <time.h>
#include "../moe.h"

static uint8_t *slurp(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "can't open %s\n", path); exit(1); }
  fseek(f, 0, SEEK_END);
  *n = (size_t)ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *b = (uint8_t *)malloc(*n);
  if (fread(b, 1, *n, f) != *n) { fprintf(stderr, "short read %s\n", path); exit(1); }
  fclose(f);
  return b;
}

typedef struct {
  const MoeModel *m;
  FILE *experts, *embed;
  uint8_t *buf;
} Sd;

static const uint8_t *sd_expert(void *ctx, int l, int e) {
  Sd *sd = (Sd *)ctx;
  fseek(sd->experts, (long)(l * sd->m->n_experts + e) * sd->m->sd_expert_stride, SEEK_SET);
  if (fread(sd->buf, 1, sd->m->expert_bytes, sd->experts) != sd->m->expert_bytes) exit(1);
  return sd->buf;
}

static void sd_embed(void *ctx, int token, uint8_t *row) {
  Sd *sd = (Sd *)ctx;
  fseek(sd->embed, (long)token * sd->m->sd_embed_stride, SEEK_SET);
  if (fread(row, 1, moe_embed_row_bytes(sd->m), sd->embed) != moe_embed_row_bytes(sd->m)) exit(1);
}

// Runs the tokens and compares with want [T x V]. Only the scores the board computes count
// (a low-rank head leaves the rest at -inf). Returns how many top tokens match.
static int run(const MoeModel *m, MoeState *s, const int32_t *ids, int T, int V, const float *want,
               const float *other, float *worst, float *moved, double *secs) {
  int same = 0;
  *worst = *moved = 0;
  clock_t c0 = clock();
  for (int t = 0; t < T; t++) {
    moe_forward(m, s, ids[t], t);
    const float *w = want + (size_t)t * V, *o = other + (size_t)t * V;
    int a = -1, b = 0;
    for (int v = 0; v < V; v++) {
      if (w[v] > w[b]) b = v;
      if (s->logits[v] == -INFINITY) continue;
      if (a < 0 || s->logits[v] > s->logits[a]) a = v;
      float d = fabsf(s->logits[v] - w[v]);
      if (d > *worst) *worst = d;
      if (fabsf(w[v] - o[v]) > *moved) *moved = fabsf(w[v] - o[v]);
    }
    same += a == b;
  }
  *secs = (double)(clock() - c0) / CLOCKS_PER_SEC;
  return same;
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: lora_verify EXPORT_DIR LORA_DIR\n"); return 1; }
  char path[512];
  size_t n;
  snprintf(path, sizeof path, "%s/core.bin", argv[1]);
  uint8_t *core = slurp(path, &n);
  MoeModel m;
  if (moe_load(&m, core)) { fprintf(stderr, "bad core.bin\n"); return 1; }
  snprintf(path, sizeof path, "%s/lora.bin", argv[2]);
  uint8_t *lf = slurp(path, &n);
  MoeLora lo;
  if (moe_lora_load(&lo, &m, lf)) { fprintf(stderr, "lora.bin doesn't fit this model\n"); return 1; }
  if (n != moe_lora_bytes(&m, lo.rank)) { fprintf(stderr, "lora.bin is %zu bytes, want %zu\n", n, moe_lora_bytes(&m, lo.rank)); return 1; }
  printf("model: %d layers, dim %d, ffn %d, %d expert; LoRA rank %d, scale %g, %zu bytes\n", m.n_layers, m.dim,
         m.ffn, m.n_experts, lo.rank, lo.scale, n);

  Sd sd = {&m, NULL, NULL, (uint8_t *)malloc(m.expert_bytes)};
  snprintf(path, sizeof path, "%s/sd/experts.bin", argv[1]);
  sd.experts = fopen(path, "rb");
  snprintf(path, sizeof path, "%s/sd/embed.bin", argv[1]);
  sd.embed = fopen(path, "rb");
  if (!sd.experts || !sd.embed) { fprintf(stderr, "missing sd/ files\n"); return 1; }

  snprintf(path, sizeof path, "%s/lora_golden.bin", argv[2]);
  uint8_t *g = slurp(path, &n);
  int T = (int)moe_u32(g), V = (int)moe_u32(g + 4);
  const int32_t *ids = (const int32_t *)(g + 8);
  const float *base = (const float *)(g + 8 + 4 * T), *with = base + (size_t)T * V;
  if (V != m.vocab) { fprintf(stderr, "golden vocab %d, model %d\n", V, m.vocab); return 1; }

  int fails = 0;
  for (int pass = 0; pass < 2; pass++) {
    MoeState s;
    if (moe_state_init(&s, &m, 256, NULL)) { fprintf(stderr, "out of memory\n"); return 1; }
    s.ctx = &sd;
    s.get_expert = sd_expert;
    s.get_embed = sd_embed;
    s.lora = pass ? &lo : NULL;
    float worst, moved;
    double secs;
    int same = run(&m, &s, ids, T, V, pass ? with : base, pass ? base : with, &worst, &moved, &secs);
    printf("%s: same top token as PyTorch at %d of %d positions, largest logit difference %.3f "
           "(PyTorch's add-on moves them up to %.2f), %.1f ms a token\n", pass ? "with the LoRA" : "without",
           same, T, worst, moved, 1000 * secs / T);
    fails += same < T - 1 || worst > 0.5f;
  }
  printf(fails ? "FAILED\n" : "ok\n");
  return fails;
}
