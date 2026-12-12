/* Host test: C core vs Python reference (golden vectors) + exhaustive 1-bit-flip CRC test.
 * Build/run:  make test        (from the repo root) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../core/tinyeps.h"

typedef struct { int run, n, decided, positive, alarm, panel, kind; double score; } exp_t;

static int load_expected(const char *path, exp_t **out)
{
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(2); }
    char line[256]; int cap = 1024, n = 0; exp_t *a = malloc(sizeof(exp_t) * cap);
    if (!fgets(line, sizeof line, f)) exit(2);
    while (fgets(line, sizeof line, f)) {
        if (n == cap) { cap *= 2; a = realloc(a, sizeof(exp_t) * cap); }
        exp_t *e = &a[n++];
        sscanf(line, "%d,%d,%d,%d,%d,%d,%d,%lf", &e->run, &e->n, &e->decided, &e->positive,
               &e->alarm, &e->panel, &e->kind, &e->score);
    }
    fclose(f); *out = a; return n;
}

static int golden_test(const char *samples, const char *expected)
{
    exp_t *ex; int nex = load_expected(expected, &ex);
    FILE *f = fopen(samples, "r"); if (!f) { perror(samples); exit(2); }
    char line[512]; if (!fgets(line, sizeof line, f)) exit(2);
    te_state_t st; int cur_run = -1, ei = 0, windows = 0, bad = 0; double max_diff = 0;
    int by_run_windows[8] = {0};
    while (fgets(line, sizeof line, f)) {
        int run, ft, bp, onset; unsigned v[5], i[5];
        sscanf(line, "%d,%d,%d,%d,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u", &run, &ft, &bp, &onset,
               &v[0], &v[1], &v[2], &v[3], &v[4], &i[0], &i[1], &i[2], &i[3], &i[4]);
        if (run != cur_run) { te_init(&st); cur_run = run; }
        uint16_t vv[5], ii[5];
        for (int k = 0; k < 5; k++) { vv[k] = (uint16_t)v[k]; ii[k] = (uint16_t)i[k]; }
        te_result_t r;
        if (te_push(&st, vv, ii, &r)) {
            if (ei >= nex) { printf("FAIL: more windows than expected\n"); return 1; }
            const exp_t *e = &ex[ei++];
            int ok = (e->run == run) && (r.decided == e->decided) && (r.positive == e->positive)
                  && (r.alarm == e->alarm) && (!e->decided || (r.panel == e->panel && r.kind == e->kind));
            if (e->decided) { double d = fabs((double)r.score - e->score); if (d > max_diff) max_diff = d;
                              if (d > 1e-3) ok = 0; }
            if (!ok) { if (bad < 5) printf("  mismatch run %d window n=%d: C(dec=%d pos=%d alarm=%d panel=%d kind=%d score=%.5f) "
                       "PY(dec=%d pos=%d alarm=%d panel=%d kind=%d score=%.5f)\n", run, e->n, r.decided, r.positive,
                       r.alarm, r.panel, r.kind, r.score, e->decided, e->positive, e->alarm, e->panel, e->kind, e->score);
                       bad++; }
            windows++; by_run_windows[run & 7]++;
        }
    }
    fclose(f); free(ex);
    printf("golden vectors: %d windows compared, %d mismatches, max |score diff| = %.2e\n", windows, bad, max_diff);
    if (ei != nex) { printf("FAIL: expected %d windows, got %d\n", nex, ei); return 1; }
    return bad != 0;
}

static int bitflip_test(void)
{
    int detected = 0, repaired_ok = 0, total = 0;
    for (int copy = 0; copy < 2; copy++) {
        for (int word = 0; word < 8; word++) {          /* 6 weights + bias + crc field */
            for (int bit = 0; bit < 32; bit++) {
                te_state_t s; te_init(&s);
                te_model_t *m = copy ? &s.model.backup : &s.model.primary;
                uint32_t *p = (uint32_t *)m; p[word] ^= (1u << bit);
                total++;
                int st = te_model_check(&s);
                if (st == TE_MODEL_REPAIRED) detected++;
                if (memcmp(&s.model.primary, &s.model.backup, sizeof(te_model_t)) == 0) repaired_ok++;
            }
        }
    }
    printf("1-bit-flip test: %d flips (both copies, all 8 words x 32 bits): detected %d, fully repaired %d\n",
           total, detected, repaired_ok);
    return !(detected == total && repaired_ok == total);
}

int main(int argc, char **argv)
{
    const char *res = argc > 1 ? argv[1] : "results";
    char a[256], b[256];
    snprintf(a, sizeof a, "%s/golden_samples.csv", res);
    snprintf(b, sizeof b, "%s/golden_expected.csv", res);
    printf("sizeof(te_state_t) = %u bytes (ring buffer 2x%u + model copies)  sizeof(te_model_t) = %u bytes\n",
           (unsigned)sizeof(te_state_t), (unsigned)(TE_W * TE_NPANEL * 2), (unsigned)sizeof(te_model_t));
    int fail = golden_test(a, b);
    fail |= bitflip_test();
    printf(fail ? "RESULT: FAIL\n" : "RESULT: PASS\n");
    return fail;
}
