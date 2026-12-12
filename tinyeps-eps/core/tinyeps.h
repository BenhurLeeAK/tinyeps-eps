/*
 * tinyeps - tiny on-board EPS (solar panel) health monitor.
 *
 * Plain C99, no dynamic memory, no libm, no HAL: the same file runs on the STM32F446RE
 * (Cortex-M4F, hardware FPU) and on a PC for testing against the Python reference.
 *
 * Input : one telemetry sample every 5 s = voltage [mV] and current [mA] of 5 solar panels.
 * Output: every TE_STRIDE samples (125 s) a verdict for the last TE_W samples (250 s):
 *         NO DECISION (eclipse / not enough sunlight) or OK / FAULT, plus an explanation
 *         (which panel, which fault type) and an alarm after 3 consecutive FAULT verdicts.
 *
 * Model (6 features -> linear score) is held in RAM twice, each copy with a CRC32.
 * te_model_check() detects any single-bit upset (CRC32 detects ALL 1-bit errors) and
 * repairs from the other copy: a cheap software defence against radiation bit flips.
 */
#ifndef TINYEPS_H
#define TINYEPS_H

#include <stdint.h>

#define TE_NPANEL      5
#define TE_W           50      /* window length [samples]                       */
#define TE_STRIDE      25      /* evaluate every TE_STRIDE samples              */
#define TE_N_FEAT      6
#define TE_DARK_MA     40      /* sunlit sample: best panel current > this [mA] */
#define TE_LIT_MIN     30      /* need >= 30 of 50 sunlit samples (60 %)        */
#define TE_ALARM_N     3       /* consecutive FAULT verdicts -> alarm           */
#define TE_V_PANEL_FAIL_MV 1000
#define TE_V_CELL_FAIL_MV  3400

enum te_kind { TE_KIND_NONE = 0, TE_KIND_PANEL_FAIL = 1, TE_KIND_CELL_FAIL = 2, TE_KIND_DEGRADED = 3 };
enum te_model_status { TE_MODEL_OK = 0, TE_MODEL_REPAIRED = 1, TE_MODEL_LOST = 2 };

typedef struct {
    float    w[TE_N_FEAT];
    float    b;
    uint32_t crc;
} te_model_t;

typedef struct {
    te_model_t primary;
    te_model_t backup;
} te_model_store_t;

typedef struct {
    uint16_t v_mv[TE_W][TE_NPANEL];
    uint16_t i_ma[TE_W][TE_NPANEL];
    uint32_t n_pushed;
    uint16_t head;          /* next slot to write */
    uint8_t  streak;
    uint8_t  protect;       /* 1 = run te_model_check() before every verdict */
    te_model_store_t model;
} te_state_t;

typedef struct {
    uint8_t  decided;       /* 0 = NO DECISION                                   */
    uint8_t  positive;      /* 1 = FAULT verdict (only if decided)               */
    uint8_t  alarm;         /* 1 = TE_ALARM_N consecutive FAULT verdicts         */
    int8_t   panel;         /* weakest panel 0..4 (+X,+Y,+Z,-X,-Z), -1 if n/a   */
    uint8_t  kind;          /* enum te_kind                                      */
    uint8_t  model_status;  /* enum te_model_status of the check done this window*/
    uint16_t max_v_mv;      /* weakest panel: window max voltage                 */
    uint16_t max_i_ma;      /* weakest panel: window max current                 */
    float    score;         /* >0 = fault                                        */
} te_result_t;

void     te_init(te_state_t *s);
void     te_model_load_default(te_state_t *s);
uint32_t te_crc32(const void *data, uint32_t len);
/* Returns TE_MODEL_OK / REPAIRED / LOST. */
int      te_model_check(te_state_t *s);
/* Push one sample. Returns 1 if a new window verdict was written to *out, else 0. */
int      te_push(te_state_t *s, const uint16_t v_mv[TE_NPANEL], const uint16_t i_ma[TE_NPANEL],
                 te_result_t *out);

extern const char *const te_panel_name[TE_NPANEL];
extern const char *const te_kind_name[4];

#endif
