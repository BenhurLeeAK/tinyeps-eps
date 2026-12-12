#include "te_link.h"
#include <stdio.h>
#include <string.h>

#define TE_FW_VERSION "0.1"

enum { RX_HDR = 0, RX_CMD, RX_PAYLOAD, RX_SUM };

void te_link_init(te_link_t *l, const te_link_io_t *io)
{
    memset(l, 0, sizeof(*l));
    l->io = *io;
    te_init(&l->st);
}

static void say(te_link_t *l, const char *s) { l->io.tx(s, l->io.ctx); }

static int payload_len(uint8_t cmd)
{
    switch (cmd) {
    case 'D': return 20;
    case 'X': case 'P': return 1;
    case 'R': case 'I': case 'T': return 0;
    default: return -1;
    }
}

static void execute(te_link_t *l)
{
    char line[96];
    switch (l->cmd) {
    case 'D': {
        uint16_t v[5], i[5];
        for (int k = 0; k < 5; k++) {
            v[k] = (uint16_t)(l->payload[2 * k] | (l->payload[2 * k + 1] << 8));
            i[k] = (uint16_t)(l->payload[10 + 2 * k] | (l->payload[11 + 2 * k] << 8));
        }
        te_result_t r;
        uint32_t c0 = l->io.cycles();
        int got = te_push(&l->st, v, i, &r);
        uint32_t cyc = l->io.cycles() - c0;
        if (!got) { l->n_normal++; l->cyc_normal += cyc; break; }
        l->n_window++; l->cyc_window += cyc;
        if (cyc > l->cyc_window_max) l->cyc_window_max = cyc;
        if (r.model_status != TE_MODEL_OK) { snprintf(line, sizeof line, "M,%u\n", r.model_status); say(l, line); }
        long s1000 = (long)(r.score * 1000.0f + (r.score >= 0 ? 0.5f : -0.5f));
        snprintf(line, sizeof line, "W,%lu,%u,%u,%u,%ld,%d,%u,%u,%u,%lu\n",
                 (unsigned long)l->st.n_pushed, r.decided, r.positive, r.alarm, s1000,
                 (int)r.panel, r.kind, r.max_v_mv, r.max_i_ma, (unsigned long)cyc);
        say(l, line);
        break;
    }
    case 'R': { uint8_t p = l->st.protect; te_init(&l->st); l->st.protect = p;
                l->n_normal = l->n_window = 0; l->cyc_normal = l->cyc_window = 0; l->cyc_window_max = 0;
                say(l, "OK\n"); break; }
    case 'X': {
        unsigned idx = l->payload[0];
        uint32_t *words = (uint32_t *)&l->st.model.primary;
        words[idx >> 5] ^= (1u << (idx & 31));
        say(l, "OK\n"); break;
    }
    case 'P': l->st.protect = l->payload[0] ? 1 : 0; say(l, "OK\n"); break;
    case 'I':
        snprintf(line, sizeof line, "I,%s,%lu,%u,%u,%s\n", l->io.board, (unsigned long)l->io.cpu_hz,
                 (unsigned)sizeof(te_state_t), (unsigned)sizeof(te_model_t), TE_FW_VERSION);
        say(l, line); break;
    case 'T':
        snprintf(line, sizeof line, "T,%lu,%lu,%lu,%lu\n", (unsigned long)(l->n_normal + l->n_window),
                 (unsigned long)(l->n_normal ? l->cyc_normal / l->n_normal : 0),
                 (unsigned long)(l->n_window ? l->cyc_window / l->n_window : 0),
                 (unsigned long)l->cyc_window_max);
        say(l, line); break;
    }
}

void te_link_feed(te_link_t *l, uint8_t b)
{
    switch (l->rx_state) {
    case RX_HDR: if (b == 0xA5) l->rx_state = RX_CMD; break;
    case RX_CMD: {
        int n = payload_len(b);
        if (n < 0) { say(l, "E,2\n"); l->rx_state = RX_HDR; break; }
        l->cmd = b; l->need = (uint8_t)n; l->got = 0; l->sum = b;
        l->rx_state = n ? RX_PAYLOAD : RX_SUM;
        break;
    }
    case RX_PAYLOAD:
        l->payload[l->got++] = b; l->sum = (uint8_t)(l->sum + b);
        if (l->got == l->need) l->rx_state = RX_SUM;
        break;
    case RX_SUM:
        l->rx_state = RX_HDR;
        if (b != l->sum) { say(l, "E,1\n"); break; }
        execute(l);
        break;
    }
}
