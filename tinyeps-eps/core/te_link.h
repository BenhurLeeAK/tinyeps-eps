/*
 * te_link - tiny serial protocol so a PC can stream telemetry into the detector
 * (hardware-in-the-loop). The SAME parser runs on the STM32 and in the host simulator
 * (test/host_sim.c), so the protocol and replies are tested on a PC before touching hardware.
 *
 * PC -> MCU (binary):  0xA5, cmd, payload[n], checksum        checksum = (cmd + sum(payload)) & 0xFF
 *   'D' (20 B) one sample: V0..V4 [mV], I0..I4 [mA], uint16 little-endian
 *   'R' (0)    reset detector state and reload the model
 *   'X' (1)    flip one bit of the live primary model copy (idx 0..255 = word*32+bit; words 0-5 w, 6 b, 7 crc)
 *   'P' (1)    model protection on(1)/off(0)
 *   'I' (0)    info      'T' (0) timing statistics
 * MCU -> PC (ASCII lines):
 *   W,<n>,<decided>,<positive>,<alarm>,<score_x1000>,<panel>,<kind>,<maxV_mV>,<maxI_mA>,<cycles>
 *   M,<model_status>        sent when the CRC check repaired the model (1) or similar
 *   I,<board>,<cpu_hz>,<sizeof_state>,<sizeof_model>,<version>
 *   T,<n_push>,<avg_cycles_normal>,<avg_cycles_window>,<max_cycles_window>
 *   OK | E,<code>           (E,1 bad checksum  E,2 unknown command)
 */
#ifndef TE_LINK_H
#define TE_LINK_H

#include <stdint.h>
#include "tinyeps.h"

typedef struct {
    void     (*tx)(const char *line, void *ctx);   /* send a '\n'-terminated line */
    uint32_t (*cycles)(void);                      /* free-running cycle counter (DWT->CYCCNT) or 0 */
    void     *ctx;
    uint32_t  cpu_hz;
    const char *board;
} te_link_io_t;

typedef struct {
    te_state_t st;
    te_link_io_t io;
    uint8_t  rx_state, cmd, need, got, sum;
    uint8_t  payload[24];
    uint32_t n_normal, n_window;
    uint64_t cyc_normal, cyc_window;
    uint32_t cyc_window_max;
} te_link_t;

void te_link_init(te_link_t *l, const te_link_io_t *io);
void te_link_feed(te_link_t *l, uint8_t byte);

#endif
