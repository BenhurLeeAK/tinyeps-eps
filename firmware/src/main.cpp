// TinyEPS firmware for the ST Nucleo-F446RE (Cortex-M4F @ 180 MHz).
// The PC streams simulated EPS telemetry over the ST-Link virtual COM port; the board runs the
// detector (core/tinyeps.c) and answers with one verdict line per 125 s of telemetry.
// All the logic is in ../core (tested on a PC); this file is only the hardware glue.
#include <Arduino.h>

extern "C" {
#include "te_link.h"
}

static te_link_t g_link;

static void tx_line(const char *s, void *) { Serial.print(s); }
static uint32_t cycles() { return DWT->CYCCNT; }

void setup()
{
    pinMode(LED_BUILTIN, OUTPUT);                  // LD2 (PA5): lit while the alarm is active
    Serial.begin(115200);                          // USART2 -> ST-Link VCP on Nucleo boards

    // Enable the DWT cycle counter: lets us time inference in CPU cycles
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

    te_link_io_t io = { tx_line, cycles, nullptr, (uint32_t)SystemCoreClock, "NUCLEO-F446RE" };
    te_link_init(&g_link, &io);
}

void loop()
{
    while (Serial.available() > 0)
        te_link_feed(&g_link, (uint8_t)Serial.read());
    digitalWrite(LED_BUILTIN, g_link.st.streak >= TE_ALARM_N ? HIGH : LOW);
}
