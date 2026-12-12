/* Host build of the firmware's serial protocol: reads binary frames on stdin, writes replies on
 * stdout. hil/hil_runner.py can talk to this exactly as it talks to the real board. */
#include <stdio.h>
#include "../core/te_link.h"

static void tx(const char *line, void *ctx) { (void)ctx; fputs(line, stdout); fflush(stdout); }
static uint32_t cyc(void) { return 0; }

int main(void)
{
    te_link_t l;
    te_link_io_t io = { tx, cyc, 0, 0, "host-sim" };
    te_link_init(&l, &io);
    int c;
    while ((c = getchar()) != EOF) te_link_feed(&l, (uint8_t)c);
    return 0;
}
