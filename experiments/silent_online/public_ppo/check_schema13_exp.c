/* Optional release check for the specific compiler and CRT used by the actor. */
#include <stdio.h>
#include "schema13_actor.c"

#ifndef SCHEMA13_TOKEN_PANELS
#error "The specialized tail requires SCHEMA13_TOKEN_PANELS"
#endif

static int matches_exp(uint32_t bits)
{
    float x;
    memcpy(&x, &bits, sizeof(x));
    float actual = tail_exp(x);
    float expected = expf(x);
    if (memcmp(&actual, &expected, sizeof(actual)) == 0) return 1;
    fprintf(stderr, "Input 0x%08x gave %a instead of %a\n", (unsigned)bits, actual, expected);
    return 0;
}

/* A negative product rounds to -0 in row 0. The fourth row decides
   whether the old shared ReLU mask also includes channel 1, whose +0
   contribution changes that -0 to +0. Test both outcomes bit for bit. */
static int matches_down_zero(void)
{
    float a[4 * 512] = {0}, b[16 * 256] = {0}, out[4 * 256];
    __attribute__((aligned(64))) float packed[16 * 256];
    a[0] = 0x1p-100f;
    b[0] = -0x1p-100f;
    b[256] = 1.0f;
    pack_token_weights(16, 256, b, packed, 128);
    for (int active = 0; active <= 1; ++active) {
        a[3 * 512 + 1] = (float)active;
        float expected = active ? 0.0f : -0.0f;
        for (int add = 0; add <= 1; ++add) {
            memset(out, 0, sizeof(out));
            out[0] = -0.0f;
            down_panel(4, 16, a, packed, out, add);
            if (memcmp(out, &expected, sizeof(expected))) {
                fprintf(stderr, "DOWN changed zero sign (active=%d, add=%d)\n", active, add);
                return 0;
            }
        }
    }
    return 1;
}

int main(void)
{
    if (!matches_down_zero()) return 1;
    const uint32_t first = 0xb2800000u, last = 0xff7fffffu;
    if (!matches_exp(0) || !matches_exp(0x80000000u)) return 1;
    for (uint32_t i = first; i <= last; ++i) {
        if (!matches_exp(i)) return 1;
    }
    printf("%u scalar softmax inputs matched expf bit for bit\n", (unsigned)(last - first + 3));
    return 0;
}
