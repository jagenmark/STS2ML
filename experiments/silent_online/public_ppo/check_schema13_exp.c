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

int main(void)
{
    const uint32_t first = 0xb2800000u, last = 0xc2800000u;
    if (!matches_exp(0) || !matches_exp(0x80000000u)) return 1;
    for (uint32_t i = first; i <= last; ++i) {
        if (!matches_exp(i)) return 1;
    }
    printf("%u scalar softmax inputs matched expf bit for bit\n", (unsigned)(last - first + 3));
    return 0;
}
