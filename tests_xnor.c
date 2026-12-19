/* gcc -Wall -Wextra -O2 -mpopcnt ternary.c xnor.c tests_xnor.c -o tests_xnor && ./tests_xnor */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xnor.h"

static int fails = 0;
#define CHECK(cond)                                                   \
    do                                                                \
    {                                                                 \
        if (!(cond))                                                  \
        {                                                             \
            printf("FAIL line %d: %s\n", __LINE__, #cond);            \
            fails++;                                                  \
        }                                                             \
    } while (0)

static void random_case(int in, int out, int with_bias)
{
    int8_t *b1 = malloc((size_t)in * out), *b2 = malloc((size_t)in * out);
    int *bias = malloc(sizeof(int) * out), *x = malloc(sizeof(int) * in);
    int *s_ref = malloc(sizeof(int) * out), *s_pk = malloc(sizeof(int) * out);
    uint64_t *xb = calloc((size_t)(in + 63) / 64, sizeof(uint64_t));
    for (int i = 0; i < in * out; i++)
    {
        b1[i] = (rand() & 1) ? 1 : -1;
        b2[i] = (rand() & 1) ? 1 : -1;
    }
    for (int o = 0; o < out; o++)
        bias[o] = rand() % 201 - 100;
    for (int i = 0; i < in; i++)
        x[i] = (rand() % 2001) - 1000; /* any sign, includes zeros sometimes */
    x[0] = 0;                          /* 0 must count as +1 */

    Linear l = {b1, b2, with_bias ? bias : NULL, in, out};
    PackedLinear p;
    CHECK(packed_linear_build(&p, &l) == 0);

    int *xs = malloc(sizeof(int) * in);
    memcpy(xs, x, sizeof(int) * in);
    sign_act(xs, in);
    linear_apply(&l, xs, s_ref);
    pack_sign_bits(x, in, xb);
    packed_linear_apply(&p, xb, s_pk);
    CHECK(memcmp(s_ref, s_pk, sizeof(int) * out) == 0);

    packed_linear_free(&p);
    free(b1); free(b2); free(bias); free(x); free(xs); free(s_ref); free(s_pk); free(xb);
}

int main(void)
{
    srand(12345);
    int sizes[] = {1, 2, 7, 63, 64, 65, 127, 128, 129, 1000, 5408};
    for (unsigned s = 0; s < sizeof sizes / sizeof sizes[0]; s++)
        for (int rep = 0; rep < 20; rep++)
        {
            random_case(sizes[s], 10, rep & 1);
            random_case(sizes[s], 1, 1);
        }

    /* tiny hand case: in=4, x = (+1,-1,+1,+1) bits 1011 -> word 0b1101 = 13
       w = (+1, +1, -1, 0) via b1=(1,1,-1,1) b2=(1,1,-1,-1)
       sum = 1*1 + 1*(-1) + (-1)*1 + 0 = -1 ; bias 5 -> 4 */
    int8_t hb1[4] = {1, 1, -1, 1}, hb2[4] = {1, 1, -1, -1};
    int hbias[1] = {5}, hy[4] = {7, -3, 0, 2}, hs[1];
    Linear hl = {hb1, hb2, hbias, 4, 1};
    PackedLinear hp;
    uint64_t hx[1];
    CHECK(packed_linear_build(&hp, &hl) == 0);
    pack_sign_bits(hy, 4, hx);
    CHECK(hx[0] == 13);
    packed_linear_apply(&hp, hx, hs);
    CHECK(hs[0] == 4);
    packed_linear_free(&hp);
    CHECK(hp.pos == NULL && hp.neg == NULL && hp.npn == NULL);

    /* guards */
    PackedLinear g;
    CHECK(packed_linear_build(NULL, &hl) == -1);
    CHECK(packed_linear_build(&g, NULL) == -1);
    Linear bad = {NULL, NULL, NULL, 4, 1};
    CHECK(packed_linear_build(&g, &bad) == -1);
    packed_linear_free(NULL); /* must not crash */

    if (fails == 0)
        printf("ALL XNOR TESTS PASSED\n");
    return fails != 0;
}
