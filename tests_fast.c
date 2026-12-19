/* gcc -Wall -Wextra -O2 -mpopcnt ternary.c xnor.c fastconv.c tests_fast.c -o tests_fast && ./tests_fast */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fastconv.h"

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

static void rand_planes(int8_t *b, int n)
{
    for (int i = 0; i < n; i++)
        b[i] = (rand() & 1) ? 1 : -1;
}

static void test_merge(void)
{
    int8_t b1[4] = {1, 1, -1, -1}, b2[4] = {1, -1, 1, -1}, w[4];
    merge_planes(b1, b2, w, 4);
    CHECK(w[0] == 1 && w[1] == 0 && w[2] == 0 && w[3] == -1);
    merge_planes(NULL, b2, w, 4); /* must not crash */
}

static void test_single(int H, int W, int K)
{
    int n = K * K, oh = H - K + 1, ow = W - K + 1;
    int8_t *b1 = malloc(n), *b2 = malloc(n), *w = malloc(n);
    int *img = malloc(sizeof(int) * H * W);
    int *a = calloc(oh * ow, sizeof(int)), *b = calloc(oh * ow, sizeof(int)), *c = calloc(oh * ow, sizeof(int));
    rand_planes(b1, n);
    rand_planes(b2, n);
    for (int i = 0; i < H * W; i++)
        img[i] = rand() % 256;
    merge_planes(b1, b2, w, n);
    conv2d(img, b1, b2, a, H, W, K);
    conv2d_ternary(img, w, b, H, W, K);
    conv2d_ternary_taps(img, w, c, H, W, K);
    CHECK(memcmp(a, b, sizeof(int) * oh * ow) == 0);
    CHECK(memcmp(a, c, sizeof(int) * oh * ow) == 0);
    free(b1); free(b2); free(w); free(img); free(a); free(b); free(c);
}

static void test_layer(int Cin, int F, int H, int W, int K)
{
    int oh = H - K + 1, ow = W - K + 1, nw = F * Cin * K * K;
    int8_t *b1 = malloc(nw), *b2 = malloc(nw), *w = malloc(nw);
    int *in = malloc(sizeof(int) * Cin * H * W);
    int *a = calloc(F * oh * ow, sizeof(int)), *b = calloc(F * oh * ow, sizeof(int));
    int *sc = malloc(sizeof(int) * F), *sh = malloc(sizeof(int) * F);
    rand_planes(b1, nw);
    rand_planes(b2, nw);
    for (int i = 0; i < Cin * H * W; i++)
        in[i] = rand() % 256;
    for (int f = 0; f < F; f++)
    {
        sc[f] = rand() % 50 - 25;
        sh[f] = rand() % 1000 - 500;
    }
    merge_planes(b1, b2, w, nw);

    conv2d_layer(in, b1, b2, a, Cin, H, W, K, F);
    memset(b, 0x7f, sizeof(int) * F * oh * ow); /* garbage: the fast path must overwrite, not accumulate */
    conv2d_ternary_layer(in, w, b, Cin, H, W, K, F);
    CHECK(memcmp(a, b, sizeof(int) * F * oh * ow) == 0);

    /* with BatchNorm: Conv2d + conv2d_apply vs TernaryConv + tconv_apply */
    Conv2d c = {Cin, K, F, b1, b2, {F, sc, sh}};
    TernaryConv t;
    CHECK(tconv_build(&t, &c) == 0);
    conv2d_apply(&c, in, a, H, W);
    memset(b, 0x7f, sizeof(int) * F * oh * ow);
    tconv_apply(&t, in, b, H, W);
    CHECK(memcmp(a, b, sizeof(int) * F * oh * ow) == 0);
    tconv_free(&t);
    CHECK(t.w == NULL);

    free(b1); free(b2); free(w); free(in); free(a); free(b); free(sc); free(sh);
}

int main(void)
{
    srand(2026);
    test_merge();
    int shapes[][3] = {{3, 3, 3}, {3, 3, 1}, {4, 5, 2}, {5, 7, 3}, {7, 5, 3}, {28, 28, 3}, {28, 28, 5}, {9, 9, 9}};
    for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0]; s++)
        for (int rep = 0; rep < 10; rep++)
            test_single(shapes[s][0], shapes[s][1], shapes[s][2]);
    test_layer(1, 8, 28, 28, 3);
    test_layer(3, 4, 10, 12, 3);
    test_layer(2, 5, 6, 6, 2);

    /* guards: nothing should crash or write */
    int8_t w[9] = {0};
    int img[4] = {0}, out[4] = {7, 7, 7, 7};
    conv2d_ternary(img, w, out, 2, 2, 3); /* K > H */
    conv2d_ternary_taps(NULL, w, out, 4, 4, 3);
    conv2d_ternary_layer(img, w, out, 0, 2, 2, 1, 1);
    CHECK(out[0] == 7 && out[3] == 7);
    TernaryConv t0;
    CHECK(tconv_build(&t0, NULL) == -1);
    tconv_free(NULL);

    if (fails == 0)
        printf("ALL FAST-CONV TESTS PASSED\n");
    return fails != 0;
}
