/* conv layer only: 1 channel -> 8 filters, 28x28, 3x3. Times the three versions.
 * gcc -O2 -mpopcnt ternary.c xnor.c fastconv.c bench_conv.c -o bench_conv && ./bench_conv */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "fastconv.h"

#define H 28
#define W 28
#define K 3
#define F 8
#define ITERS 20000

static double now(void) { return (double)clock() / CLOCKS_PER_SEC; }

int main(void)
{
    static int img[H * W], outA[F * 26 * 26], outB[F * 26 * 26], outC[F * 26 * 26];
    static int8_t b1[F * K * K], b2[F * K * K], w[F * K * K];
    srand(1);
    for (int i = 0; i < H * W; i++) img[i] = rand() % 256;
    for (int i = 0; i < F * K * K; i++) { b1[i] = (rand() & 1) ? 1 : -1; b2[i] = (rand() & 1) ? 1 : -1; }
    merge_planes(b1, b2, w, F * K * K);

    double t = now();
    for (int it = 0; it < ITERS; it++) { img[0] = it & 255; conv2d_multi(img, b1, b2, outA, H, W, K, F); }
    double ta = now() - t;

    t = now();
    for (int it = 0; it < ITERS; it++) { img[0] = it & 255; for (int f = 0; f < F; f++) conv2d_ternary(img, w + f * K * K, outB + f * 676, H, W, K); }
    double tb = now() - t;

    t = now();
    for (int it = 0; it < ITERS; it++) { img[0] = it & 255; conv2d_ternary_layer(img, w, outC, 1, H, W, K, F); }
    double tc = now() - t;

    int same = 1;
    for (int i = 0; i < F * 676; i++) if (outA[i] != outB[i] || outA[i] != outC[i]) same = 0;
    printf("outputs identical: %s\n", same ? "yes" : "NO");
    printf("old conv2d_multi (window copy + 2 binary_dots) : %6.1f us/image\n", ta / ITERS * 1e6);
    printf("step 1  merged planes, no window copy          : %6.1f us/image  (%.1fx)\n", tb / ITERS * 1e6, ta / tb);
    printf("step 2  + taps outermost (SIMD-friendly)       : %6.1f us/image  (%.1fx)\n", tc / ITERS * 1e6, ta / tc);
    return 0;
}
