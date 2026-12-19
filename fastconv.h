#ifndef FASTCONV_H
#define FASTCONV_H
/* Faster convolution: merge the two binary planes into ONE ternary kernel once,
 * then convolve with it. Same integer results as conv2d / conv2d_layer / conv2d_apply. */
#include <stdint.h>
#include "ternary.h"
#include "xnor.h"

/* w[i] = (b1[i] + b2[i]) / 2, so every w[i] is -1, 0 or +1 */
void merge_planes(const int8_t *b1, const int8_t *b2, int8_t *w, int n);

/* step 1: your conv2d, minus the window copy and minus the two binary_dots */
void conv2d_ternary(const int *img, const int8_t *w, int *out, int H, int W, int K);

/* step 2: same answer, loops swapped (tap outermost, pixels innermost) so the inner loop is
 * one long contiguous run that the compiler can turn into SIMD. This is the one the net uses. */
void conv2d_ternary_taps(const int *img, const int8_t *w, int *out, int H, int W, int K);

/* several input channels and filters: out has F maps; w is (F, Cin, K, K) like conv2d_layer's planes */
void conv2d_ternary_layer(const int *in, const int8_t *w, int *out, int Cin, int H, int W, int K, int F);

typedef struct
{
    int Cin, K, F;
    int8_t *w; /* owned: F*Cin*K*K merged weights */
    Affine bn; /* borrowed from the Conv2d it was built from */
} TernaryConv;

int tconv_build(TernaryConv *t, const Conv2d *c); /* 0 ok, -1 error */
void tconv_free(TernaryConv *t);
void tconv_apply(const TernaryConv *t, const int *in, int *out, int H, int W); /* conv + BN */

/* conv (fast) -> activation -> linear -> argmax.
 *   pl != NULL : XNOR/popcount linear (sign activation only)
 *   pl == NULL : int linear; use_sign picks sign (1) or ReLU (0) */
int net_predict_fast(const TernaryConv *tc, const Linear *fc, const PackedLinear *pl, int use_sign,
                     const int *img, int H, int W, int *conv_buf, uint64_t *xbits, int *scores);
#endif
