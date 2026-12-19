#ifndef XNOR_H
#define XNOR_H
/* XNOR/popcount path for nets whose activations are +-1 (act = sign instead of ReLU).
 *
 * Bit i of the activation vector lives in word i/64, bit i%64 (LSB first). Bit = 1 means +1.
 * Ternary weights w = (b1+b2)/2 are stored as two masks: pos (w == +1) and neg (w == -1);
 * zeros are in neither mask, so they cost nothing.
 *
 *   sum_i w_i x_i = 2 * (popcount(pos & x) - popcount(neg & x)) - (npos - nneg)
 */
#include <stdint.h>
#include "ternary.h"

typedef struct
{
    int in, out, words; /* words = ceil(in / 64) */
    uint64_t *pos;      /* out * words */
    uint64_t *neg;      /* out * words */
    int *npn;           /* per output: (#pos) - (#neg) */
    const int *bias;    /* borrowed from the Linear, may be NULL */
} PackedLinear;

int packed_linear_build(PackedLinear *p, const Linear *l); /* 0 ok, -1 error */
void packed_linear_free(PackedLinear *p);

void sign_act(int *x, int n);                                  /* x >= 0 -> +1, else -1 */
void pack_sign_bits(const int *y, int n, uint64_t *words);     /* bit set iff y[i] >= 0 */
void packed_linear_apply(const PackedLinear *p, const uint64_t *xbits, int *scores);

/* reference: conv -> sign -> int linear -> argmax (what the packed path must reproduce) */
int net_predict_sign(const Conv2d *conv, const Linear *fc,
                     const int *img, int H, int W, int *conv_buf, int *scores);
/* fast: conv -> pack sign bits -> XNOR/popcount linear -> argmax. xbits holds pl->words words. */
int net_predict_packed(const Conv2d *conv, const PackedLinear *pl,
                       const int *img, int H, int W,
                       int *conv_buf, uint64_t *xbits, int *scores);
#endif
