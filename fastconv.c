#include <stdlib.h>
#include <string.h>
#include "fastconv.h"

void merge_planes(const int8_t *b1, const int8_t *b2, int8_t *w, int n)
{
    if (!b1 || !b2 || !w)
    {
        return;
    }
    for (int i = 0; i < n; i++)
    {
        w[i] = (int8_t)((b1[i] + b2[i]) / 2); /* (+1,+1)->+1  (-1,-1)->-1  (+1,-1)->0 */
    }
}

void conv2d_ternary(const int *img, const int8_t *w, int *out, int H, int W, int K)
{
    if (!img || !w || !out || K <= 0 || H < K || W < K)
    {
        return;
    }
    int out_H = H - K + 1, out_W = W - K + 1;

    for (int i = 0; i < out_H; i++)
    {
        for (int r = 0; r < out_W; r++)
        {
            int acc = 0;
            for (int di = 0; di < K; di++)
            {
                for (int dc = 0; dc < K; dc++)
                {
                    int wt = w[di * K + dc];
                    if (wt == 1)
                        acc += img[(i + di) * W + (r + dc)];
                    else if (wt == -1)
                        acc -= img[(i + di) * W + (r + dc)];
                }
            }
            out[i * out_W + r] = acc;
        }
    }
}

/* adds this channel's contribution into out (does NOT clear it) */
static void conv_acc_taps(const int *img, const int8_t *w, int *out, int H, int W, int K)
{
    int out_H = H - K + 1, out_W = W - K + 1;

    for (int di = 0; di < K; di++)
    {
        for (int dc = 0; dc < K; dc++)
        {
            int wt = w[di * K + dc];
            if (wt == 0)
            {
                continue; /* a zero weight is skipped for the WHOLE image, not per pixel */
            }
            for (int i = 0; i < out_H; i++)
            {
                const int *src = img + (i + di) * W + dc;
                int *dst = out + i * out_W;
                if (wt == 1)
                {
                    for (int r = 0; r < out_W; r++)
                        dst[r] += src[r];
                }
                else
                {
                    for (int r = 0; r < out_W; r++)
                        dst[r] -= src[r];
                }
            }
        }
    }
}

void conv2d_ternary_taps(const int *img, const int8_t *w, int *out, int H, int W, int K)
{
    if (!img || !w || !out || K <= 0 || H < K || W < K)
    {
        return;
    }
    memset(out, 0, sizeof(int) * (size_t)(H - K + 1) * (size_t)(W - K + 1));
    conv_acc_taps(img, w, out, H, W, K);
}

void conv2d_ternary_layer(const int *in, const int8_t *w, int *out, int Cin, int H, int W, int K, int F)
{
    if (!in || !w || !out || Cin <= 0 || F <= 0 || K <= 0 || H < K || W < K)
    {
        return;
    }
    size_t out_map = (size_t)(H - K + 1) * (size_t)(W - K + 1);
    size_t k2 = (size_t)K * K;
    for (int f = 0; f < F; f++)
    {
        int *om = out + (size_t)f * out_map;
        memset(om, 0, sizeof(int) * out_map);
        for (int ci = 0; ci < Cin; ci++)
        {
            conv_acc_taps(in + (size_t)ci * H * W, w + ((size_t)f * Cin + ci) * k2, om, H, W, K);
        }
    }
}

int tconv_build(TernaryConv *t, const Conv2d *c)
{
    if (!t || !c || !c->b1 || !c->b2 || c->Cin <= 0 || c->K <= 0 || c->F <= 0)
    {
        return -1;
    }
    size_t n = (size_t)c->F * c->Cin * c->K * c->K;
    t->w = malloc(n);
    if (!t->w)
    {
        return -1;
    }
    merge_planes(c->b1, c->b2, t->w, (int)n);
    t->Cin = c->Cin;
    t->K = c->K;
    t->F = c->F;
    t->bn = c->bn;
    return 0;
}

void tconv_free(TernaryConv *t)
{
    if (!t)
    {
        return;
    }
    free(t->w);
    t->w = NULL;
    t->Cin = t->K = t->F = 0;
    t->bn.C = 0;
    t->bn.scale = NULL;
    t->bn.shift = NULL;
}

void tconv_apply(const TernaryConv *t, const int *in, int *out, int H, int W)
{
    if (!t || !t->w || !in || !out || H < t->K || W < t->K || t->bn.C != t->F)
    {
        return;
    }
    conv2d_ternary_layer(in, t->w, out, t->Cin, H, W, t->K, t->F);
    affine_apply(&t->bn, out, H - t->K + 1, W - t->K + 1);
}

int net_predict_fast(const TernaryConv *tc, const Linear *fc, const PackedLinear *pl, int use_sign,
                     const int *img, int H, int W, int *conv_buf, uint64_t *xbits, int *scores)
{
    if (!tc || !tc->w || !img || !conv_buf || !scores || (!pl && !fc) || (pl && !xbits))
    {
        return -1;
    }
    if (tc->Cin <= 0 || tc->K <= 0 || tc->F <= 0 || H < tc->K || W < tc->K || tc->bn.C != tc->F)
    {
        return -1;
    }
    int flat_n = tc->F * (H - tc->K + 1) * (W - tc->K + 1);
    int classes = pl ? pl->out : fc->out;
    if (classes <= 0 || (pl ? pl->in : fc->in) != flat_n)
    {
        return -1;
    }

    tconv_apply(tc, img, conv_buf, H, W);
    if (pl)
    {
        pack_sign_bits(conv_buf, flat_n, xbits);
        packed_linear_apply(pl, xbits, scores);
    }
    else
    {
        if (use_sign)
            sign_act(conv_buf, flat_n);
        else
            relu(conv_buf, flat_n);
        linear_apply(fc, conv_buf, scores);
    }
    return argmax(scores, classes);
}
