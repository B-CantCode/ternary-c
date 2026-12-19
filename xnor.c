#include <stdlib.h>
#include "xnor.h"

static inline int popcount64(uint64_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x); /* compile with -mpopcnt (or -march=native) for the hardware instruction */
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
#endif
}

int packed_linear_build(PackedLinear *p, const Linear *l)
{
    if (!p || !l || !l->b1 || !l->b2 || l->in <= 0 || l->out <= 0)
    {
        return -1;
    }
    p->in = l->in;
    p->out = l->out;
    p->words = (l->in + 63) / 64;
    p->bias = l->bias;
    p->pos = calloc((size_t)p->out * (size_t)p->words, sizeof(uint64_t));
    p->neg = calloc((size_t)p->out * (size_t)p->words, sizeof(uint64_t));
    p->npn = calloc((size_t)p->out, sizeof(int));
    if (!p->pos || !p->neg || !p->npn)
    {
        packed_linear_free(p);
        return -1;
    }
    for (int o = 0; o < l->out; o++)
    {
        for (int i = 0; i < l->in; i++)
        {
            int w = (l->b1[(size_t)o * l->in + i] + l->b2[(size_t)o * l->in + i]) / 2; /* -1, 0, +1 */
            uint64_t bit = 1ULL << (i % 64);
            size_t at = (size_t)o * p->words + (size_t)(i / 64);
            if (w == 1)
            {
                p->pos[at] |= bit;
                p->npn[o]++;
            }
            else if (w == -1)
            {
                p->neg[at] |= bit;
                p->npn[o]--;
            }
        }
    }
    return 0;
}

void packed_linear_free(PackedLinear *p)
{
    if (!p)
    {
        return;
    }
    free(p->pos);
    free(p->neg);
    free(p->npn);
    p->pos = NULL;
    p->neg = NULL;
    p->npn = NULL;
    p->bias = NULL;
    p->in = p->out = p->words = 0;
}

void sign_act(int *x, int n)
{
    for (int i = 0; i < n; i++)
    {
        x[i] = (x[i] >= 0) ? 1 : -1;
    }
}

void pack_sign_bits(const int *y, int n, uint64_t *words)
{
    int nw = (n + 63) / 64;
    for (int w = 0; w < nw; w++)
    {
        words[w] = 0;
    }
    for (int i = 0; i < n; i++)
    {
        if (y[i] >= 0)
        {
            words[i / 64] |= 1ULL << (i % 64);
        }
    }
}

void packed_linear_apply(const PackedLinear *p, const uint64_t *xbits, int *scores)
{
    if (!p || !xbits || !scores)
    {
        return;
    }
    for (int o = 0; o < p->out; o++)
    {
        const uint64_t *pos = p->pos + (size_t)o * p->words;
        const uint64_t *neg = p->neg + (size_t)o * p->words;
        int acc = 0;
        for (int w = 0; w < p->words; w++)
        {
            acc += popcount64(pos[w] & xbits[w]) - popcount64(neg[w] & xbits[w]);
        }
        scores[o] = 2 * acc - p->npn[o] + (p->bias ? p->bias[o] : 0);
    }
}

int net_predict_sign(const Conv2d *conv, const Linear *fc,
                     const int *img, int H, int W, int *conv_buf, int *scores)
{
    if (!conv || !fc || !img || !conv_buf || !scores)
    {
        return -1;
    }
    if (conv->Cin <= 0 || conv->K <= 0 || conv->F <= 0 || fc->out <= 0 ||
        H < conv->K || W < conv->K || conv->bn.C != conv->F)
    {
        return -1;
    }
    int flat_n = conv->F * (H - conv->K + 1) * (W - conv->K + 1);
    if (fc->in != flat_n)
    {
        return -1;
    }
    conv2d_apply(conv, img, conv_buf, H, W);
    sign_act(conv_buf, flat_n);
    linear_apply(fc, conv_buf, scores);
    return argmax(scores, fc->out);
}

int net_predict_packed(const Conv2d *conv, const PackedLinear *pl,
                       const int *img, int H, int W,
                       int *conv_buf, uint64_t *xbits, int *scores)
{
    if (!conv || !pl || !img || !conv_buf || !xbits || !scores)
    {
        return -1;
    }
    if (conv->Cin <= 0 || conv->K <= 0 || conv->F <= 0 || pl->out <= 0 ||
        H < conv->K || W < conv->K || conv->bn.C != conv->F)
    {
        return -1;
    }
    int flat_n = conv->F * (H - conv->K + 1) * (W - conv->K + 1);
    if (pl->in != flat_n)
    {
        return -1;
    }
    conv2d_apply(conv, img, conv_buf, H, W);
    pack_sign_bits(conv_buf, flat_n, xbits);
    packed_linear_apply(pl, xbits, scores);
    return argmax(scores, pl->out);
}
