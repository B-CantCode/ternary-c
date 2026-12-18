#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "ternary.h"

int ternary_dot_ref(const int8_t *w, const int *x, int n)
{

    int ans = 0;
    for (int i = 0; i < n; i++)
    {
        ans += w[i] * x[i];
    }

    return ans;
}

int ternary_dot(const int8_t *w, const int *x, int n)
{

    int ans = 0;
    for (int i = 0; i < n; i++)
    {
        switch (w[i])
        {
        case 1:
            ans += x[i];
            break;

        case 0:
            break;

        case -1:
            ans -= x[i];
            break;

        default:
            printf("Anomaly %d\n", w[i]);
            break;
        }
    }

    return ans;
}

int binary_dot(const int8_t *b, const int *x, int n)
{

    int accum = 0;

    for (int i = 0; i < n; i++)
    {
        switch (b[i])
        {
        case 1:
            accum += x[i];
            break;

        case -1:
            accum -= x[i];
            break;

        default:
            printf("binary_dot: bad weight %d\n", b[i]);
            break;
        }
    }

    return accum;
}

uint8_t pack8(const int8_t *b)
{
    uint8_t package = 0;
    for (int i = 0; i < 8; i++)
    {
        uint8_t bit = (b[i] + 1) >> 1;
        package = (package << 1) | bit;
    }
    return package;
}

void conv2d(const int *img, const int8_t *b1, const int8_t *b2, int *out, int Height, int Width, int Kernel)

{

    int kernel_size = Kernel * Kernel;
    int out_H = Height - Kernel + 1;
    int out_W = Width - Kernel + 1;

    if (Height < Kernel || Width < Kernel)
    {
        return;
    }

    int *window = (int *)malloc(kernel_size * sizeof(int));
    if (window == NULL)
    {
        return;
    }

    for (int i = 0; i < out_H; i++)
    {
        for (int r = 0; r < out_W; r++)
        {

            for (int di = 0; di < Kernel; di++)
            {
                for (int dr = 0; dr < Kernel; dr++)
                {
                    window[di * Kernel + dr] = img[(di + i) * Width + (dr + r)];
                }
            }

            out[i * out_W + r] = (binary_dot(b1, window, kernel_size) + binary_dot(b2, window, kernel_size)) >> 1;
        }
    }

    free(window);
}

void linear(const int8_t *b1, const int8_t *b2, const int *bias,
            const int *x, int *scores, int in, int out)
{

    for (int i = 0; i < out; i++)
    {

        const int8_t *row_b1 = &b1[i * in];
        const int8_t *row_b2 = &b2[i * in];

        int acc = (binary_dot(row_b1, x, in) + binary_dot(row_b2, x, in)) >> 1;

        if (bias != NULL)
        {
            acc += bias[i];
        }

        scores[i] = acc;
    }
}

int argmax(const int *s, int n)
{

    int max = 0;

    for (int i = 0; i < n; i++)
    {
        if (s[max] < s[i])
            max = i;
    }

    return max;
}

void relu(int *x, int n)
{

    for (int i = 0; i < n; i++)
    {
        if (x[i] < 0)
        {
            x[i] = 0;
        }
    }
}

int forward(const int *img, int H, int W,
            const int8_t *cb1, const int8_t *cb2, int K,
            const int8_t *lb1, const int8_t *lb2, const int *bias, int classes,
            int *scores)
{
    int out_H = H - K + 1;
    int out_W = W - K + 1;
    int image_payload = out_H * out_W;

    int *out = (int *)malloc(image_payload * sizeof(int));
    if (!out)
    {
        return -1;
    }
    conv2d(img, cb1, cb2, out, H, W, K);
    relu(out, image_payload);
    linear(lb1, lb2, bias, out, scores, image_payload, classes);

    free(out);

    return argmax(scores, classes);
}

void conv2d_multi(const int *img, const int8_t *b1, const int8_t *b2,
                  int *out, int H, int W, int K, int F)
{

    int size = K * K;
    int out_H = H - K + 1;
    int out_W = W - K + 1;
    for (int f = 0; f < F; f++)
    {

        conv2d(img, b1 + f * size, b2 + f * size, out + f * (out_H * out_W), H, W, K);
    }
}

void maxpool2d(const int *in, int *out, int C, int H, int W, int P)
{
    int out_H = H / P;
    int out_W = W / P;
    int in_map_size = H * W;
    int out_map_size = out_H * out_W;

    for (int ch = 0; ch < C; ch++)
    {
        const int *in_map = in + ch * in_map_size;
        int *out_map = out + ch * out_map_size;

        for (int r = 0; r < out_H; r++)
        {
            for (int c = 0; c < out_W; c++)
            {
                int origin_H = r * P;
                int origin_W = c * P;

                int max = in_map[origin_H * W + origin_W];

                for (int dr = 0; dr < P; dr++)
                {
                    for (int dc = 0; dc < P; dc++)
                    {
                        int candidate = in_map[(origin_H + dr) * W + (origin_W + dc)];

                        if (candidate > max)
                        {
                            max = candidate;
                        }
                    }
                }
                out_map[r * out_W + c] = max;
            }
        }
    }
}

void conv2d_layer(const int *in, const int8_t *b1, const int8_t *b2,
                  int *out, int Cin, int H, int W, int K, int F)
{
    int out_H = H - K + 1;
    int out_W = W - K + 1;
    int out_map_size = out_H * out_W;
    int in_map_size = W * H;
    int k_size = K * K;

    int *temp = (int *)malloc(out_map_size * sizeof(int));
    if (!temp)
    {
        return;
    }

    for (int f = 0; f < F; f++)
    {
        int *out_map = out + f * out_map_size;

        for (int i = 0; i < out_map_size; i++)
        {
            out_map[i] = 0;
        }

        for (int ci = 0; ci < Cin; ci++)
        {
            const int *in_map = in + ci * in_map_size;
            int w_offset = (f * Cin + ci) * k_size;

            conv2d(in_map, b1 + w_offset, b2 + w_offset, temp, H, W, K);

            for (int i = 0; i < out_map_size; i++)
            {

                out_map[i] += temp[i];
            }
        }
    }

    free(temp);
}

void gap_sum(const int *in, int *out, int C, int H, int W)
{

    int in_map_size = H * W;
    for (int ch = 0; ch < C; ch++)
    {
        const int *in_map = in + ch * in_map_size;
        int sum = 0;

        for (int i = 0; i < in_map_size; i++)
        {
            sum += in_map[i];
        }

        out[ch] = sum;
    }
}

void channel_affine(int *x, const int *scale, const int *shift, int C, int H, int W)
{

    int map_size = H * W;
    for (int in_ch = 0; in_ch < C; in_ch++)
    {
        int *x_map = x + in_ch * map_size;
        int s = scale[in_ch];
        int b = shift[in_ch];

        for (int i = 0; i < map_size; i++)
        {
            x_map[i] = x_map[i] * s + b;
        }
    }
}

void affine_apply(const Affine *a, int *x, int H, int W)
{
    if (!a || !x)
    {
        return;
    }

    channel_affine(x, a->scale, a->shift, a->C, H, W);
}

void conv2d_apply(const Conv2d *c, const int *in, int *out, int H, int W)
{

    if (!c || !in || !out)
    {
        return;
    }
    if (H < c->K || W < c->K)
    {
        return;
    }
    if (c->bn.C != c->F)
        return;
    int out_H = H - c->K + 1;
    int out_W = W - c->K + 1;

    conv2d_layer(in, c->b1, c->b2, out, c->Cin, H, W, c->K, c->F);
    affine_apply(&c->bn, out, out_H, out_W);
}

void linear_apply(const Linear *l, const int *x, int *scores)
{
    if (!l || !x || !scores)
    {
        return;
    }

    linear(l->b1, l->b2, l->bias, x, scores, l->in, l->out);
}

int load_i8(const char *path, int8_t *buffer, size_t size_read)
{
    if (path == NULL || buffer == NULL)
    {
        return -1;
    }

    FILE *f = fopen(path, "rb");
    if (!f)
    {
        return -1;
    }

    size_t payload = fread(buffer, 1, size_read, f);
    fclose(f);

    if (payload != size_read)
    {
        return -1;
    }

    return 0;
}

int load_i32(const char *path, int32_t *buffer, size_t size_read){

     if (path == NULL || buffer == NULL)
    {
        return -1;
    }

    FILE *f = fopen(path, "rb");
    if (!f)
    {
        return -1;
    }

    size_t payload = fread(buffer, sizeof(int32_t), size_read, f);
    fclose(f);

    if (payload != size_read)
    {
        return -1;
    }

    return 0;
}
