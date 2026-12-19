#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>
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

    if (!img || !b1 || !b2 || !out || Kernel <= 0 || Height < Kernel || Width < Kernel)
    {
        return; /* K <= 0 would make out_H bigger than the input and write past out */
    }

    int kernel_size = Kernel * Kernel;
    int out_H = Height - Kernel + 1;
    int out_W = Width - Kernel + 1;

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
    if (!img || !cb1 || !cb2 || !lb1 || !lb2 || !scores)
    {
        return -1; /* bias may be NULL */
    }
    if (K <= 0 || classes <= 0 || H < K || W < K)
    {
        return -1;
    }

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
    if (!img || !b1 || !b2 || !out || K <= 0 || F <= 0 || H < K || W < K)
    {
        return;
    }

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
    /* H or W not a multiple of P: the leftover rows/columns are dropped
     * (same as PyTorch's default). Reads stay in bounds because every
     * window starts at r*P and ends before out_H*P <= H. */
    if (!in || !out || C <= 0 || P <= 0 || H < P || W < P)
    {
        return;
    }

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
    /* checked up front: conv2d below returns silently on bad sizes, which
     * would leave temp uninitialised and get added into out */
    if (!in || !b1 || !b2 || !out || Cin <= 0 || F <= 0 || K <= 0 || H < K || W < K)
    {
        return;
    }

    int out_H = H - K + 1;
    int out_W = W - K + 1;
    int out_map_size = out_H * out_W;
    int in_map_size = W * H;
    int k_size = K * K;

    int *temp = (int *)calloc((size_t)out_map_size, sizeof(int));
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

int load_i32(const char *path, int32_t *buffer, size_t size_read)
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

    size_t payload = fread(buffer, sizeof(int32_t), size_read, f);
    fclose(f);

    if (payload != size_read)
    {
        return -1;
    }

    return 0;
}

int conv2d_load(Conv2d *c, int Cin, int K, int F,
                const char *b1_path, const char *b2_path,
                const char *scale_path, const char *shift_path)
{

    if (!c || Cin <= 0 || K <= 0 || F <= 0)
    {
        return -1;
    }

    c->b1 = NULL;
    c->b2 = NULL;
    c->bn.scale = NULL;
    c->bn.shift = NULL;
    c->bn.C = F;
    c->F = F;
    c->Cin = Cin;
    c->F = F;
    c->K = K;

    size_t n_w = (size_t)F * (size_t)Cin * (size_t)K * (size_t)K;
    size_t n_f = (size_t)F;

    int8_t *b1 = malloc(n_w * sizeof(int8_t));
    int8_t *b2 = malloc(n_w * sizeof(int8_t));
    int32_t *scale = malloc(n_f * sizeof(int32_t));
    int32_t *shift = malloc(n_f * sizeof(int32_t));

    /* Attach right away so conv2d_free(c) handles partial malloc failure too */
    c->b1 = b1;
    c->b2 = b2;
    c->bn.scale = scale;
    c->bn.shift = shift;

    if (!b1 || !b2 || !scale || !shift)
    {
        conv2d_free(c);
        return -1;
    }

    if (load_i8(b1_path, b1, n_w) != 0 ||
        load_i8(b2_path, b2, n_w) != 0 ||
        load_i32(scale_path, scale, n_f) != 0 ||
        load_i32(shift_path, shift, n_f) != 0)
    {
        conv2d_free(c);
        return -1;
    }

    return 0;
}

void conv2d_free(Conv2d *c)
{
    if (!c)
    {
        return;
    }

    free((void *)c->b1);
    free((void *)c->b2);
    free((void *)c->bn.scale);
    free((void *)c->bn.shift);

    c->b1 = NULL;
    c->b2 = NULL;
    c->bn.scale = NULL;
    c->bn.shift = NULL;
    c->Cin = 0;
    c->K = 0;
    c->F = 0;
    c->bn.C = 0;
}

int linear_load(Linear *l, int in, int out,
                const char *b1_path, const char *b2_path,
                const char *bias_path)
{
    if (!l || in <= 0 || out <= 0)
    {
        return -1;
    }

    l->b1 = NULL;
    l->b2 = NULL;
    l->bias = NULL;
    l->in = in;
    l->out = out;

    size_t n_w = (size_t)out * (size_t)in;
    size_t n_b = (size_t)out;

    int8_t *b1 = malloc(n_w * sizeof(int8_t));
    int8_t *b2 = malloc(n_w * sizeof(int8_t));
    int32_t *bias = NULL;
    if (bias_path != NULL)
    {
        bias = malloc(n_b * sizeof(int32_t));
    }

    /* Attach right away so linear_free(l) handles partial malloc failure too */
    l->b1 = b1;
    l->b2 = b2;
    l->bias = bias;

    if (!b1 || !b2 || (bias_path != NULL && !bias))
    {
        linear_free(l);
        return -1;
    }

    if (load_i8(b1_path, b1, n_w) != 0 ||
        load_i8(b2_path, b2, n_w) != 0 ||
        (bias_path != NULL && load_i32(bias_path, bias, n_b) != 0))
    {
        linear_free(l);
        return -1;
    }

    return 0;
}

void linear_free(Linear *l)
{
    if (!l)
    {
        return;
    }

    free((void *)l->b1);
    free((void *)l->b2);
    free((void *)l->bias);

    l->b1 = NULL;
    l->b2 = NULL;
    l->bias = NULL;
    l->in = 0;
    l->out = 0;
}

int read_be32(FILE *f, uint32_t *out)
{

    if (!f || !out)
    {
        return -1;
    }

    uint8_t buffer[4];
    if (fread(buffer, 1, 4, f) != 4)
    {
        return -1;
    }

    *out = ((uint32_t)buffer[0] << 24) | ((uint32_t)buffer[1] << 16) | ((uint32_t)buffer[2] << 8) | (uint32_t)buffer[3];
    return 0;
}

int mnist_read_image_header(FILE *f, uint32_t *count, uint32_t *rows, uint32_t *cols)
{
    if (!f || !count || !rows || !cols)
    {
        return -1;
    }

    uint32_t magic, n, r, c;

    if (read_be32(f, &magic) != 0 ||
        read_be32(f, &n) != 0 ||
        read_be32(f, &r) != 0 ||
        read_be32(f, &c) != 0)
    {
        return -1;
    }

    if (magic != MNIST_IMAGES_MAGIC)
    {
        return -1;
    }
    if (r == 0 || c == 0)
    {
        return -1;
    }

    *count = n;
    *rows = r;
    *cols = c;
    return 0;
}

int mnist_read_label_header(FILE *f, uint32_t *count)
{
    if (!f || !count)
    {
        return -1;
    }

    uint32_t magic, n;

    if (read_be32(f, &magic) != 0 ||
        read_be32(f, &n) != 0)
    {
        return -1;
    }

    if (magic != MNIST_LABELS_MAGIC)
    {
        return -1;
    }

    *count = n;
    return 0;
}

int mnist_read_image(FILE *f, int *out, size_t n_pixels)
{
    if (!f || !out)
    {
        return -1;
    }

    for (size_t i = 0; i < n_pixels; i++)
    {
        int c = fgetc(f);
        if (c == EOF)
        {
            return -1;
        }
        out[i] = c;
    }

    return 0;
}

int mnist_read_label(FILE *f)
{
    if (!f)
    {
        return -1;
    }

    int c = fgetc(f);
    if (c == EOF || c > 9)
    {
        return -1;
    }

    return c;
}

int net_predict(const Conv2d *conv, const Linear *fc,
                const int *img, int H, int W,
                int *conv_buf, int *scores)
{
    if (!conv || !fc || !img || !conv_buf || !scores)
    {
        return -1;
    }

    if (conv->Cin <= 0 || conv->K <= 0 || conv->F <= 0 || fc->out <= 0)
    {
        return -1;
    }

    if (H < conv->K || W < conv->K)
    {
        return -1;
    }

    if (conv->bn.C != conv->F)
    {
        return -1;
    }

    int out_H = H - conv->K + 1;
    int out_W = W - conv->K + 1;
    int flat_n = conv->F * out_H * out_W;

    if (fc->in != flat_n)
    {
        return -1;
    }

    conv2d_apply(conv, img, conv_buf, H, W);
    relu(conv_buf, flat_n);
    linear_apply(fc, conv_buf, scores);

    return argmax(scores, fc->out);
}

int mnist_accuracy(const char *img_path, const char *lbl_path,
                   const Conv2d *conv, const Linear *fc,
                   uint32_t limit, uint32_t *correct, uint32_t *total)
{
    if (!img_path || !lbl_path || !conv || !fc || !correct || !total)
    {
        return -1;
    }

    if (conv->Cin != 1 || conv->K <= 0 || conv->F <= 0 ||
        conv->bn.C != conv->F || fc->out <= 0 || fc->in <= 0)
    {
        return -1;
    }

    int rc = -1;
    FILE *fi = NULL, *fl = NULL;
    int *img_buf = NULL, *conv_buf = NULL, *scores = NULL;

    fi = fopen(img_path, "rb");
    if (!fi)
    {
        goto cleanup;
    }

    fl = fopen(lbl_path, "rb");
    if (!fl)
    {
        goto cleanup;
    }

    uint32_t img_count = 0, rows = 0, cols = 0, lbl_count = 0;
    if (mnist_read_image_header(fi, &img_count, &rows, &cols) != 0 ||
        mnist_read_label_header(fl, &lbl_count) != 0)
    {
        goto cleanup;
    }

    if (img_count != lbl_count)
    {
        goto cleanup;
    }

    if (rows < (uint32_t)conv->K || cols < (uint32_t)conv->K ||
        rows > (uint32_t)INT_MAX || cols > (uint32_t)INT_MAX)
    {
        goto cleanup;
    }

    uint32_t out_H = rows - (uint32_t)conv->K + 1u;
    uint32_t out_W = cols - (uint32_t)conv->K + 1u;

    /* Overflow-safe buffer size math */
    if ((size_t)rows > SIZE_MAX / (size_t)cols)
    {
        goto cleanup;
    }
    size_t n_pixels = (size_t)rows * (size_t)cols;

    if ((size_t)out_H > SIZE_MAX / (size_t)out_W)
    {
        goto cleanup;
    }
    size_t hw = (size_t)out_H * (size_t)out_W;

    if ((size_t)conv->F > SIZE_MAX / hw)
    {
        goto cleanup;
    }
    size_t flat_n = (size_t)conv->F * hw;

    if ((size_t)fc->in != flat_n)
    {
        goto cleanup;
    }

    if (n_pixels > SIZE_MAX / sizeof(int) ||
        flat_n > SIZE_MAX / sizeof(int) ||
        (size_t)fc->out > SIZE_MAX / sizeof(int))
    {
        goto cleanup;
    }

    img_buf = calloc(n_pixels, sizeof(int));
    conv_buf = calloc(flat_n, sizeof(int));
    scores = calloc((size_t)fc->out, sizeof(int));
    if (!img_buf || !conv_buf || !scores)
    {
        goto cleanup;
    }

    uint32_t n = (limit == 0 || limit > img_count) ? img_count : limit;
    uint32_t hits = 0;

    for (uint32_t i = 0; i < n; i++)
    {
        if (mnist_read_image(fi, img_buf, n_pixels) != 0)
        {
            goto cleanup;
        }

        int lbl = mnist_read_label(fl);
        if (lbl < 0)
        {
            goto cleanup;
        }

        int pred = net_predict(conv, fc, img_buf, (int)rows, (int)cols,
                               conv_buf, scores);
        if (pred < 0)
        {
            goto cleanup;
        }

        if (pred == lbl)
        {
            hits++;
        }
    }

    *correct = hits;
    *total = n;
    rc = 0;

cleanup:
    free(scores);
    free(conv_buf);
    free(img_buf);
    if (fl)
    {
        fclose(fl);
    }
    if (fi)
    {
        fclose(fi);
    }
    return rc;
}
