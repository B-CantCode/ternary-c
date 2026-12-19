/* Run the exported net over an MNIST file with the C code, report accuracy,
 * and optionally dump every image's 10 int32 scores so Python can compare them.
 *
 *   gcc -Wall -Wextra -O2 -mpopcnt ternary.c xnor.c fastconv.c mnist_run.c -o mnist_run
 *   mnist_run weights images.idx labels.idx [scores_c.bin|-] [packed|fast]
 *   packed = XNOR/popcount linear layer (sign-activation weights only, meta act = 1)
 *   fast   = merged-plane conv + (XNOR linear if act = 1, int linear otherwise)
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include "ternary.h"
#include "xnor.h"
#include "fastconv.h"

static void path_join(char *dst, size_t n, const char *dir, const char *name)
{
    snprintf(dst, n, "%s/%s", dir, name);
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        fprintf(stderr, "usage: %s weights_dir images.idx labels.idx [scores_out.bin|-] [packed|fast]\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    char p[512], q[512], r[512], s[512];

    int F, K, in, classes, log2S, act = 0;
    path_join(p, sizeof p, dir, "meta.txt");
    FILE *meta = fopen(p, "r");
    int got = meta ? fscanf(meta, "%d %d %d %d %d %d", &F, &K, &in, &classes, &log2S, &act) : 0;
    if (got < 5) /* 5 numbers = old files without the act flag (ReLU) */
    {
        fprintf(stderr, "cannot read %s\n", p);
        return 1;
    }
    fclose(meta);

    Conv2d conv;
    Linear fc;
    path_join(p, sizeof p, dir, "conv_b1.bin");
    path_join(q, sizeof q, dir, "conv_b2.bin");
    path_join(r, sizeof r, dir, "conv_scale.bin");
    path_join(s, sizeof s, dir, "conv_shift.bin");
    if (conv2d_load(&conv, 1, K, F, p, q, r, s) != 0)
    {
        fprintf(stderr, "conv2d_load failed\n");
        return 1;
    }
    path_join(p, sizeof p, dir, "fc_b1.bin");
    path_join(q, sizeof q, dir, "fc_b2.bin");
    path_join(r, sizeof r, dir, "fc_bias.bin");
    if (linear_load(&fc, in, classes, p, q, r) != 0)
    {
        fprintf(stderr, "linear_load failed\n");
        conv2d_free(&conv);
        return 1;
    }

    FILE *fi = fopen(argv[2], "rb");
    FILE *fl = fopen(argv[3], "rb");
    FILE *fo = (argc > 4 && strcmp(argv[4], "-") != 0) ? fopen(argv[4], "wb") : NULL;
    int fast = (argc > 5 && strcmp(argv[5], "fast") == 0);
    int packed = (argc > 5 && strcmp(argv[5], "packed") == 0) || (fast && act);
    TernaryConv tc;
    memset(&tc, 0, sizeof tc);
    PackedLinear pl;
    memset(&pl, 0, sizeof pl);
    uint64_t *xbits = NULL;
    uint32_t n_img, rows, cols, n_lbl;
    int rc = 1;
    int *img = NULL, *buf = NULL, *scores = NULL;
    if (packed && !act)
    {
        fprintf(stderr, "packed needs sign-activation weights (meta act = 1)\n");
        goto done;
    }
    if (packed && packed_linear_build(&pl, &fc) != 0)
    {
        fprintf(stderr, "packed_linear_build failed\n");
        goto done;
    }
    if (fast && tconv_build(&tc, &conv) != 0)
    {
        fprintf(stderr, "tconv_build failed\n");
        goto done;
    }
    xbits = calloc((size_t)(in + 63) / 64, sizeof(uint64_t));

    if (!fi || !fl || mnist_read_image_header(fi, &n_img, &rows, &cols) != 0 ||
        mnist_read_label_header(fl, &n_lbl) != 0 || n_img != n_lbl)
    {
        fprintf(stderr, "bad MNIST files\n");
        goto done;
    }
    int H = (int)rows, W = (int)cols;
    img = malloc((size_t)H * W * sizeof(int));
    buf = calloc((size_t)in, sizeof(int));
    scores = calloc((size_t)classes, sizeof(int));
    if (!img || !buf || !scores)
        goto done;

    uint32_t correct = 0;
    clock_t t0 = clock();
    for (uint32_t i = 0; i < n_img; i++)
    {
        int label = mnist_read_label(fl);
        if (label < 0 || mnist_read_image(fi, img, (size_t)H * W) != 0)
        {
            fprintf(stderr, "read error at image %u\n", i);
            goto done;
        }
        int pred = fast ? net_predict_fast(&tc, &fc, packed ? &pl : NULL, act, img, H, W, buf, xbits, scores)
                   : packed ? net_predict_packed(&conv, &pl, img, H, W, buf, xbits, scores)
                   : act ? net_predict_sign(&conv, &fc, img, H, W, buf, scores)
                         : net_predict(&conv, &fc, img, H, W, buf, scores);
        if (pred < 0)
        {
            fprintf(stderr, "net_predict failed at image %u\n", i);
            goto done;
        }
        if (pred == label)
            correct++;
        if (fo)
            fwrite(scores, sizeof(int), (size_t)classes, fo);
    }
    double secs = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("C accuracy [%s]: %u / %u = %.4f   (%.2f s, %.0f images/s)\n",
           fast ? (packed ? "fast conv + xnor" : "fast conv, int linear") : packed ? "xnor+popcount" : act ? "sign, int ref" : "relu", correct, n_img,
           (double)correct / n_img, secs, secs > 0 ? n_img / secs : 0.0);
    rc = 0;

done:
    if (fi)
        fclose(fi);
    if (fl)
        fclose(fl);
    if (fo)
        fclose(fo);
    free(img);
    free(buf);
    free(scores);
    free(xbits);
    tconv_free(&tc);
    packed_linear_free(&pl);
    conv2d_free(&conv);
    linear_free(&fc);
    return rc;
}
