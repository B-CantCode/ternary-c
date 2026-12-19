#include <stdio.h>
#include <stdlib.h>
#include "ternary.h"

/* tiny helper: count failures instead of crashing on the first one */
static int failures = 0;
#define CHECK(cond, msg)                                   \
    do                                                     \
    {                                                      \
        if (!(cond))                                       \
        {                                                  \
            printf("FAIL: %s (line %d)\n", msg, __LINE__); \
            failures++;                                    \
        }                                                  \
    } while (0)

static int8_t rand_sign(void) { return (rand() & 1) ? 1 : -1; }

/* slow, obviously-correct conv used as "truth" for the random test */
static void conv_ref(const int *img, const int8_t *w, int *out, int H, int W, int K)
{
    int oh = H - K + 1, ow = W - K + 1;
    for (int i = 0; i < oh; i++)
        for (int j = 0; j < ow; j++)
        {
            int acc = 0;
            for (int di = 0; di < K; di++)
                for (int dj = 0; dj < K; dj++)
                    acc += w[di * K + dj] * img[(i + di) * W + (j + dj)];
            out[i * ow + j] = acc;
        }
}

static void testing_dot(void)
{
    srand(67);
    enum
    {
        N = 16
    };
    for (int t = 0; t < 1000; t++)
    {
        int8_t b1[N], b2[N], w[N];
        int x[N];
        for (int i = 0; i < N; i++)
        {
            b1[i] = rand_sign();
            b2[i] = rand_sign();
            w[i] = (b1[i] + b2[i]) / 2; /* planes -> ternary */
            x[i] = rand() % 21 - 10;
        }
        int ref = ternary_dot_ref(w, x, N);
        CHECK(ternary_dot(w, x, N) == ref, "ternary_dot vs ref");
        CHECK(((binary_dot(b1, x, N) + binary_dot(b2, x, N)) >> 1) == ref, "two planes vs ref");
    }
    printf("dot test done\n");
}

static void testing_encoding(void)
{
    int8_t b[8] = {1, -1, 1, 1, -1, -1, 1, -1};
    CHECK(pack8(b) == 178, "pack8 should give 178");
    printf("encoding test done\n");
}

static void testing_conv_random(void)
{
    /* the "random conv vs conv_ref" test that was parked */
    srand(67);
    for (int t = 0; t < 200; t++)
    {
        int K = 2 + rand() % 3, H = K + rand() % 6, W = K + rand() % 6;
        int oh = H - K + 1, ow = W - K + 1;
        int img[10 * 10], out[10 * 10], want[10 * 10];
        int8_t b1[16], b2[16], w[16];
        for (int i = 0; i < H * W; i++)
            img[i] = rand() % 21 - 10;
        for (int i = 0; i < K * K; i++)
        {
            b1[i] = rand_sign();
            b2[i] = rand_sign();
            w[i] = (b1[i] + b2[i]) / 2;
        }
        conv2d(img, b1, b2, out, H, W, K);
        conv_ref(img, w, want, H, W, K);
        for (int i = 0; i < oh * ow; i++)
            CHECK(out[i] == want[i], "conv2d vs conv_ref");
    }
    printf("random conv test done\n");
}

static void testing_conv_multi(void)
{
    /* 2 filters on a 3x3 image, 2x2 kernels: must equal two separate conv2d calls */
    int img[9] = {1, 3, 2, 0, 4, 1, 5, 2, 6};
    int8_t b1[8] = {1, 1, 1, -1, 1, -1, -1, 1};
    int8_t b2[8] = {1, -1, -1, -1, -1, -1, 1, 1};
    int out[8], a[4], b[4];
    conv2d_multi(img, b1, b2, out, 3, 3, 2, 2);
    conv2d(img, b1, b2, a, 3, 3, 2);
    conv2d(img, b1 + 4, b2 + 4, b, 3, 3, 2);
    for (int i = 0; i < 4; i++)
    {
        CHECK(out[i] == a[i], "filter 0");
        CHECK(out[4 + i] == b[i], "filter 1");
    }
    printf("conv multi test done\n");
}

static void testing_maxpool(void)
{
    int in[16] = {1, 4, 2, 0,
                  3, 2, 5, 1,
                  -1, 0, 7, 2,
                  2, -3, 1, 6};
    int out[4];
    maxpool2d(in, out, 1, 4, 4, 2);
    CHECK(out[0] == 4 && out[1] == 5 && out[2] == 2 && out[3] == 7, "maxpool 2x2");

    /* odd size: 3x3 with P=2 keeps only the top-left 2x2 window, leftovers dropped */
    int odd[9] = {1, 4, 9,
                  3, 2, 9,
                  9, 9, 9};
    int odd_out[1] = {0};
    maxpool2d(odd, odd_out, 1, 3, 3, 2);
    CHECK(odd_out[0] == 4, "maxpool drops leftover rows/cols");

    /* guards: bad arguments leave the output untouched */
    int g[4] = {99, 99, 99, 99};
    maxpool2d(in, g, 1, 4, 4, 0); /* P = 0 would divide by zero */
    CHECK(g[0] == 99 && g[3] == 99, "maxpool P=0 guard");
    maxpool2d(in, g, 1, 4, 4, 5); /* window bigger than the image */
    CHECK(g[0] == 99 && g[3] == 99, "maxpool P>H guard");
    maxpool2d(in, g, 0, 4, 4, 2); /* no channels */
    CHECK(g[0] == 99 && g[3] == 99, "maxpool C=0 guard");
    maxpool2d(NULL, g, 1, 4, 4, 2); /* must not crash */
    maxpool2d(in, NULL, 1, 4, 4, 2);

    printf("maxpool test done\n");
}

static void testing_linear_argmax(void)
{
    int x[3] = {2, -1, 3};
    int8_t b1[6] = {1, 1, 1, -1, -1, -1};
    int8_t b2[6] = {1, 1, 1, -1, -1, -1};
    int bias[2] = {0, 1};
    int s[2];
    linear(b1, b2, bias, x, s, 3, 2); /* w = +1,+1,+1 and -1,-1,-1 */
    CHECK(s[0] == 4 && s[1] == -3, "linear scores");
    CHECK(argmax(s, 2) == 0, "argmax");
    int tie[3] = {5, 5, 1};
    CHECK(argmax(tie, 3) == 0, "argmax tie goes to lowest index");
    int r[4] = {-2, 0, 3, -1};
    relu(r, 4);
    CHECK(r[0] == 0 && r[2] == 3 && r[3] == 0, "relu");
    printf("linear/argmax/relu test done\n");
}

static void testing_forward(void)
{
    int img[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    int8_t cb[4] = {1, 1, 1, 1}; /* both planes +1 -> w = +1: sums each 2x2 window */
    int8_t lb1[8] = {1, 1, 1, 1, -1, -1, -1, -1};
    int8_t lb2[8] = {1, 1, 1, 1, -1, -1, -1, -1};
    int scores[2];
    int c = forward(img, 3, 3, cb, cb, 2, lb1, lb2, NULL, 2, scores);
    /* conv: 12,16,24,28 -> relu same -> class0 = 80, class1 = -80 */
    CHECK(scores[0] == 80 && scores[1] == -80 && c == 0, "forward pass");

    /* guards: bad arguments return -1 and leave scores untouched */
    int keep[2] = {99, 99};
    CHECK(forward(img, 1, 1, cb, cb, 2, lb1, lb2, NULL, 2, keep) == -1, "forward H<K guard");
    CHECK(forward(img, 3, 1, cb, cb, 2, lb1, lb2, NULL, 2, keep) == -1, "forward W<K guard");
    CHECK(forward(img, 3, 3, cb, cb, 0, lb1, lb2, NULL, 2, keep) == -1, "forward K=0 guard");
    CHECK(forward(img, 3, 3, cb, cb, 2, lb1, lb2, NULL, 0, keep) == -1, "forward classes=0 guard");
    CHECK(forward(NULL, 3, 3, cb, cb, 2, lb1, lb2, NULL, 2, keep) == -1, "forward NULL img guard");
    CHECK(keep[0] == 99 && keep[1] == 99, "forward guards leave scores untouched");

    printf("forward test done\n");
}

static void testing_conv2d_layer(void)
{
    int in[18] = {
        // Channel 0 (3x3)
        1, 3, 2,
        0, 4, 1,
        5, 2, 6,

        // Channel 1 (3x3)
        2, 1, 0,
        3, 1, 4,
        0, 2, 5};

    int8_t b1[8] = {1, 1, 1, -1, 1, 1, -1, 1};
    int8_t b2[8] = {1, -1, -1, -1, -1, 1, -1, -1};

    int out[4];
    int expected[4] = {-5, 1, -1, 0};

    conv2d_layer(in, b1, b2, out, 2, 3, 3, 2, 1);

    for (int i = 0; i < 4; i++)
    {
        CHECK(out[i] == expected[i], "conv2d_layer output");
    }
    printf("conv2d_layer test done\n");
}

void testing_gap_sum()
{
    int in[8] = {
        // Channel 0 (2x2)
        1, 2,
        3, 4,

        // Channel 1 (2x2)
        -1, 0,
        5, 2};

    int out[2];
    int expected[2] = {10, 6};

    gap_sum(in, out, 2, 2, 2);

    for (int i = 0; i < 2; i++)
    {
        CHECK(out[i] == expected[i], "Global Sum testing");
    }
    printf("Global_Sum testing done \n");
}

void testing_channel_affine()
{
    // C = 2, H = 2, W = 2 (map_size = 4, total = 8)
    int x[8] = {
        // Channel 0
        1, 2,
        3, 4,

        // Channel 1
        -1, 0,
        5, 2};

    // Channel 0: x * 2 + 1
    // Channel 1: x * (-3) + 5
    int scale[2] = {2, -3};
    int shift[2] = {1, 5};

    Affine a = {
        .C = 2,
        .scale = scale,
        .shift = shift};

    int expected[8] = {
        // Channel 0: (1*2+1)=3, (2*2+1)=5, (3*2+1)=7, (4*2+1)=9
        3, 5,
        7, 9,

        // Channel 1: (-1*-3+5)=8, (0*-3+5)=5, (5*-3+5)=-10, (2*-3+5)=-1
        8, 5,
        -10, -1};

    affine_apply(&a, x, 2, 2);

    for (int i = 0; i < 8; i++)
    {
        CHECK(x[i] == expected[i], "Affine Shifting checking");
    }
    printf("Affine Checking Done\n");
}

static void testing_conv2d_apply(void)
{
    int in[18] = {
        // Channel 0 (3x3)
        1, 3, 2,
        0, 4, 1,
        5, 2, 6,

        // Channel 1 (3x3)
        2, 1, 0,
        3, 1, 4,
        0, 2, 5};

    int8_t b1[8] = {1, 1, 1, -1, 1, 1, -1, 1};
    int8_t b2[8] = {1, -1, -1, -1, -1, 1, -1, -1};

    // Affine: x * 2 + 3 on the single output channel (F = 1)
    int scale[1] = {2};
    int shift[1] = {3};

    Conv2d layer = {
        .Cin = 2,
        .K = 2,
        .F = 1,
        .b1 = b1,
        .b2 = b2,
        .bn = {
            .C = 1,
            .scale = scale,
            .shift = shift}};

    int out[4];
    // conv2d_layer gave {-5, 1, -1, 0}; applying x * 2 + 3 gives {-7, 5, 1, 3}
    int expected[4] = {-7, 5, 1, 3};

    conv2d_apply(&layer, in, out, 3, 3);

    for (int i = 0; i < 4; i++)
    {
        CHECK(out[i] == expected[i], "conv2d_apply output");
    }
    printf("conv2d_apply test done\n");
}

static void testing_linear_apply(void)
{
    int x[3] = {2, -1, 3};

    /* Row 0: b1={1, 1,-1}, b2={ 1,-1,-1} -> w={1,  0, 1*-1} = {1,  0, -1}
     * Row 1: b1={1,-1, 1}, b2={-1,-1, 1} -> w={0, -1,  1}
     */
    int8_t b1[6] = {1, 1, -1, 1, -1, 1};
    int8_t b2[6] = {1, -1, -1, -1, -1, 1};
    int bias[2] = {5, -2};

    /* 1. With bias */
    Linear fc = {
        .b1 = b1,
        .b2 = b2,
        .bias = bias,
        .in = 3,
        .out = 2};

    int s[2];
    linear_apply(&fc, x, s);
    /* raw dot: row0 = -1, row1 = 4 -> with bias: row0 = 4, row1 = 2 */
    CHECK(s[0] == 4 && s[1] == 2, "linear_apply with bias");
    CHECK(argmax(s, 2) == 0, "linear_apply argmax with bias");

    /* 2. Without bias (NULL) */
    Linear fc_nobias = {
        .b1 = b1,
        .b2 = b2,
        .bias = NULL,
        .in = 3,
        .out = 2};

    int s_nobias[2];
    linear_apply(&fc_nobias, x, s_nobias);
    CHECK(s_nobias[0] == -1 && s_nobias[1] == 4, "linear_apply NULL bias");
    CHECK(argmax(s_nobias, 2) == 1, "linear_apply argmax NULL bias");

    /* 3. NULL struct guard leaves output untouched */
    int safe[2] = {99, 99};
    linear_apply(NULL, x, safe);
    CHECK(safe[0] == 99 && safe[1] == 99, "linear_apply NULL struct guard");

    printf("linear_apply test done\n");
}

static void testing_load_i8(void)
{
    const char *path = "tmp_w.bin";
    int8_t src[6] = {1, -1, 0, 1, -1, 1};

    /* 1. Create a 6-byte binary file using "wb" */
    FILE *wf = fopen(path, "wb");
    CHECK(wf != NULL, "fopen tmp_w.bin for write");
    if (!wf)
    {
        return;
    }
    size_t written = fwrite(src, 1, 6, wf);
    fclose(wf);
    CHECK(written == 6, "fwrite 6 bytes");

    /* 2. Exact read: verify return code 0 and every byte (including -1 / 0xFF) */
    int8_t dst[6] = {0};
    int rc = load_i8(path, dst, 6);
    CHECK(rc == 0, "load_i8 exact read returns 0");
    for (int i = 0; i < 6; i++)
    {
        CHECK(dst[i] == src[i], "load_i8 byte matches");
    }

    /* 3. Short-read test: ask for 8 bytes from a 6-byte file */
    int8_t big[8] = {0};
    CHECK(load_i8(path, big, 8) == -1, "load_i8 short read returns -1");

    /* Guard checks */
    CHECK(load_i8(NULL, dst, 6) == -1, "load_i8 NULL path");
    CHECK(load_i8(path, NULL, 6) == -1, "load_i8 NULL buffer");
    CHECK(load_i8("no_such_file.bin", dst, 6) == -1, "load_i8 missing file");

    /* 4. Clean up the temp file */
    remove(path);

    printf("load_i8 test done\n");
}

static void testing_load_i32(void)
{
    const char *path = "tmp_w.bin";
    int32_t src[5] = {10, -20, 300, -400, 70000};

    /* 1. Write 5 int32_t values (20 bytes) in binary mode */
    FILE *wf = fopen(path, "wb");
    CHECK(wf != NULL, "fopen tmp_w.bin for write");
    if (!wf)
    {
        return;
    }
    size_t written = fwrite(src, sizeof(int32_t), 5, wf);
    fclose(wf);
    CHECK(written == 5, "fwrite 5 int32_t values");

    /* 2. Read them back and verify every value */
    int32_t dst[5] = {0};
    int rc = load_i32(path, dst, 5);
    CHECK(rc == 0, "load_i32 exact read returns 0");
    for (int i = 0; i < 5; i++)
    {
        CHECK(dst[i] == src[i], "load_i32 value matches");
    }

    /* 3. Short-read check: ask for 6 ints from a 5-int file */
    int32_t big[6] = {0};
    CHECK(load_i32(path, big, 6) == -1, "load_i32 short read returns -1");

    /* 4. Clean up */
    remove(path);

    printf("load_i32 test done\n");
}

static int write_tmp(const char *path, const void *data, size_t elem_size, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f)
    {
        return -1;
    }
    size_t written = fwrite(data, elem_size, n, f);
    fclose(f);
    return written == n ? 0 : -1;
}

static void testing_conv2d_load(void)
{
    int in[18] = {
        1, 3, 2,
        0, 4, 1,
        5, 2, 6,

        2, 1, 0,
        3, 1, 4,
        0, 2, 5};

    int8_t b1[8] = {1, 1, 1, -1, 1, 1, -1, 1};
    int8_t b2[8] = {1, -1, -1, -1, -1, 1, -1, -1};
    int32_t scale[1] = {2};
    int32_t shift[1] = {3};
    int expected[4] = {-7, 5, 1, 3};

    /* 1. Write the 4 tiny binary files */
    CHECK(write_tmp("tmp_b1.bin", b1, sizeof(int8_t), 8) == 0, "write tmp_b1");
    CHECK(write_tmp("tmp_b2.bin", b2, sizeof(int8_t), 8) == 0, "write tmp_b2");
    CHECK(write_tmp("tmp_scale.bin", scale, sizeof(int32_t), 1) == 0, "write tmp_scale");
    CHECK(write_tmp("tmp_shift.bin", shift, sizeof(int32_t), 1) == 0, "write tmp_shift");

    /* 2. Load -> run conv2d_apply -> check {-7, 5, 1, 3} */
    Conv2d layer;
    CHECK(conv2d_load(&layer, 2, 2, 1,
                      "tmp_b1.bin", "tmp_b2.bin",
                      "tmp_scale.bin", "tmp_shift.bin") == 0,
          "conv2d_load ok");

    int out[4] = {0};
    conv2d_apply(&layer, in, out, 3, 3);
    for (int i = 0; i < 4; i++)
    {
        CHECK(out[i] == expected[i], "conv2d_load + apply output");
    }

    conv2d_free(&layer);

    /* 3. Failure test: first 3 files exist, 4th is wrong -> must return -1 and clean up */
    CHECK(conv2d_load(&layer, 2, 2, 1,
                      "tmp_b1.bin", "tmp_b2.bin",
                      "tmp_scale.bin", "no_such_shift.bin") == -1,
          "conv2d_load bad shift returns -1");
    CHECK(layer.b1 == NULL, "conv2d_load cleanup nulled b1");

    /* 4. Remove the 4 temp files */
    remove("tmp_b1.bin");
    remove("tmp_b2.bin");
    remove("tmp_scale.bin");
    remove("tmp_shift.bin");

    printf("conv2d_load test done\n");
}

static void testing_linear_load(void)
{
    const char *p_b1 = "tmp_l_b1.bin";
    const char *p_b2 = "tmp_l_b2.bin";
    const char *p_bias = "tmp_l_bias.bin";

    /* same data as testing_linear_apply, so the answers are already known */
    int8_t b1[6] = {1, 1, -1, 1, -1, 1};
    int8_t b2[6] = {1, -1, -1, -1, -1, 1};
    int32_t bias[2] = {5, -2};
    int x[3] = {2, -1, 3};

    FILE *f = fopen(p_b1, "wb");
    CHECK(f != NULL, "fopen linear b1 for write");
    if (!f)
    {
        return;
    }
    fwrite(b1, 1, 6, f);
    fclose(f);

    f = fopen(p_b2, "wb");
    CHECK(f != NULL, "fopen linear b2 for write");
    if (!f)
    {
        remove(p_b1);
        return;
    }
    fwrite(b2, 1, 6, f);
    fclose(f);

    f = fopen(p_bias, "wb");
    CHECK(f != NULL, "fopen linear bias for write");
    if (!f)
    {
        remove(p_b1);
        remove(p_b2);
        return;
    }
    fwrite(bias, sizeof(int32_t), 2, f);
    fclose(f);

    /* 1. load with bias, run, expect {4, 2} */
    Linear l;
    CHECK(linear_load(&l, 3, 2, p_b1, p_b2, p_bias) == 0, "linear_load with bias returns 0");
    int s[2] = {0, 0};
    linear_apply(&l, x, s);
    CHECK(s[0] == 4 && s[1] == 2, "linear_load + linear_apply with bias");
    linear_free(&l);
    CHECK(l.b1 == NULL && l.b2 == NULL && l.bias == NULL, "linear_free clears pointers");

    /* 2. bias_path NULL -> no bias, expect {-1, 4} */
    CHECK(linear_load(&l, 3, 2, p_b1, p_b2, NULL) == 0, "linear_load without bias returns 0");
    CHECK(l.bias == NULL, "no bias path leaves bias NULL");
    int s2[2] = {0, 0};
    linear_apply(&l, x, s2);
    CHECK(s2[0] == -1 && s2[1] == 4, "linear_load + linear_apply no bias");
    linear_free(&l);

    /* 3. failure: bad bias path -> -1 and everything cleaned up */
    CHECK(linear_load(&l, 3, 2, p_b1, p_b2, "no_such_bias.bin") == -1, "linear_load bad bias path returns -1");
    CHECK(l.b1 == NULL && l.b2 == NULL && l.bias == NULL, "failed linear_load leaves nothing allocated");

    /* 4. failure: file too short for the sizes asked (in=4 needs 8 bytes, file has 6) */
    CHECK(linear_load(&l, 4, 2, p_b1, p_b2, p_bias) == -1, "linear_load short weight file returns -1");
    CHECK(l.b1 == NULL, "short file cleans up");

    /* 5. guards */
    CHECK(linear_load(NULL, 3, 2, p_b1, p_b2, p_bias) == -1, "linear_load NULL struct");
    CHECK(linear_load(&l, 0, 2, p_b1, p_b2, p_bias) == -1, "linear_load bad size");
    linear_free(NULL); /* must not crash */

    remove(p_b1);
    remove(p_b2);
    remove(p_bias);

    printf("linear_load test done\n");
}

static void testing_read_be32(void)
{
    const char *path = "tmp_be.bin";
    uint32_t val = 0;
    FILE *f = NULL;

    /* 1. {0x00, 0x00, 0x08, 0x03} -> 2051 (MNIST images magic number) */
    uint8_t case1[4] = {0x00, 0x00, 0x08, 0x03};
    f = fopen(path, "wb");
    CHECK(f != NULL, "fopen tmp_be.bin write case1");
    if (f)
    {
        CHECK(fwrite(case1, 1, 4, f) == 4, "fwrite case1");
        fclose(f);
    }

    f = fopen(path, "rb");
    CHECK(f != NULL, "fopen tmp_be.bin read case1");
    if (f)
    {
        CHECK(read_be32(f, &val) == 0, "read_be32 case1 rc");
        CHECK(val == 2051u, "read_be32 case1 == 2051");
        fclose(f);
    }

    /* 2. {0x00, 0x00, 0x01, 0x00} -> 256 */
    uint8_t case2[4] = {0x00, 0x00, 0x01, 0x00};
    f = fopen(path, "wb");
    CHECK(f != NULL, "fopen tmp_be.bin write case2");
    if (f)
    {
        CHECK(fwrite(case2, 1, 4, f) == 4, "fwrite case2");
        fclose(f);
    }

    f = fopen(path, "rb");
    CHECK(f != NULL, "fopen tmp_be.bin read case2");
    if (f)
    {
        val = 0;
        CHECK(read_be32(f, &val) == 0, "read_be32 case2 rc");
        CHECK(val == 256u, "read_be32 case2 == 256");
        fclose(f);
    }

    /* 3. 3-byte file -> short read, returns -1 and leaves val untouched */
    uint8_t case3[3] = {0x00, 0x00, 0x01};
    f = fopen(path, "wb");
    CHECK(f != NULL, "fopen tmp_be.bin write case3");
    if (f)
    {
        CHECK(fwrite(case3, 1, 3, f) == 3, "fwrite case3");
        fclose(f);
    }

    f = fopen(path, "rb");
    CHECK(f != NULL, "fopen tmp_be.bin read case3");
    if (f)
    {
        val = 99u;
        CHECK(read_be32(f, &val) == -1, "read_be32 short file returns -1");
        CHECK(val == 99u, "read_be32 short file leaves out untouched");
        fclose(f);
    }

    remove(path);
    printf("read_be32 test done\n");
}

static int write_hdr(const char *path, const uint8_t *buf, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f)
    {
        return -1;
    }
    size_t written = fwrite(buf, 1, n, f);
    fclose(f);
    return written == n ? 0 : -1;
}

static void testing_mnist_read_image_header(void)
{
    const char *path = "tmp_idx.bin";
    uint32_t count = 0, rows = 0, cols = 0;
    FILE *f = NULL;

    /* 1. Valid header: magic=2051, count=10000 (0x2710), rows=28 (0x1C), cols=28 */
    uint8_t valid[16] = {
        0x00, 0x00, 0x08, 0x03,
        0x00, 0x00, 0x27, 0x10,
        0x00, 0x00, 0x00, 0x1C,
        0x00, 0x00, 0x00, 0x1C};
    CHECK(write_hdr(path, valid, sizeof(valid)) == 0, "write valid header");
    f = fopen(path, "rb");
    CHECK(f != NULL, "open valid header");
    if (f)
    {
        CHECK(mnist_read_image_header(f, &count, &rows, &cols) == 0, "valid header rc");
        CHECK(count == 10000u && rows == 28u && cols == 28u, "valid header fields");
        fclose(f);
    }

    /* 2. Bad magic: 2049 (labels magic) passed to image header reader */
    uint8_t bad_magic[16] = {
        0x00, 0x00, 0x08, 0x01,
        0x00, 0x00, 0x27, 0x10,
        0x00, 0x00, 0x00, 0x1C,
        0x00, 0x00, 0x00, 0x1C};
    CHECK(write_hdr(path, bad_magic, sizeof(bad_magic)) == 0, "write bad_magic header");
    f = fopen(path, "rb");
    CHECK(f != NULL, "open bad_magic header");
    if (f)
    {
        count = 99u;
        rows = 88u;
        cols = 77u;
        CHECK(mnist_read_image_header(f, &count, &rows, &cols) == -1, "bad magic returns -1");
        CHECK(count == 99u && rows == 88u && cols == 77u, "bad magic leaves outs untouched");
        fclose(f);
    }

    /* 3a. Zero rows */
    uint8_t zero_rows[16] = {
        0x00, 0x00, 0x08, 0x03,
        0x00, 0x00, 0x27, 0x10,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x1C};
    CHECK(write_hdr(path, zero_rows, sizeof(zero_rows)) == 0, "write zero_rows header");
    f = fopen(path, "rb");
    CHECK(f != NULL, "open zero_rows header");
    if (f)
    {
        count = 99u;
        rows = 88u;
        cols = 77u;
        CHECK(mnist_read_image_header(f, &count, &rows, &cols) == -1, "zero rows returns -1");
        CHECK(count == 99u && rows == 88u && cols == 77u, "zero rows leaves outs untouched");
        fclose(f);
    }

    /* 3b. Zero cols */
    uint8_t zero_cols[16] = {
        0x00, 0x00, 0x08, 0x03,
        0x00, 0x00, 0x27, 0x10,
        0x00, 0x00, 0x00, 0x1C,
        0x00, 0x00, 0x00, 0x00};
    CHECK(write_hdr(path, zero_cols, sizeof(zero_cols)) == 0, "write zero_cols header");
    f = fopen(path, "rb");
    CHECK(f != NULL, "open zero_cols header");
    if (f)
    {
        count = 99u;
        rows = 88u;
        cols = 77u;
        CHECK(mnist_read_image_header(f, &count, &rows, &cols) == -1, "zero cols returns -1");
        CHECK(count == 99u && rows == 88u && cols == 77u, "zero cols leaves outs untouched");
        fclose(f);
    }

    /* 4. Short header: 12 bytes (missing cols) */
    uint8_t short_hdr[12] = {
        0x00, 0x00, 0x08, 0x03,
        0x00, 0x00, 0x27, 0x10,
        0x00, 0x00, 0x00, 0x1C};
    CHECK(write_hdr(path, short_hdr, sizeof(short_hdr)) == 0, "write short header");
    f = fopen(path, "rb");
    CHECK(f != NULL, "open short header");
    if (f)
    {
        count = 99u;
        rows = 88u;
        cols = 77u;
        CHECK(mnist_read_image_header(f, &count, &rows, &cols) == -1, "short header returns -1");
        CHECK(count == 99u && rows == 88u && cols == 77u, "short header leaves outs untouched");
        fclose(f);
    }

    /* NULL pointer guard */
    CHECK(mnist_read_image_header(NULL, &count, &rows, &cols) == -1, "NULL file guard");

    remove(path);
    printf("mnist_read_image_header test done\n");
}

static void testing_mnist_read_label_header(void)
{
    const char *path = "tmp_lbl.bin";

    /* magic 2049, count 5, then three label bytes 7, 2, 9 */
    uint8_t good[11] = {0, 0, 8, 1, 0, 0, 0, 5, 7, 2, 9};

    FILE *wf = fopen(path, "wb");
    CHECK(wf != NULL, "fopen tmp_lbl.bin for write");
    if (!wf)
    {
        return;
    }
    fwrite(good, 1, sizeof(good), wf);
    fclose(wf);

    /* 1. good header: count read, and the file is left sitting on the first label */
    FILE *f = fopen(path, "rb");
    CHECK(f != NULL, "fopen tmp_lbl.bin for read");
    if (!f)
    {
        remove(path);
        return;
    }
    uint32_t count = 0;
    CHECK(mnist_read_label_header(f, &count) == 0, "label header returns 0");
    CHECK(count == 5, "label header count");
    CHECK(ftell(f) == 8, "file position is just after the 8-byte header");
    int first = fgetc(f);
    CHECK(first == 7, "next byte is the first label");
    fclose(f);

    /* 2. images magic (2051) must be rejected by the label reader */
    uint8_t wrong[8] = {0, 0, 8, 3, 0, 0, 0, 5};
    wf = fopen(path, "wb");
    if (wf)
    {
        fwrite(wrong, 1, sizeof(wrong), wf);
        fclose(wf);
    }
    f = fopen(path, "rb");
    if (f)
    {
        count = 123;
        CHECK(mnist_read_label_header(f, &count) == -1, "label header rejects images magic");
        CHECK(count == 123, "count untouched on failure");
        fclose(f);
    }

    /* 3. header cut short: only 6 bytes */
    wf = fopen(path, "wb");
    if (wf)
    {
        fwrite(good, 1, 6, wf);
        fclose(wf);
    }
    f = fopen(path, "rb");
    if (f)
    {
        CHECK(mnist_read_label_header(f, &count) == -1, "label header short file returns -1");
        fclose(f);
    }

    /* 4. guards */
    CHECK(mnist_read_label_header(NULL, &count) == -1, "label header NULL file");
    f = fopen(path, "rb");
    if (f)
    {
        CHECK(mnist_read_label_header(f, NULL) == -1, "label header NULL count");
        fclose(f);
    }

    remove(path);
    printf("mnist_read_label_header test done\n");
}

static void testing_mnist_read_image_and_label(void)
{
    const char *img_path = "tmp_imgs.bin";
    const char *lbl_path = "tmp_lbls.bin";
    int img[4] = {0};

    /* 1. Write two 2x2 toy images (200 and 255 catch the signed int8_t trap) */
    uint8_t raw_pixels[8] = {10, 200, 255, 0, 1, 2, 3, 4};
    FILE *f = fopen(img_path, "wb");
    CHECK(f != NULL, "fopen tmp_imgs.bin for write");
    if (f)
    {
        CHECK(fwrite(raw_pixels, 1, 8, f) == 8, "fwrite 8 pixel bytes");
        fclose(f);
    }

    /* Read both images sequentially, then confirm EOF returns -1 */
    f = fopen(img_path, "rb");
    CHECK(f != NULL, "fopen tmp_imgs.bin for read");
    if (f)
    {
        int expect1[4] = {10, 200, 255, 0};
        int expect2[4] = {1, 2, 3, 4};

        CHECK(mnist_read_image(f, img, 4) == 0, "mnist_read_image #1 rc");
        for (int i = 0; i < 4; i++)
        {
            CHECK(img[i] == expect1[i], "mnist_read_image #1 pixel");
        }

        CHECK(mnist_read_image(f, img, 4) == 0, "mnist_read_image #2 rc");
        for (int i = 0; i < 4; i++)
        {
            CHECK(img[i] == expect2[i], "mnist_read_image #2 pixel");
        }

        CHECK(mnist_read_image(f, img, 4) == -1, "mnist_read_image #3 EOF");
        CHECK(mnist_read_image(f, NULL, 4) == -1, "mnist_read_image NULL out");
        fclose(f);
    }
    CHECK(mnist_read_image(NULL, img, 4) == -1, "mnist_read_image NULL file");

    /* 2. Write 3 toy labels, read all 3, then confirm 4th read returns -1 */
    uint8_t raw_labels[3] = {7, 2, 9};
    f = fopen(lbl_path, "wb");
    CHECK(f != NULL, "fopen tmp_lbls.bin for write");
    if (f)
    {
        CHECK(fwrite(raw_labels, 1, 3, f) == 3, "fwrite 3 label bytes");
        fclose(f);
    }

    f = fopen(lbl_path, "rb");
    CHECK(f != NULL, "fopen tmp_lbls.bin for read");
    if (f)
    {
        CHECK(mnist_read_label(f) == 7, "mnist_read_label #1 == 7");
        CHECK(mnist_read_label(f) == 2, "mnist_read_label #2 == 2");
        CHECK(mnist_read_label(f) == 9, "mnist_read_label #3 == 9");
        CHECK(mnist_read_label(f) == -1, "mnist_read_label #4 EOF");
        fclose(f);
    }
    CHECK(mnist_read_label(NULL) == -1, "mnist_read_label NULL file");

    remove(img_path);
    remove(lbl_path);
    printf("mnist_read_image/label test done\n");
}

static void testing_net_predict(void)
{
    int img[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    int8_t cb[4] = {1, 1, 1, 1};
    int scale[1] = {1};
    int shift0[1] = {0};

    int8_t lb1[8] = {1, 1, 1, 1, -1, -1, -1, -1};
    int8_t lb2[8] = {1, 1, 1, 1, -1, -1, -1, -1};

    Conv2d conv = {
        .Cin = 1,
        .K = 2,
        .F = 1,
        .b1 = cb,
        .b2 = cb,
        .bn = {
            .C = 1,
            .scale = scale,
            .shift = shift0}};

    Linear fc = {
        .b1 = lb1,
        .b2 = lb2,
        .bias = NULL,
        .in = 4,
        .out = 2};

    int conv_buf[4] = {0};
    int scores[2] = {0};

    /* 1. Baseline: shift 0 -> conv {12, 16, 24, 28} -> scores {80, -80} */
    int pred = net_predict(&conv, &fc, img, 3, 3, conv_buf, scores);
    CHECK(pred == 0 && scores[0] == 80 && scores[1] == -80, "net_predict shift 0");

    /* 2. ReLU proof: shift -14 -> conv {-2, 2, 10, 14} -> relu {0, 2, 10, 14} -> {26, -26} */
    int shift_neg[1] = {-14};
    conv.bn.shift = shift_neg;
    pred = net_predict(&conv, &fc, img, 3, 3, conv_buf, scores);
    CHECK(pred == 0 && scores[0] == 26 && scores[1] == -26, "net_predict relu with shift -14");

    /* 3. Layer mismatch: fc.in = 5 != 1 * 2 * 2 */
    fc.in = 5;
    CHECK(net_predict(&conv, &fc, img, 3, 3, conv_buf, scores) == -1, "net_predict fc.in mismatch");

    /* 4. NULL guard */
    CHECK(net_predict(NULL, &fc, img, 3, 3, conv_buf, scores) == -1, "net_predict NULL guard");

    printf("net_predict test done\n");
}

static void testing_mnist_accuracy(void)
{
    const char *img_path = "tmp_acc_img.bin";
    const char *lbl_path = "tmp_acc_lbl.bin";

    /* 1. Build 3x3 MNIST image file: magic=2051, count=3, rows=3, cols=3 */
    uint8_t img_hdr[16] = {
        0x00, 0x00, 0x08, 0x03,
        0x00, 0x00, 0x00, 0x03,
        0x00, 0x00, 0x00, 0x03,
        0x00, 0x00, 0x00, 0x03};
    uint8_t pixels[27] = {
        /* A: 1..9 */
        1, 2, 3, 4, 5, 6, 7, 8, 9,
        /* B: nine 0s */
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        /* C: nine 1s */
        1, 1, 1, 1, 1, 1, 1, 1, 1};

    FILE *f = fopen(img_path, "wb");
    CHECK(f != NULL, "fopen tmp_acc_img.bin write");
    if (f)
    {
        CHECK(fwrite(img_hdr, 1, sizeof(img_hdr), f) == sizeof(img_hdr), "write img hdr");
        CHECK(fwrite(pixels, 1, sizeof(pixels), f) == sizeof(pixels), "write 27 pixels");
        fclose(f);
    }

    /* 2. Build label file: magic=2049, count=3, labels={0, 1, 0} */
    uint8_t lbl_hdr[8] = {
        0x00, 0x00, 0x08, 0x01,
        0x00, 0x00, 0x00, 0x03};
    uint8_t labels[3] = {0, 1, 0};

    f = fopen(lbl_path, "wb");
    CHECK(f != NULL, "fopen tmp_acc_lbl.bin write");
    if (f)
    {
        CHECK(fwrite(lbl_hdr, 1, sizeof(lbl_hdr), f) == sizeof(lbl_hdr), "write lbl hdr");
        CHECK(fwrite(labels, 1, sizeof(labels), f) == sizeof(labels), "write 3 labels");
        fclose(f);
    }

    /* 3. Toy network */
    int8_t cb[4] = {1, 1, 1, 1};
    int scale[1] = {1};
    int shift[1] = {0};
    Conv2d conv = {
        .Cin = 1,
        .K = 2,
        .F = 1,
        .b1 = cb,
        .b2 = cb,
        .bn = {.C = 1, .scale = scale, .shift = shift}};

    int8_t lb1[8] = {1, 1, 1, 1, -1, -1, -1, -1};
    int8_t lb2[8] = {1, 1, 1, 1, -1, -1, -1, -1};
    int bias[2] = {0, 50};
    Linear fc = {
        .b1 = lb1,
        .b2 = lb2,
        .bias = bias,
        .in = 4,
        .out = 2};

    uint32_t correct = 0, total = 0;

    /* All 3 images (limit = 0): A right, B right, C wrong -> 2/3 */
    CHECK(mnist_accuracy(img_path, lbl_path, &conv, &fc, 0, &correct, &total) == 0,
          "mnist_accuracy limit=0 rc");
    CHECK(correct == 2u && total == 3u, "mnist_accuracy limit=0 gives 2/3");

    /* First 2 images (limit = 2): A right, B right -> 2/2 */
    CHECK(mnist_accuracy(img_path, lbl_path, &conv, &fc, 2, &correct, &total) == 0,
          "mnist_accuracy limit=2 rc");
    CHECK(correct == 2u && total == 2u, "mnist_accuracy limit=2 gives 2/2");

    /* Limit bigger than count clamps to 3 */
    CHECK(mnist_accuracy(img_path, lbl_path, &conv, &fc, 10, &correct, &total) == 0,
          "mnist_accuracy limit=10 rc");
    CHECK(correct == 2u && total == 3u, "mnist_accuracy limit=10 clamps to 2/3");

    /* Error checks: Cin != 1 and missing file leave outputs untouched */
    correct = 99u;
    total = 99u;
    conv.Cin = 3;
    CHECK(mnist_accuracy(img_path, lbl_path, &conv, &fc, 0, &correct, &total) == -1,
          "mnist_accuracy rejects Cin != 1");
    CHECK(correct == 99u && total == 99u, "mnist_accuracy keeps outs on error");
    conv.Cin = 1;

    CHECK(mnist_accuracy("no_such_img.bin", lbl_path, &conv, &fc, 0, &correct, &total) == -1,
          "mnist_accuracy missing image file");

    remove(img_path);
    remove(lbl_path);
    printf("mnist_accuracy test done\n");
}

static void testing_conv_guards(void)
{
    /* bad sizes must leave the output exactly as it was (K = 0 used to write past the end) */
    int img[16] = {0};
    int8_t w[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int out[4] = {7, 7, 7, 7};

    conv2d(img, w, w, out, 4, 4, 0);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d K=0 guard");
    conv2d(img, w, w, out, 2, 4, 3);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d H<K guard");
    conv2d(NULL, w, w, out, 4, 4, 3);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d NULL guard");

    conv2d_multi(img, w, w, out, 4, 4, 0, 1);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d_multi K=0 guard");
    conv2d_multi(img, w, w, out, 4, 4, 3, 0);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d_multi F=0 guard");

    conv2d_layer(img, w, w, out, 1, 2, 2, 3, 1);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d_layer H<K guard");
    conv2d_layer(img, w, w, out, 0, 4, 4, 3, 1);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d_layer Cin=0 guard");
    conv2d_layer(img, w, w, out, 1, 4, 4, 0, 1);
    CHECK(out[0] == 7 && out[3] == 7, "conv2d_layer K=0 guard");

    printf("conv guards test done\n");
}

int main(void)
{
    testing_dot();
    testing_encoding();
    testing_conv_random();
    testing_conv_multi();
    testing_maxpool();
    testing_linear_argmax();
    testing_forward();
    testing_conv2d_layer();
    testing_gap_sum();
    testing_channel_affine();
    testing_conv2d_apply();
    testing_linear_apply();
    testing_load_i8();
    testing_load_i32();
    testing_conv2d_load();
    testing_linear_load();
    testing_read_be32();
    testing_mnist_read_image_header();
    testing_mnist_read_label_header();
    testing_mnist_read_image_and_label();
    testing_net_predict();
    testing_mnist_accuracy();
    testing_conv_guards();
    if (failures == 0)
        printf("ALL TESTS PASSED\n");
    else
        printf("%d FAILURES\n", failures);
    return failures != 0;
}
