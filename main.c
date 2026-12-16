#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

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
            printf("Anomoly %d", w[i]);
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
            printf("Error in %d", x[i]);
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

    int kernal_size = Kernel * Kernel;
    int out_H = Height - Kernel + 1;
    int out_W = Width - Kernel + 1;

    if (Height < Kernel || Width < Kernel)
    {
        return;
    }

    int *window = (int *)malloc(kernal_size * sizeof(int));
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

            out[i * out_W + r] = (binary_dot(b1, window, kernal_size) + binary_dot(b2, window, kernal_size)) >> 1;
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

void testing_linear_argmax()
{
    int passed = 0;
    int total = 8;

    int8_t b1_c1[18] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1};
    int8_t b2_c1[18] = {-1, -1, -1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1};
    int x_c1[9] = {0, 0, 0, 0, 0, 0, 1, 0, 0};
    int scores1[2];

    linear(b1_c1, b2_c1, NULL, x_c1, scores1, 9, 2);
    if (scores1[0] == 1 && scores1[1] == -1 && argmax(scores1, 2) == 0)
        passed++;
    else
        printf("Fail Case 1a: got {%d, %d}, argmax %d\n", scores1[0], scores1[1], argmax(scores1, 2));

    int bias_c1[2] = {0, 3};
    linear(b1_c1, b2_c1, bias_c1, x_c1, scores1, 9, 2);
    if (scores1[0] == 1 && scores1[1] == 2 && argmax(scores1, 2) == 1)
        passed++;
    else
        printf("Fail Case 1b: got {%d, %d}, argmax %d\n", scores1[0], scores1[1], argmax(scores1, 2));

    int8_t b1_c2[6] = {1, 1, 1, -1, 1, 1};
    int8_t b2_c2[6] = {1, -1, 1, -1, 1, -1};
    int x_c2[3] = {2, -1, 4};
    int scores2[2];

    linear(b1_c2, b2_c2, NULL, x_c2, scores2, 3, 2);
    if (scores2[0] == 6 && scores2[1] == -3 && argmax(scores2, 2) == 0)
        passed++;
    else
        printf("Fail Case 2a: got {%d, %d}, argmax %d\n", scores2[0], scores2[1], argmax(scores2, 2));

    int bias_c2a[2] = {0, 5};
    linear(b1_c2, b2_c2, bias_c2a, x_c2, scores2, 3, 2);
    if (scores2[0] == 6 && scores2[1] == 2 && argmax(scores2, 2) == 0)
        passed++;
    else
        printf("Fail Case 2b: got {%d, %d}, argmax %d\n", scores2[0], scores2[1], argmax(scores2, 2));

    int bias_c2b[2] = {0, 10};
    linear(b1_c2, b2_c2, bias_c2b, x_c2, scores2, 3, 2);
    if (scores2[0] == 6 && scores2[1] == 7 && argmax(scores2, 2) == 1)
        passed++;
    else
        printf("Fail Case 2c: got {%d, %d}, argmax %d\n", scores2[0], scores2[1], argmax(scores2, 2));

    int a1[4] = {1, -1, 7, 3};
    if (argmax(a1, 4) == 2)
        passed++;
    else
        printf("Fail argmax 1: got %d\n", argmax(a1, 4));

    int a2[3] = {5, 5, 1};
    if (argmax(a2, 3) == 0)
        passed++;
    else
        printf("Fail argmax 2: got %d\n", argmax(a2, 3));

    int a3[3] = {-4, -9, -2};
    if (argmax(a3, 3) == 2)
        passed++;
    else
        printf("Fail argmax 3: got %d\n", argmax(a3, 3));

    printf("Handwritten Linear + Argmax tests: %d / %d passed\n", passed, total);
}

void testing_convnxn()
{

    int example_img[25] = {1, 2, 0, 1, 3, 0, 1, 2, 1, 0, 2, 0, 1, 3, 1, 1, 1, 0, 2, 2, 0, 3, 1, 0, 1};
    int8_t b1[9] = {1, 1, -1, 1, 1, -1, 1, 1, -1};
    int8_t b2[9] = {1, -1, -1, 1, -1, -1, 1, -1, -1};
    int out[9];
    conv2d(example_img, b1, b2, out, 5, 5, 3);

    int expected[9] = {0, -2, -1, 0, -4, 0, 1, -1, -2};

    int wrong = 0;

    for (int i = 0; i < 9; i++)
    {
        if (out[i] != expected[i])
        {
            wrong++;
        }
    }

    if (wrong == 0)
    {
        printf("Conv Works Successfully\n");
    }
    else
    {
        printf("Issues over %d places\n", wrong);
    }
}

void testing_dot()
{

    srand(67);
    int N = 1000;
    int n = 8;
    int8_t w[n];
    int x[n];
    int8_t b1[n];
    int8_t b2[n];
    int mismatch = 0;

    while (N)
    {
        for (int i = 0; i < n; i++)
        {
            b1[i] = rand() % 2 * 2 - 1;
            b2[i] = rand() % 2 * 2 - 1;
            w[i] = (b1[i] + b2[i]) / 2;
            x[i] = (rand() % 21) - 10;
        }

        int test = (binary_dot(b1, x, n) + binary_dot(b2, x, n)) / 2;
        int truth = ternary_dot_ref(w, x, n);

        if (truth != test)
        {
            printf("NO (%d != %d)\n", truth, test);
            mismatch += 1;
        }
        N -= 1;
    }
    if (mismatch == 0)
    {
        printf("All 1000 test cases Passed for Dot test\n");
    }
}

void testing_encoding()
{

    int8_t b[8] = {+1, -1, +1, +1, -1, -1, +1, -1};
    int truth = 178;
    uint8_t ans = pack8(b);
    if (truth == ans)
    {
        printf("encoding works %d is genrated vs %d\n", ans, truth);
    }
    else
    {
        printf("encoding does not work %d is genrated vs %d\n", ans, truth);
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

void testing_forward()
{
    int example_img[25] = {
        1, 2, 0, 1, 3,
        0, 1, 2, 1, 0,
        2, 0, 1, 3, 1,
        1, 1, 0, 2, 2,
        0, 3, 1, 0, 1};

    int8_t cb1[9] = {1, 1, -1, 1, 1, -1, 1, 1, -1};
    int8_t cb2[9] = {1, -1, -1, 1, -1, -1, 1, -1, -1};
    int8_t lb1[18] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1};
    int8_t lb2[18] = {-1, -1, -1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1};

    int scores[2];
    int bias[2] = {0, 3};

    int pred_no_bias = forward(example_img, 5, 5, cb1, cb2, 3, lb1, lb2, NULL, 2, scores);
    int s0_a = scores[0], s1_a = scores[1];

    int pred_with_bias = forward(example_img, 5, 5, cb1, cb2, 3, lb1, lb2, bias, 2, scores);
    int s0_b = scores[0], s1_b = scores[1];

    if (pred_no_bias == 0 && s0_a == 1 && s1_a == -1 &&
        pred_with_bias == 1 && s0_b == 1 && s1_b == 2)
    {
        printf("End-to-End Forward Pass Passed!\n");
    }
    else
    {
        printf("Forward Pass Failed!\n");
    }
}

// Making the main workings function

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

void testing_conv2d_multi()
{

    int img[9] = {1, 3, 2, 0, 4, 1, 5, 2, 6};
    int8_t b1[8] = {1, 1, 1, -1, 1, 1, -1, 1};
    int8_t b2[8] = {1, -1, -1, -1, -1, 1, -1, -1};
    int out[8];
    int expected[8] = {-3, 2, -2, -2, 3, -2, -1, -1};
    conv2d_multi(img, b1, b2, out, 3, 3, 2, 2);
    int error = 0;

    for (int i = 0; i < 8; i++)
    {
        if (out[i] != expected[i])
        {
            error = 1;
        }
    }

    if (error == 1)
    {
        printf("There is an error over the convolution\n");
    }
    else
    {
        printf("Filter Convlolution passed\n");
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

void testing_maxpool2d()
{
    int error = 0;

    int in[32] = {

        1, 3, 2, 0,
        0, 4, 1, 5,
        6, 2, 0, 8,
        3, 1, 2, 7,

        -5, -2, 9, 1,
        -8, -4, 3, 4,
        0, -1, -9, -3,
        -2, -7, -6, -4};

    int expected[8] = {
        4, 5, 6, 8,
        -2, 9, 0, -3};

    int out[8];
    maxpool2d(in,out,2,4,4,2);

    for (int i = 0; i < 8; i++)
    {
        if (out[i] != expected[i])
        {
            error = 1;
        }
    }

    if (error == 1)
    {
        printf("There is an error over the MaxPool2D\n");
    }
    else
    {
        printf("Filter MaxPooling2D passed\n");
    }
}



int main()
{
    testing_dot();
    testing_encoding();
    testing_convnxn();
    testing_linear_argmax();
    testing_forward();
    testing_conv2d_multi();
    testing_maxpool2d();
    return 0;
}