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

    int *window = (int *)malloc(kernal_size * sizeof(int));
    if (window == NULL)
    {
        return;
    }

    if (Height < Kernel || Width < Kernel)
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

void testing_convnxn()
{

    int example_img[25] = {1, 2, 0, 1, 3, 0, 1, 2, 1, 0, 2, 0, 1, 3, 1, 1, 1, 0, 2, 2, 0, 3, 1, 0, 1};
    int8_t b1[9] = {1, 1, -1, 1, 1, -1, 1, 1, -1};
    int8_t b2[9] = {1, -1, -1, 1, -1, -1, 1, -1, -1};
    int out[9];
    conv2d(example_img, b1, b2, out, 5, 5, 3);

    int expected[9] = { 0, -2, -1, 0, -4,  0, 1, -1, -2 };

    int wrong = 0;

    for(int i = 0; i <9; i++){
        if(out[i] != expected[i]){
            wrong++;
        }
    }

    if(wrong == 0){
        printf("Conv Works Successfully\n");
    }
    else {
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
        printf("Encoding does not work %d is genrated vs %d\n", ans, truth);
    }
}

int main()
{
    testing_dot();
    testing_encoding();
    testing_convnxn();
    return 0;
}