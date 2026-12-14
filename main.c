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

int binary_dot(const int8_t *b, const int *x, int n) {

    int accum = 0;

    for (int i = 0; i<n; i++){
        switch (b[i]){
            case 1:
            accum += x[i];
            break;

            case -1:
            accum -= x[i];
            break;

            default:
            printf("Error in %d",x[i]);
            break;
        }
      
    }

    return accum; 

}

int main()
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
            b2[i] = rand() % 2*2 -1;
            w[i] = (b1[i]+b2[i])/2;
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
        printf("All 1000 test cases Passed");
    }

    return 0;
}