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

// rand() % 3 - 1 (that gives -1, 0 or 1) and x[i] with rand() % 21 - 10, for n = 8.

int main()
{
    srand(67);
    int N = 1000;
    int n = 8;
    int8_t w[n];
    int x[n];
    int mismatch = 0;

    while (N)
    {
        for (int i = 0; i < n; i++)
        {
            w[i] = (rand() % 3) - 1;
            x[i] = (rand() % 21) - 10;
        }

        int test = ternary_dot(w, x, n);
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