#ifndef TERNARY_H
#define TERNARY_H

#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

/* IDX magic numbers: 00 00 <type 08 = unsigned byte> <number of dimensions> */
#define MNIST_IMAGES_MAGIC 2051 /* 0x00000803: bytes, 3 dims (count, rows, cols) */
#define MNIST_LABELS_MAGIC 2049 /* 0x00000801: bytes, 1 dim  (count) */

typedef struct
{
    int C;
    const int *scale;
    const int *shift;
} Affine;

typedef struct
{
    int Cin, K, F;
    const int8_t *b1;
    const int8_t *b2;
    Affine bn;
} Conv2d;

typedef struct
{
    const int8_t *b1;
    const int8_t *b2;
    const int *bias;
    int in;
    int out;
} Linear;

/* dot products */
int ternary_dot_ref(const int8_t *w, const int *x, int n);
int ternary_dot(const int8_t *w, const int *x, int n);
int binary_dot(const int8_t *b, const int *x, int n);

/* bit packing: +1 -> 1, -1 -> 0, first element in the top bit */
uint8_t pack8(const int8_t *b);

/* layers */
void conv2d(const int *img, const int8_t *b1, const int8_t *b2, int *out, int Height, int Width, int Kernel);
void conv2d_multi(const int *img, const int8_t *b1, const int8_t *b2,
                  int *out, int H, int W, int K, int F);
void maxpool2d(const int *in, int *out, int C, int H, int W, int P);
void linear(const int8_t *b1, const int8_t *b2, const int *bias,
            const int *x, int *scores, int in, int out);
void relu(int *x, int n);

/* ties go to the lowest index */
int argmax(const int *s, int n);

/* conv2d -> relu -> linear -> argmax; returns -1 on allocation failure or bad arguments */
int forward(const int *img, int H, int W,
            const int8_t *cb1, const int8_t *cb2, int K,
            const int8_t *lb1, const int8_t *lb2, const int *bias, int classes,
            int *scores);

void conv2d_layer(const int *in, const int8_t *b1, const int8_t *b2,
                  int *out, int Cin, int H, int W, int K, int F);

void gap_sum(const int *in, int *out, int C, int H, int W);
void channel_affine(int *x, const int *scale, const int *shift, int C, int H, int W);

void affine_apply(const Affine *a, int *x, int H, int W);
void conv2d_apply(const Conv2d *c, const int *in, int *out, int H, int W);
void linear_apply(const Linear *l, const int *x, int *scores);

/* below are used for reading and loading the data*/
int load_i8(const char *path, int8_t *buffer, size_t size_read);
int load_i32(const char *path, int32_t *buffer, size_t n);
int conv2d_load(Conv2d *c, int Cin, int K, int F,
                const char *b1_path, const char *b2_path,
                const char *scale_path, const char *shift_path);
void conv2d_free(Conv2d *c);

/* bias_path may be NULL: the layer then has no bias (l->bias == NULL) */
int linear_load(Linear *l, int in, int out,
                const char *b1_path, const char *b2_path,
                const char *bias_path);
void linear_free(Linear *l);
int read_be32(FILE *f, uint32_t *out);
int mnist_read_image_header(FILE *f, uint32_t *count, uint32_t *rows, uint32_t *cols);
int mnist_read_label_header(FILE *f, uint32_t *count);
int mnist_read_image(FILE *f, int *out, size_t n_pixels);
int mnist_read_label(FILE *f);
int net_predict(const Conv2d *conv, const Linear *fc,
                const int *img, int H, int W,
                int *conv_buf, int *scores);
int mnist_accuracy(const char *img_path, const char *lbl_path,
                   const Conv2d *conv, const Linear *fc,
                   uint32_t limit, uint32_t *correct, uint32_t *total);
#endif
