#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(INTPTR_MAX == INT64_MAX,
               "LLVM 19 C interface fixture requires a 64-bit native target (i64 metadata)");

/* Static-shape memrefs for the LLVM 19 native C interface. */
typedef struct {
    float *allocated;
    float *aligned;
    intptr_t offset;
    intptr_t sizes[1];
    intptr_t strides[1];
} MemRef1D;

typedef struct {
    float *allocated;
    float *aligned;
    intptr_t offset;
    intptr_t sizes[2];
    intptr_t strides[2];
} MemRef2D;

extern void _mlir_ciface_matmul_bias_relu_into(MemRef2D *lhs, MemRef2D *rhs,
                                              MemRef1D *bias, MemRef2D *dest);

int main(int argc, char **argv) {
    enum { M = 2, K = 3, N = 4, CAPACITY = 20 };
    int arg = 1;
    int offset = 0;
    int row_stride = N;
    int span = M * N;
    if (arg < argc && strcmp(argv[arg], "--padded-a") == 0) {
        offset = 2;
        row_stride = 6;
        span = CAPACITY;
        ++arg;
    } else if (arg < argc && strcmp(argv[arg], "--padded-b") == 0) {
        offset = 3;
        row_stride = 9;
        span = CAPACITY;
        ++arg;
    }
    int wrong_expected_cell = arg < argc && strcmp(argv[arg], "--wrong-expected-cell") == 0;
    if (arg + wrong_expected_cell != argc) {
        return 2;
    }

    float lhs[M * K] = {1.0f, -2.0f, 0.5f, -3.0f, 1.0f, 2.0f};
    float rhs[K * N] = {2.0f, -1.0f, 3.0f, 0.0f, -4.0f, 2.0f, 1.0f, 5.0f,
                        1.0f, 4.0f, -2.0f, -3.0f};
    float bias[N] = {1.5f, -2.0f, 0.5f, 4.0f};
    const float sentinel = 37.0f;
    float dest[CAPACITY];
    float expected[M * N];
    for (int i = 0; i < span; ++i) {
        dest[i] = sentinel;
    }

    /* Independent reference before invoking the kernel, with exact f32 values. */
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float value = 0.0f;
            for (int k = 0; k < K; ++k) {
                value += lhs[m * K + k] * rhs[k * N + n];
            }
            value += bias[n];
            expected[m * N + n] = value > 0.0f ? value : 0.0f;
        }
    }
    if (wrong_expected_cell) {
        expected[M * N - 1] += 1.0f;
    }

    MemRef2D lhs_ref = {lhs, lhs, 0, {M, K}, {K, 1}};
    MemRef2D rhs_ref = {rhs, rhs, 0, {K, N}, {N, 1}};
    MemRef1D bias_ref = {bias, bias, 0, {N}, {1}};
    MemRef2D dest_ref = {dest, dest, offset, {M, N}, {row_stride, 1}};
    _mlir_ciface_matmul_bias_relu_into(&lhs_ref, &rhs_ref, &bias_ref, &dest_ref);

    int mismatches = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int i = m * N + n;
            float actual = dest[offset + m * row_stride + n];
            if (actual != expected[i]) {
                printf("cell [%d,%d]: expected %g, got %g\n", m, n, expected[i], actual);
                ++mismatches;
            }
        }
    }
    /* Check every prefix, inter-row gap, and suffix slot outside the result. */
    for (int i = 0; i < span; ++i) {
        int relative = i - offset;
        int in_view = relative >= 0 && relative / row_stride < M && relative % row_stride < N;
        if (!in_view && dest[i] != sentinel) {
            printf("guard [%d]: expected %g, got %g\n", i, sentinel, dest[i]);
            ++mismatches;
        }
    }
    return mismatches;
}
