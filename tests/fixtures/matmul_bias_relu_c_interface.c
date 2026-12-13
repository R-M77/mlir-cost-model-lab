#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(INTPTR_MAX == INT64_MAX,
               "LLVM 19 C interface fixture requires a 64-bit native target (i64 metadata)");

/* Dense static memrefs for the LLVM 19 native C interface. */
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
    int wrong_expected_cell = argc == 2 && strcmp(argv[1], "--wrong-expected-cell") == 0;
    if (argc != 1 && !wrong_expected_cell) {
        return 2;
    }

    enum { M = 2, K = 3, N = 4 };
    float lhs[M * K] = {1.0f, -2.0f, 0.5f, -3.0f, 1.0f, 2.0f};
    float rhs[K * N] = {2.0f, -1.0f, 3.0f, 0.0f, -4.0f, 2.0f, 1.0f, 5.0f,
                        1.0f, 4.0f, -2.0f, -3.0f};
    float bias[N] = {1.5f, -2.0f, 0.5f, 4.0f};
    float dest[M * N] = {37.0f, 37.0f, 37.0f, 37.0f, 37.0f, 37.0f, 37.0f, 37.0f};
    float expected[M * N];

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
    MemRef2D dest_ref = {dest, dest, 0, {M, N}, {N, 1}};
    _mlir_ciface_matmul_bias_relu_into(&lhs_ref, &rhs_ref, &bias_ref, &dest_ref);

    int mismatches = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int i = m * N + n;
            if (dest[i] != expected[i]) {
                printf("cell [%d,%d]: expected %g, got %g\n", m, n, expected[i], dest[i]);
                ++mismatches;
            }
        }
    }
    return mismatches;
}
