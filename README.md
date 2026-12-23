# MLIR Cost Model Lab

**Explain tensor graph costs, compare fusion plans, and inspect lowering tradeoffs in pure Python.**

A Python tool with no runtime dependencies for a small, statically shaped JSON
graph vocabulary.
It validates value references and shapes, counts scalar work and logical tensor
traffic, and emits deterministic reports that can be reviewed and regression-tested.

This is an educational compiler-modeling project inspired by MLIR's values and
operations. It does not parse MLIR, compile kernels, execute graphs, or measure
hardware performance. Roofline times are idealized model estimates based on the
ceilings you supply.

## What it demonstrates

- **Graph validation and shape inference:** source-ordered values, rank-2 matmul,
  trailing-dimension broadcasting, dtype and reference checks
- **Explainable cost accounting:** per-operation and aggregate work, reads,
  writes, arithmetic intensity, and optional roofline classification
- **Liveness-aware optimization planning:** remove dead operations from the
  modeled plan and account for adjacent single-consumer elementwise fusion,
  preserving graph outputs and an unchanged baseline report
- **Lowering representations:** compare one matmul with counted scalar or
  tiled/vector templates, with assumptions and signed cost deltas in the output
- **Deterministic regression checks:** batch cases, exact JSON fixtures, case
  selection, and aggregate/per-case budget gates with nonzero failure status

## Run a reproducible example

Requires Python 3.11+. From the repository root, no installation is needed:

```bash
PYTHONPATH=src python -m cost_model --optimize examples/matmul_bias_relu.json
```

The included graph is a `2×3` by `3×4` matmul, followed by bias addition and ReLU.
At the example's synthetic target of 1,000 GFLOP/s and 100 GB/s:

| Model result | Baseline | Fusion plan |
| --- | ---: | ---: |
| Scalar work (`flops`) | 64 | 64 |
| Logical bytes read + written | 248 | 184 |
| Roofline bound | memory | memory |
| Idealized time, µs | 0.00248 | 0.00184 |

One `add_bias` → `relu` fusion removes a modeled intermediate write and read:
**64 bytes, or 25.8% of this graph's logical traffic**. No graph is executed or
rewritten, and this result is not a measured speedup. ReLU comparisons count as
one scalar operation each under the model's `flops` convention.

### Compare matmul representations

```bash
PYTHONPATH=src python -m cost_model --lower-matmul examples/matmul_lowering.json
PYTHONPATH=src python -m cost_model --lower-matmul \
  --lowering-mode tiled --tile-size 3 --vector-width 2 \
  examples/matmul_lowering.json
```

| Representation | Scalar work | Logical bytes | Counted template instances |
| --- | ---: | ---: | ---: |
| High-level matmul | 48 | 104 | 1 graph operation |
| Scalar reduction | 48 | 224 | 88 |
| Tiled/vector model | 48 | 104 | 43 |

Scalar lowering reloads both operands per reduction term. Tiled lowering assumes
**ideal global input reuse**: each input element is read once across all output
tiles. Its bytes and roofline total therefore equal the high-level model;
template counts are calculated from full tiles and the tail on each laned axis,
without enumerating tiles. For example, the four output columns split into tiles
of three and one, which contribute two and one vector groups per row at width
two. This does not establish cache feasibility, generated machine-code quality,
or runtime gains.

### Emit standalone matmul as MLIR

```bash
PYTHONPATH=src python -m cost_model --emit-mlir examples/rank3_matmul.json
PYTHONPATH=src python -m cost_model --emit-mlir examples/shared_rhs_matmul.json
```

Each command writes a raw MLIR module to stdout with a zero-filled accumulator.
The emitter accepts one standalone static `f32` matmul: two rank-2 operands
(`linalg.matmul`), two rank-3 operands with equal batch sizes
(`linalg.batch_matmul`), or `[B, M, K] × [K, N] → [B, M, N]`
(`linalg.generic`, which indexes the original rank-2 RHS for every batch).
A rank-2 LHS with a rank-3 RHS and broadcasting between rank-3 operands are not
supported. JSON analysis and `--lower-matmul` still accept only rank-2 matmul.
The emitter does not compile or run the MLIR.

To try the alternative shared-RHS form, run from the repository root in an
activated virtual environment:

```bash
python -m pip install -e '.[test]'
python -m cost_model --emit-mlir --flatten-shared-rhs examples/shared_rhs_matmul.json
```

`--flatten-shared-rhs` requires `--emit-mlir` and a shared rank-2 RHS with a
rank-3 LHS. It collapses the LHS batch and row dimensions to `[B*M, K]`, emits
one named `linalg.matmul` with the original RHS, and expands `[B*M, N]` back to
`[B, M, N]`. The `@matmul` signature is unchanged and the emitted IR has no
batched RHS tensor. `B*M` must fit in a positive signed 64-bit dimension.

### Emit matmul with a fused column-bias and ReLU epilogue

From the repository root in an activated virtual environment:

```bash
python -m pip install -e '.[test]'
python -m cost_model --emit-mlir --fuse-bias-relu examples/matmul_bias_relu.json
python -m cost_model --emit-mlir --fuse-bias-relu examples/matmul_singleton_column_bias.json
```

The flag requires `--emit-mlir` and cannot be combined with `--flatten-shared-rhs`.
It accepts only a static `f32` rank-2 matmul with two distinct matrix inputs and
a third input that is exactly a column bias of shape `[N]` or `[1, N]`, where
`N` is the RHS column count. No other bias broadcast is supported. The graph
must be `matmul → add(product, bias) → relu`, with only the ReLU result as output;
`add(bias, product)` is rejected for both bias ranks. Without this flag, the
standalone emitter still rejects these graphs.

The module zero-initializes the matmul accumulation, then adds the per-column
bias and applies ReLU in one separate `linalg.generic` over rows and columns.
The bias keeps its original rank: the epilogue reads `bias[n]` for `[N]` and
`bias[0, n]` for `[1, N]`, without flattening either input.
The epilogue uses the matmul result as its destination instead of creating a
second `tensor.empty`; only the final ReLU result is returned. This fuses only
the epilogue, not the whole kernel.

With `MLIR_LLVM19_BIN` set to the LLVM 19 `bin` directory, inspect the
bufferized example:

```bash
python -m cost_model --emit-mlir --fuse-bias-relu examples/matmul_bias_relu.json \
  | "$MLIR_LLVM19_BIN/mlir-opt" \
      '--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map'
```

With LLVM 19.1.7, this example and pass configuration produce one
`memref.alloc` operation and no `memref.copy` operations. This is an IR
operation count, not a speedup claim or a general memory guarantee.

To write into a caller-owned buffer instead, use both existing emission flags
and add `--destination-buffer`:

```bash
python -m cost_model --emit-mlir --fuse-bias-relu --destination-buffer examples/matmul_bias_relu.json
```

This emits a separate, void-returning function, `matmul_bias_relu_into`, with
four dense static `f32` memref arguments in order: LHS, RHS, column bias, and
destination. The caller provides and owns a writable identity-layout
destination of shape `[M, N]` that does not overlap any input. The kernel
overwrites its initial contents with zero before the matmul and applies bias
and ReLU after the reduction in the same buffer. The same LLVM 19.1.7 pass
above reports no `memref.alloc` or `memref.copy` in this standalone kernel.
Caller allocations are outside that count. No runtime alias checks are
provided; the default tensor-returning function is unchanged.

### Write into a padded row-major destination

Add the exact flag `--strided-destination` to `--destination-buffer` emission:

```bash
python -m cost_model --emit-mlir --fuse-bias-relu \
  --destination-buffer --strided-destination examples/matmul_bias_relu.json
```

In Python, pass `strided_destination=True` with `destination_buffer=True`.
Only the destination layout changes, to `memref<MxNxf32, strided<[?, 1], offset: ?>>`;
the inputs stay dense and `--emit-c-interface` remains optional. `M` and `N`
are static. The caller supplies a dynamic element offset `>= 0` and outer row
stride `>= N`, with an inner stride of `1`. Element `[m, n]` is at
`offset + m * row_stride + n` relative to the aligned pointer. The caller must
provide a writable backing span and valid address arithmetic for the view, and
keep the destination disjoint from the input buffers. The kernel does not
validate the descriptor, backing span, or overlap at runtime.

### Verify the emitted MLIR on a CPU

Point `MLIR_LLVM19_BIN` to the absolute `bin` directory of a trusted
LLVM 19 installation with working `mlir-opt` and `mlir-cpu-runner` executables:

```bash
MLIR_LLVM19_BIN=/path/to/llvm-19/bin python -m pytest -q tests/test_mlir_cpu_execution.py
```

The runner tests check all results against independent Python references: 16
elements for each batched form and 8 for each fused form, with both bias ranks
in tensor and dense destination modes. Each check detects two deliberately
incorrect values even when the sum is unchanged. The fused cases check both
clamped and positive outputs and include a cancellation case that distinguishes
post-reduction bias from seeding the accumulator with bias.
The destination-buffer harness pre-fills the caller's buffer with nonzero data.
With `MLIR_LLVM19_BIN` unset, pytest skips the runner cases; an explicitly
configured but unusable toolchain fails.

### Call the destination-buffer kernel from C (LLVM 19)

Add the exact flag `--emit-c-interface` to destination-buffer emission. It
adds only `llvm.emit_c_interface` to the void MLIR function for either
destination layout. LLVM 19
lowering generates `_mlir_ciface_matmul_bias_relu_into`; the emitter does not
write a wrapper itself. In Python, pass `c_interface=True` together with
`destination_buffer=True` to `emit_matmul_bias_relu_mlir`.

From the repository root in the activated environment with `.[test]` installed:

```bash
env -u PYTHONPATH python -m cost_model --emit-mlir --fuse-bias-relu \
  --destination-buffer --emit-c-interface examples/matmul_bias_relu.json

MLIR_LLVM19_BIN=/path/to/llvm-19/bin MLIR_C_ABI_TEST=1 \
  env -u PYTHONPATH python -m pytest -q \
  tests/test_mlir_cpu_execution.py::test_fused_bias_relu_c_interface_native
```

The opt-in test needs working LLVM 19 `mlir-opt`, `mlir-translate`, and `llc`,
plus a C11 compiler/linker (`cc` on `PATH`) for a 64-bit native target. It lowers
the installed CLI's output, links the object with
`tests/fixtures/matmul_bias_relu_c_interface.c`, and runs the executable. The
caller passes pointers to rank-2 LHS, rank-2 RHS, bias, and rank-2 destination
memref descriptors, in that order, with `intptr_t` metadata. The bias descriptor
is rank 1 for `[N]` (as in this C test fixture) and rank 2 for `[1, N]`. The
inputs and default destination have zero offsets and dense row-major strides.
With `--strided-destination`, the destination descriptor instead carries the
offset and row stride described above. The documented LLVM 19 lowering uses
`i64` for descriptor offsets, sizes, and strides, so the fixture rejects
targets with non-64-bit `intptr_t` at compile time. The fixture verifies all
eight outputs in nonzero-initialized, non-overlapping destinations, checks
every prefix, row-gap, and suffix slot for two padded layouts, and verifies
that a wrong expected cell makes the executable exit with status `1`. This is
an opt-in native correctness check for the static `f32` example and the
documented LLVM 19 toolchain.

## Run tests and regression gates

The package has no runtime dependencies; pytest is a development extra.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q

mkdir -p outputs
python -m cost_model --benchmark benchmarks/target_bounds.json --compact \
  > outputs/target_bounds.actual.json
diff -u benchmarks/target_bounds.expected.json outputs/target_bounds.actual.json
python -m cost_model --benchmark benchmarks/target_bounds.json \
  --budget benchmarks/target_bounds.budget.json --compact
```

The batch includes one compute-bound matmul and one memory-bound ReLU. These are
model regression fixtures. CI runs the tests, exact fixture comparison, and budget
gate on Python 3.11 and 3.12. Budget equality passes; exceeding any supplied limit
returns status `2`, keeps the report on stdout, and writes a diagnostic to stderr.

## Explore the interface

```bash
# Baseline JSON; --compact produces one line
PYTHONPATH=src python -m cost_model --compact examples/matmul_bias_relu.json

# Select a batch case and omit its file-path field from stdout
PYTHONPATH=src python -m cost_model --benchmark benchmarks/target_bounds.json \
  --case compute_bound_matmul --omit-paths

PYTHONPATH=src python -m cost_model --help
```

Supported operations: `matmul`, `add`, `mul`, `relu`. Supported dtypes:
`f16`, `bf16`, `f32`, `f64`, `bool`, `i8`, `u8`, `i32`, `i64`.

- [Full reference](docs/reference.md): input schema, CLI options, output fields,
  formulas, optimization legality and lowering assumptions
- [Privacy guidance](docs/privacy.md): private inputs, generated reports and the
  narrow scope of `--omit-paths`

### JSON decoder errors

If decoding a graph, benchmark manifest, or budget exceeds Python's integer
digit or nesting limits, the CLI exits with status `2`, empty stdout, and a
single `error:` diagnostic on stderr instead of a traceback. For graph files,
`load_graph()` raises `GraphValidationError`.

## Design and scope

| Layer | Responsibility |
| --- | --- |
| `models.py` | Tensor, operation, target and graph records |
| `parser.py` | Input validation, value lookup and shape inference |
| `estimator.py` | Baseline costs, roofline estimates and local fusion hints |
| `optimizer.py` | Liveness and legality-scoped fusion cost planning |
| `lowering.py` | Scalar and tiled/vector matmul representations |
| `mlir_emitter.py` | Opt-in textual MLIR for standalone `f32` matmul or matmul with a column-bias/ReLU epilogue |
| `cli.py` | Single/batch reports, selection, budget gates and output controls |

Static positive dimensions and topologically ordered, single-output operations
keep the model inspectable. It has no symbolic shapes, side-effect/layout/alias
analysis, calibrated device model, numerical execution or general compiler
legality proof. Default fusion hints are only local opportunities; the opt-in
plan additionally protects graph outputs and accounts for liveness.

Logical traffic is not measured DRAM traffic. Target ceilings omit latency,
utilization, caches, scheduling and device-specific instructions. The same
scalar-work convention is used for all supported dtypes. Inputs should be trusted
and reasonably sized; extreme numeric inputs are outside the robustness
coverage described in [privacy guidance](docs/privacy.md).

## License

Licensing for this project is undecided. No LICENSE file is included in the
current source tree.
