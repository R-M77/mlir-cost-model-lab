# MLIR Cost Model Lab

**Explain tensor graph costs, compare fusion plans, and inspect lowering tradeoffs in pure Python.**

A Python tool with no runtime dependencies for a small, statically shaped JSON
graph vocabulary. It validates value references and shapes, counts scalar work
and logical tensor traffic, and emits deterministic reports that can be reviewed
and regression-tested.

This is an educational compiler-modeling project inspired by MLIR's values and
operations. It does not parse MLIR, compile kernels, execute graphs, or measure
hardware performance. Roofline times are idealized model estimates based on the
ceilings you supply.

## What it demonstrates

- **Graph validation and shape inference:** rank-2 and batched matmul,
  trailing-dimension broadcasting, last-axis reductions and normalization,
  source-ordered values, dtype and reference checks
- **Explainable cost accounting:** per-operation and aggregate work, reads,
  writes, arithmetic intensity, and optional roofline classification
- **Dependency-depth analysis:** inspect source-ordered operation depths and the
  longest dependency chain to declared outputs before optimization
- **Target-weighted critical path:** inspect modeled operation start/finish times
  under unlimited dependency-aware parallelism, using existing roofline costs
- **Live-storage analysis:** inspect which tensor values survive each operation
  and locate the peak boundary storage before optimization
- **Liveness-aware optimization planning:** remove dead operations from the
  modeled plan and account for adjacent single-use elementwise fusion,
  preserving graph outputs and an unchanged baseline report
- **Lowering representations:** compare one rank-2 matmul with counted scalar or
  tiled/vector templates, with explicit scalar tails and signed cost deltas
- **Textual MLIR emission:** deterministic MLIR for one standalone rank-2 f32
  matmul, without requiring MLIR tooling
- **Typed graph IR emission:** deterministic MLIR-inspired text for the full
  parsed graph vocabulary, with normalized SSA names and explicit tensor types
- **Deterministic regression checks:** batch cases, exact JSON fixtures, case
  selection, absolute budgets, and saved-report per-case cost comparison gates

## Run a reproducible example

Requires Python 3.11+. To install the `cost-model` command, run from the
repository root:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
cost-model examples/matmul_bias_relu.json
cost-model --optimize examples/matmul_bias_relu.json
```

After installation, `python -m cost_model` accepts the same arguments. To run
directly from the repository without installing:

```bash
PYTHONPATH=src python -m cost_model examples/matmul_bias_relu.json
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

### Inspect dependency depth

```bash
PYTHONPATH=src python -m cost_model --critical-path --compact examples/matmul_bias_relu.json
```

The example's critical-path depth is `3`: matmul → add → ReLU. Inputs have
depth `0`; each operation adds `1` to the maximum depth of its operands. Every
operation is listed in source order, including dead operations, but only declared
graph outputs determine `critical_path_depth`. An output that is a direct input
has depth `0`.

This opt-in structural report is separate from cost estimation and optimization:
it does not model latency, scheduling, or hardware performance. It requires one
graph path and supports `--compact`, not weighted-critical-path, batch, optimization, lowering, MLIR,
Markdown, budget, baseline-comparison, case-selection, or path-omission modes.
The Python API is `analyze_dependency_depth(graph)` for a parsed, validated
`Graph`; existing cost reports and benchmark schemas are unchanged.

### Estimate a target-weighted critical path

```bash
PYTHONPATH=src python -m cost_model --weighted-critical-path --compact examples/matmul_bias_relu.json
```

The example reports `critical_path_time_us: 0.00248`. Each operation's
`duration_us` is exactly its existing roofline `estimated_time_us`; `start_us`
is the maximum operand finish time, and `finish_us` is start plus duration.
Inputs are ready at `0`. Independent branches overlap with unlimited modeled
parallelism. All operations are listed in source order, including dead branches,
but only declared outputs determine the critical path; direct-input outputs
finish at `0`.

This is a **target-weighted scheduling estimate, not measured runtime**. It
does not model resource contention, launch overhead, or device scheduling, and
is separate from unit dependency depth (`--critical-path`) and aggregate cost
estimation. `analyze_weighted_critical_path(graph)` is exported from `cost_model`
for validated graphs without mutation; a missing/null target raises
`GraphValidationError("weighted critical path requires a target")`.

The CLI requires one graph path and supports readable JSON, `--compact`, and
explicit `--format json`. Batch, optimization, liveness, unit-critical-path,
lowering, MLIR, Markdown, budget, baseline-comparison, case-selection, and
path-omission modes are incompatible, as are non-default lowering parameters.
Malformed or targetless graphs return status `2`, empty stdout, and concise
`error:` stderr. See the [weighted report contract](docs/reference.md#target-weighted-critical-path)
for exact keys. Existing estimator and benchmark schemas are unchanged.

### Inspect live tensor storage

```bash
PYTHONPATH=src python -m cost_model --liveness --compact examples/matmul_bias_relu.json
```

The example reports `initial_live_bytes: 88`, then `live_bytes` of `48`, `32`,
and `32` after matmul, add, and ReLU. Its `peak_live_bytes` is `88` and
`peak_after` is `null`, meaning graph entry. Use this report to inspect tensor
lifetimes and storage pressure along the original source order, separately
from the estimator's cumulative read/write traffic.

Only already-available values needed by future operations or declared graph
outputs remain live. Operands are released after their last use; outputs are
retained through graph exit, including outputs that are direct inputs. Unused
inputs and dead results with no future use are excluded. All operations are
still analyzed, including dead branches: this is not dead-code elimination.
Each distinct live value contributes `Tensor.nbytes` once. Names are sorted
lexicographically, operations stay in source order, and the earliest boundary
wins peak ties (entry before operations).

This is **boundary live storage**, not physical peak memory: it excludes
transient allocations during operations, aliasing, buffer reuse, and allocator
overhead. `analyze_liveness(graph)` is available from `cost_model` and
`cost_model.analysis` for validated graphs, without graph mutation. The CLI
requires one graph path; readable JSON, `--compact`, and `--format json` are
supported. Benchmark, optimization, critical-path, weighted-critical-path, lowering, MLIR, Markdown,
budget, baseline-comparison, case-selection, and path-omission modes are
incompatible. See the [liveness contract](docs/reference.md#liveness-and-peak-live-storage)
for the exact output shape. Default cost and benchmark schemas are unchanged.

### Batched matmul

```bash
PYTHONPATH=src python -m cost_model --compact examples/batched_matmul.json
```

The inputs `[2, 1, 3, 5]` and `[1, 4, 5, 7]` produce `[2, 4, 3, 7]`:
eight `3 × 5 × 7` matrix products, totaling 1,680 FLOPs, 680 bytes read,
and 672 bytes written. The logical read model counts each stored operand
once, without materializing broadcast copies. At the example's target,
the roofline lower bound is memory-bound at `1.352` microseconds—not a
measured runtime.

The final two input axes are `(M, K)` and `(K, N)`; leading axes broadcast
using the trailing-dimension rule. FLOPs are `2 × B × M × K × N`, where `B`
is the product of the broadcasted batch dimensions (1 for rank-2 matmul).
Rank-2 inputs may also broadcast across a batched operand. Rank-0/rank-1
inputs, mismatched dtypes, unaligned contraction dimensions, and incompatible
batch axes are rejected. Lowering and textual MLIR emission remain rank-2-only.

### Compare matmul representations

```bash
PYTHONPATH=src python -m cost_model --lower-matmul examples/matmul_lowering.json
PYTHONPATH=src python -m cost_model --lower-matmul \
  --lowering-mode tiled --tile-size 16 --vector-width 4 \
  examples/matmul_lowering.json
```

| Representation | Scalar work | Logical bytes | Counted template instances |
| --- | ---: | ---: | ---: |
| High-level matmul | 48 | 104 | 1 graph operation |
| Scalar reduction | 48 | 224 | 88 |
| Tiled/vector model | 48 | 104 | 15 |

Scalar lowering reloads both operands per reduction term while retaining the
accumulator in a register. Tiled lowering assumes **ideal global input reuse**:
each input element is read once across all output tiles. Its bytes and roofline
total therefore equal the high-level model; tile/lane choices change
instruction-template counts, not measured runtime.

Tile size and vector width must be positive integers. Non-default values require
`mode="tiled"` in the Python lowering APIs or `--lower-matmul --lowering-mode tiled`
on the CLI; otherwise they are rejected rather than silently ignored. Scalar
lowering accepts omitted or explicit defaults (`tile_size=16`, `vector_width=4`).

Tiles span M, N, and K, including ragged final tiles. Vectorization is **only
along N**, independently within each N tile: `divmod(tile_columns, vector_width)`
gives full-width vector operations and individual scalar-tail operations.
Vectors never cross tile boundaries; masked or partial-width vectors are not
counted. A width of 1 produces one-lane vectors and no tails, while a width
larger than an N tile produces only scalar tails. LHS values are scalar loads
broadcast into N lanes; RHS loads, initializations, FMAs, and stores have
separate vector and scalar-tail templates, including zero-count categories.
Cache feasibility, alignment, register pressure, instruction scheduling, and
generated machine-code quality are not modeled.

The estimator counts complete N tiles and the final partial tile separately.
For example, with 13 columns, tile size 5 and vector width 4, each row
splits into 5, 5 and 3 columns. The first two tiles each need one vector
store and one scalar store. The final tile needs three scalar stores.
Counting these groups takes a fixed number of integer operations regardless
of the number of tiles.

To time report generation on a larger synthetic shape, run this after
installing the package from the checkout. The example models a grid of
103 × 104 × 103 tiles. It allocates no matrices and runs no matrix kernel.

```sh
python -m timeit -v -r 7 -n 5 \
  -s 'import json, pathlib; from cost_model import compare_matmul_lowering' \
  -s 'g = json.loads(pathlib.Path("examples/matmul_lowering.json").read_text())' \
  -s 'g["inputs"]["lhs"]["shape"] = [513, 515]; g["inputs"]["rhs"]["shape"] = [515, 517]' \
  'compare_matmul_lowering(g, mode="tiled", tile_size=5, vector_width=4)'
```

### Emit typed graph IR

After installation, inspect the complete example as a typed textual artifact:

```bash
cost-model --emit-graph-ir examples/matmul_bias_relu.json
python -m cost_model --emit-graph-ir examples/matmul_bias_relu.json
```

`emit_graph_ir(payload)` validates a mapping; `emit_graph_ir_graph(graph)` accepts
a parsed, validated `Graph`. Both are exported from `cost_model`. They emit one
`module` containing `func.func @main`, typed `"cost_model.<kind>"` operations, and
a typed `return`. All seven parsed operations, dtypes, and shapes (including
batched matmul and scalar tensors) are supported. Inputs are sorted by raw value
name and renamed `%arg0`, `%arg1`, …; results are `%v0`, `%v1`, … in source order.
Unused inputs, dead operations, repeated operands, and declared output order are
preserved. Formatting is stable, with a trailing newline.

This is **MLIR-inspired textual IR, not upstream MLIR**: no IR parsing, compilation,
execution, optimization, or MLIR-tool verification is performed. Graph/operation
labels, targets, paths, and costs are not emitted; shapes and dtypes remain visible.
The CLI requires one graph path and emits readable text only. Benchmark,
optimization, liveness, either critical-path mode, matmul lowering, `--emit-mlir`,
compact, Markdown, budget, baseline, case-selection, and path-omission modes are
incompatible, as are non-default lowering parameters. Malformed inputs return
status `2`, empty stdout, and concise `error:` stderr. See the
[exact graph IR contract](docs/reference.md#typed-graph-ir-emission).

### Emit textual MLIR

```bash
PYTHONPATH=src python -m cost_model --emit-mlir examples/matmul_lowering.json
```

`emit_matmul_mlir(payload)` and `emit_matmul_mlir_graph(graph)` also expose this
operation in Python. The graph must contain exactly one rank-2 `matmul`, with
its result as the only graph output and its two f32 operands as the only graph
inputs. Stable function and SSA names accompany `module`, `func.func`,
`tensor.empty`, and `linalg.matmul`. The CLI prints raw MLIR; it cannot be combined
with `--benchmark`, `--optimize`, `--lower-matmul`, `--compact`, `--omit-paths`,
or `--budget`.

## Batch reports and CLI

```bash
# Baseline JSON; --compact produces one line
PYTHONPATH=src python -m cost_model --compact examples/matmul_bias_relu.json

# Select a batch case and omit its file-path field from stdout
PYTHONPATH=src python -m cost_model --benchmark benchmarks/target_bounds.json \
  --case compute_bound_matmul --omit-paths

PYTHONPATH=src python -m cost_model --help
```

A benchmark manifest is a non-empty JSON array of graph path strings or objects
containing exactly `name` and `path`. Relative graph paths resolve against the
manifest's directory; path-only entries use the graph's name. Effective case
names must be unique. Repeatable `--case` selects exact names in original manifest
order, but every case is loaded and validated before selection. A positional
graph and `--benchmark` are mutually exclusive.

### Markdown summaries for CI and review

JSON remains the default; `--format json` is explicit and preserves the existing
report format. Use `--format markdown` with an explicit `--benchmark` to save a
human-readable artifact (after installation):

```bash
mkdir -p outputs
python -m cost_model --benchmark benchmarks/target_bounds.json \
  --compare-baseline benchmarks/target_bounds.expected.json \
  --budget benchmarks/target_bounds.budget.json --format markdown \
  > outputs/cost-estimates.md
```

The file can be retained as a CI artifact or displayed in a step summary. The
command's exit status must still determine success: Markdown retains explicit
baseline/budget **PASS/FAIL**, and an overall gate status; failed gates keep the
artifact on stdout and return `2` with the same stderr diagnostics as JSON.
Compatibility/validation errors return `2` with empty stdout instead. With no
gates requested the summary says so, rather than claiming PASS.

The name-sorted table reports FLOPs, logical bytes, and idealized
`estimated_time_us`, **not measured runtime**. `--optimize` selects optimized
costs; missing target times are `unavailable`. Baseline comparisons retain each
case's baseline/current/signed delta and outcome; positive deltas are worse.
Integers stay exact and float text is not rounded to a fixed number of places.
Markdown is batch-only, cannot be combined with `--compact`, single-graph
lowering, or MLIR emission, and is not a saved JSON baseline format.

Case names are escaped for tables/HTML-like text and controls are made visible.
Paths and graph details are not rendered, regardless of `--omit-paths` (which
remains accepted). **This is not anonymization**: case names and cost values may
carry private data, and stderr is unchanged. Review artifacts before sharing.

Each case report appears under `cases[*].report`; `summary` aggregates normal
totals or `optimized.totals` with `--optimize`. Batch `estimated_time_us` sums
per-case roofline times, or is `null` if any selected case has no target.

`--budget` is batch-only and requires a non-empty `aggregate` object, with
optional per-case limits keyed by selected case names. Supported metrics are
`flops`, `logical_bytes`, and `estimated_time_us`. Limits are absolute upper
bounds: equality passes. Invalid budgets or unavailable requested metrics fail
closed. A violation keeps the report on stdout, emits a one-line `error: {...}`
JSON diagnostic on stderr, and exits with status `2`.

Compare against a saved batch report instead of choosing absolute limits:

```bash
PYTHONPATH=src python -m cost_model --benchmark benchmarks/target_bounds.json \
  --compare-baseline benchmarks/target_bounds.expected.json --compact
```

`--compare-baseline REPORT.json` is batch-only. It matches the exact selected
case set by effective name, ignoring case order and path fields. It compares
per-case `flops`, logical bytes (reads + writes), and available roofline time in
the same normal or `--optimize` mode and with identical target ceilings.
Any increase fails with status `2`, even if another case offsets it; equality
and improvements pass. Stdout retains the batch report and adds `comparison`
with name-sorted per-case `baseline`, `current`, and signed `delta` metrics;
failures also produce case-specific JSON diagnostics on stderr. Missing metrics
and incompatible reports fail closed.

Each case carries a deterministic `graph_fingerprint` of its validated input
structure, including shapes, dtypes, ordered operations, value references, and
ordered outputs. Compatibility requires matching fingerprints **before any cost
comparison**, even when changed graphs have identical costs or optimize to the
same plan. JSON formatting, object-key order, file paths, and graph display labels
do not affect the fingerprint; target ceilings are checked separately.

Batch schema version **2** adds these fingerprints; the cost-model version remains
**1** because cost semantics have not changed. Schema-1/unversioned baselines,
missing or malformed fingerprints, and content mismatches fail with status `2`
and empty stdout. Regenerate old baselines deliberately; do not just edit their
version fields. Fingerprints detect content changes, not semantic equivalence or
tampering. See the [comparison contract](docs/reference.md#saved-benchmark-comparison)
for the exact content definition and migration behavior. Single-graph output is
unchanged. The comparison flag can be combined with `--budget`.

`--omit-paths` removes only `cases[*].path` from batch JSON stdout, in readable
or compact output, including when a budget fails. It leaves names, reports,
input files, validation, selection, optimization, and budget checks unchanged.
Error diagnostics are not redacted. This is not anonymization; review the
[privacy guidance](docs/privacy.md) before sharing.

See the [reference quickstart](docs/reference.md#quickstart) for manifest and
budget examples, [input format](docs/reference.md#input-format) for the base JSON
schema, and [output and cost definitions](docs/reference.md#cost-definitions).
The batched-matmul, scalar-tail, additional-operation, and MLIR sections below
summarize current behavior; the reference provides full input and cost definitions.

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
gate on Python 3.11 and 3.12.

### Measure optimizer planning time

After installation, run `python benchmarks/optimizer_scaling.py` from the
repository root. The script builds synthetic chains of 1,000 to 8,000 ReLUs.
One variant returns only the final tensor. The other returns every second
tensor, so the planner must protect many intermediate values from fusion.
Both variants keep every operation live.

The CSV shows the median of seven calls to `optimize_graph` after one warmup
and checks the number of legal fusions on every run. Timing covers baseline
estimation and plan construction, excluding graph parsing and JSON encoding.
Use the same interpreter and machine when comparing revisions. These are
host-side Python timings. The script never executes a tensor kernel.

## Design and scope

The parser processes operations in source order, so an operation can only use an
input or an earlier result. Supported operations are `matmul`, `add`, `mul`,
`relu`, last-axis `softmax`, last-axis `layer_norm`, and last-axis `reduce_sum`.
Elementwise `add` and `mul` use trailing-dimension broadcasting. Supported dtypes
are `f16`, `bf16`, `f32`, `f64`, `bool`, `i8`, `u8`, `i32`, and `i64`.

Softmax and layer norm preserve shape/dtype and require rank at least 1 with a
floating-point dtype. Layer norm has no affine scale/bias inputs or additional
attributes. For last-axis width `K`, softmax counts `5 × K - 2` scalar-operation
equivalents per row; layer norm counts `6 × K + 2`. Each exponential or square
root contributes one equivalent, not a literal hardware FLOP cost. Reduce sum
accepts numeric dtypes except `bool`, counts `K - 1` additions per row, preserves
dtype, and removes the last axis (a rank-1 input produces scalar shape `[]`).

| Layer | Responsibility |
| --- | --- |
| `models.py` | Tensor, operation, target and graph records |
| `parser.py` | Input validation, value lookup and shape inference |
| `analysis.py` | Unit dependency depths, target-weighted critical path, and boundary live storage |
| `estimator.py` | Baseline costs, roofline estimates and local fusion hints |
| `optimizer.py` | Liveness and legality-scoped fusion cost planning |
| `lowering.py` | Scalar and tiled/vector matmul representations |
| `mlir_emitter.py` | Deterministic standalone matmul MLIR emission |
| `graph_ir_emitter.py` | Typed MLIR-inspired graph text for the full parsed vocabulary |
| `comparison.py` | Saved-report compatibility and per-case regression artifacts |
| `cli.py` / `__main__.py` | Single/batch reports, selection, gates and output controls |

The opt-in optimizer retains an unchanged `baseline`, reports `optimized` costs,
and emits signed after-minus-before `cost_delta` values. It removes operations
that cannot reach graph outputs. Fusion is restricted to adjacent source-order
`add`, `mul`, or `relu` pairs whose intermediate is not a graph output and has
exactly one use across live operations; repeated references count as repeated
uses. It never fuses across non-adjacent operations, matmul, graph outputs, or
multiple live uses. This is a cost plan, not execution or an IR rewrite.

Static positive dimensions and topologically ordered, single-output operations
keep the model inspectable. It has no symbolic shapes, side-effect/layout/alias
analysis, calibrated device model, numerical execution or general compiler
legality proof. Default fusion hints are only local opportunities; the opt-in
plan additionally protects graph outputs and accounts for liveness.

Logical traffic counts stored operands, not materialized broadcast copies or
measured DRAM traffic. Target ceilings omit latency, utilization, caches,
scheduling and device-specific instructions. The same scalar-work convention is
used for all supported dtypes. Inputs should be trusted and reasonably sized;
extreme numeric inputs are outside the robustness coverage
described in [privacy guidance](docs/privacy.md).

## License

You can use, modify, and redistribute this code under the [MIT License](LICENSE).
Include the copyright and permission notice with copies or substantial portions of the code.
