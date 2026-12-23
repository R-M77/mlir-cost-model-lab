"""Opt-in CPU execution of emitted matmul MLIR."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
from collections.abc import Iterable, Sequence
from itertools import product
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LLVM_BIN_ENV = "MLIR_LLVM19_BIN"
C_ABI_ENV = "MLIR_C_ABI_TEST"
LOWERING_PASSES = (
    # The check uses dense tensors. Give the bufferized function boundaries a
    # known contiguous layout so collapse_shape can lower without memrefCopy.
    "--one-shot-bufferize=bufferize-function-boundaries "
    "function-boundary-type-conversion=identity-layout-map",
    "--convert-linalg-to-loops",
    "--convert-scf-to-cf",
    "--expand-strided-metadata",
    "--convert-arith-to-llvm",
    "--finalize-memref-to-llvm",
    "--convert-func-to-llvm",
    "--convert-cf-to-llvm",
    "--reconcile-unrealized-casts",
)

# Two distinct batches and asymmetric inputs with small, exactly representable sums.
LHS = (((2, -3, 0), (-1, 4, 2)), ((3, 1, -5), (0, -2, 6)))
RHS = (
    ((1, -2, 0, 3), (-4, 1, 5, 0), (2, 3, -1, -4)),
    ((-3, 2, 1, 4), (0, 4, -2, -1), (5, -1, 2, 0)),
)
LHS_TYPE = "tensor<2x2x3xf32>"
RESULT_TYPE = "tensor<2x2x4xf32>"
FUSED_ABIS = [pytest.param(False, id="tensor"), pytest.param(True, id="destination")]


def _run(
    command: list[str | Path],
    *,
    cwd: Path,
    stdin: str = "",
    env: dict[str, str] | None = None,
    expected_status: int = 0,
) -> str:
    output = _run_bytes(
        command, cwd=cwd, stdin=stdin.encode(), env=env, expected_status=expected_status
    )
    return output.decode(errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def _run_bytes(
    command: list[str | Path],
    *,
    cwd: Path,
    stdin: bytes = b"",
    env: dict[str, str] | None = None,
    expected_status: int = 0,
) -> bytes:
    label = " ".join(map(str, command))
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            input=stdin,
            env=env,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"could not run {label}: {exc}") from exc
    assert result.returncode == expected_status, (
        f"{label} exited with status {result.returncode}:\n"
        f"{(result.stderr + result.stdout).decode(errors='replace')}"
    )
    return result.stdout


def test_text_runner_normalizes_newlines_and_preserves_raw_output(tmp_path: Path) -> None:
    raw = b"first\r\nsecond\rthird\n"
    command: list[str | Path] = [
        sys.executable,
        "-c",
        f"import sys; sys.stdout.buffer.write({raw!r}); sys.exit(1)",
    ]

    assert _run_bytes(command, cwd=tmp_path, expected_status=1) == raw
    assert _run(command, cwd=tmp_path, expected_status=1) == "first\nsecond\nthird\n"


def _llvm19_tools(cwd: Path) -> tuple[Path, Path]:
    if LLVM_BIN_ENV not in os.environ:
        pytest.skip(f"set {LLVM_BIN_ENV} to opt into LLVM 19 CPU execution")
    bin_dir = _llvm19_bin_dir()
    return (
        _require_llvm19_tool(bin_dir, "mlir-opt", cwd=cwd),
        _require_llvm19_tool(bin_dir, "mlir-cpu-runner", cwd=cwd),
    )


def _llvm19_bin_dir() -> Path:
    bin_dir = Path(os.environ[LLVM_BIN_ENV])
    if not bin_dir.is_absolute():
        pytest.fail(f"{LLVM_BIN_ENV} must be an absolute LLVM 19 bin directory", pytrace=False)
    return bin_dir


def _require_llvm19_tool(bin_dir: Path, name: str, *, cwd: Path) -> Path:
    tool = bin_dir / name
    if not tool.is_file() or not os.access(tool, os.X_OK):
        pytest.fail(f"{LLVM_BIN_ENV} requires an executable at {tool}", pytrace=False)
    version = _run([tool, "--version"], cwd=cwd).strip()
    major = re.search(r"\bLLVM version (\d+)\b", version)
    if major is None or major[1] != "19":
        first_line = version.partition("\n")[0]
        pytest.fail(f"{tool} must report LLVM version 19; got {first_line!r}", pytrace=False)
    return tool


def _reference(shared_rhs: bool) -> list[int]:
    rhs_batches = (RHS[0],) * len(LHS) if shared_rhs else RHS
    return [
        sum(lhs * rhs for lhs, rhs in zip(row, column, strict=True))
        for left, right in zip(LHS, rhs_batches, strict=True)
        for row in left
        for column in zip(*right, strict=True)
    ]


def _float_rows(matrix: tuple[tuple[int, ...], ...]) -> list[list[float]]:
    return [[float(value) for value in row] for row in matrix]


def _append_batched_checker(emitted: str, expected: list[int], *, shared_rhs: bool) -> str:
    lhs = json.dumps([_float_rows(batch) for batch in LHS])
    if shared_rhs:
        rhs = json.dumps(_float_rows(RHS[0]))
        rhs_type = "tensor<3x4xf32>"
    else:
        rhs = json.dumps([_float_rows(batch) for batch in RHS])
        rhs_type = "tensor<2x3x4xf32>"
    lines = [
        "  func.func @main() -> i32 {",
        f"    %lhs = arith.constant dense<{lhs}> : {LHS_TYPE}",
        f"    %rhs = arith.constant dense<{rhs}> : {rhs_type}",
        f"    %actual = func.call @matmul(%lhs, %rhs) : ({LHS_TYPE}, {rhs_type}) -> {RESULT_TYPE}",
    ]
    return _append_checker(emitted, lines, expected, product(range(2), range(2), range(4)), RESULT_TYPE)


def _append_checker(
    emitted: str,
    lines: list[str],
    expected: Sequence[float],
    indices: Iterable[tuple[int, ...]],
    result_type: str,
    *,
    destination_buffer: bool = False,
) -> str:
    # Insert a sibling function without changing the CLI-emitted function.
    assert emitted.endswith("\n}\n"), "expected a complete emitted MLIR module"
    lines.extend(
        [
            "    %count0 = arith.constant 0 : i32",
            *(f"    %i{i} = arith.constant {i} : index" for i in range(4)),
        ]
    )
    read = "memref.load" if destination_buffer else "tensor.extract"
    for n, (index, value) in enumerate(zip(indices, expected, strict=True), 1):
        subscripts = ", ".join(f"%i{i}" for i in index)
        lines.extend(
            (
                f"    %got{n} = {read} %actual[{subscripts}] : {result_type}",
                f"    %want{n} = arith.constant {float(value)} : f32",
                # Unordered-or-not-equal also flags NaN results.
                f"    %diff{n} = arith.cmpf une, %got{n}, %want{n} : f32",
                f"    %bit{n} = arith.extui %diff{n} : i1 to i32",
                f"    %count{n} = arith.addi %count{n - 1}, %bit{n} : i32",
            )
        )
    lines.extend([f"    return %count{len(expected)} : i32", "  }", "}", ""])
    return emitted.removesuffix("}\n") + "\n".join(lines)


@pytest.mark.parametrize(
    "expected_mismatches",
    [pytest.param(0, id="reference"), pytest.param(2, id="same-sum-wrong-oracle")],
)
@pytest.mark.parametrize(
    ("shared_rhs", "emit_options"),
    [
        pytest.param(False, (), id="equal-batch"),
        pytest.param(True, (), id="shared-rhs"),
        pytest.param(True, ("--flatten-shared-rhs",), id="flattened-shared-rhs"),
    ],
)
def test_batched_matmul_cpu_execution(
    tmp_path: Path, expected_mismatches: int, shared_rhs: bool, emit_options: tuple[str, ...]
) -> None:
    opt, runner = _llvm19_tools(tmp_path)
    fixture = "shared_rhs_matmul.json" if shared_rhs else "rank3_matmul.json"
    emitted = _run(
        [
            sys.executable, "-m", "cost_model", "--emit-mlir", *emit_options,
            REPO_ROOT / "examples" / fixture,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    expected = _reference(shared_rhs)
    assert len(expected) == 16
    if expected_mismatches:
        original_sum = sum(expected)
        expected[0] += 1
        expected[-1] -= 1
        assert sum(expected) == original_sum
    checked_mlir = _append_batched_checker(emitted, expected, shared_rhs=shared_rhs)
    lowered = _run([opt, *LOWERING_PASSES], cwd=tmp_path, stdin=checked_mlir)
    result = _run([runner, "-e", "main", "--entry-point-result=i32"], cwd=tmp_path, stdin=lowered)
    # The runner prints the entry point's result; its process exit status is separate.
    assert result.strip() == str(expected_mismatches), f"CPU runner mismatch count: {result!r}"


@pytest.mark.parametrize("strided_destination", [False, True], ids=["dense", "strided"])
def test_fused_bias_relu_c_interface_native(tmp_path: Path, strided_destination: bool) -> None:
    if os.environ.get(C_ABI_ENV) != "1":
        pytest.skip(f"set {C_ABI_ENV}=1 to opt into the native C ABI check")
    if LLVM_BIN_ENV not in os.environ:
        pytest.fail(f"{C_ABI_ENV}=1 requires {LLVM_BIN_ENV}", pytrace=False)
    bin_dir = _llvm19_bin_dir()
    opt = _require_llvm19_tool(bin_dir, "mlir-opt", cwd=tmp_path)
    translate = _require_llvm19_tool(bin_dir, "mlir-translate", cwd=tmp_path)
    llc = _require_llvm19_tool(bin_dir, "llc", cwd=tmp_path)

    # Exercise the installed module, not a source-tree PYTHONPATH override.
    assert not tmp_path.is_relative_to(REPO_ROOT), "use a pytest temp directory outside the checkout"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    layout_options = ["--strided-destination"] if strided_destination else []
    emitted = _run_bytes(
        [
            sys.executable, "-B", "-m", "cost_model", "--emit-mlir", "--fuse-bias-relu",
            "--destination-buffer", "--emit-c-interface", *layout_options,
            REPO_ROOT / "examples" / "matmul_bias_relu.json",
        ],
        cwd=tmp_path,
        env=env,
    )
    lowered = _run_bytes([opt, *LOWERING_PASSES], cwd=tmp_path, stdin=emitted)
    llvm_ir = _run_bytes([translate, "--mlir-to-llvmir"], cwd=tmp_path, stdin=lowered)
    obj = tmp_path / "matmul_bias_relu.o"
    _run_bytes([llc, "-filetype=obj", "-o", obj], cwd=tmp_path, stdin=llvm_ir)

    exe = tmp_path / "check_matmul_bias_relu"
    fixture = REPO_ROOT / "tests" / "fixtures" / "matmul_bias_relu_c_interface.c"
    _run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", fixture, obj, "-lm", "-o", exe], cwd=tmp_path)
    layouts = [("--padded-a",), ("--padded-b",)] if strided_destination else [()]
    for layout in layouts:
        assert _run([exe, *layout], cwd=tmp_path) == ""
        assert _run([exe, *layout, "--wrong-expected-cell"], cwd=tmp_path, expected_status=1) == (
            "cell [1,3]: expected 4, got 3\n"
        )


def _emit_fused_bias_relu(
    cwd: Path, *, destination_buffer: bool, fixture: str = "matmul_bias_relu.json"
) -> str:
    options = ["--destination-buffer"] if destination_buffer else []
    return _run(
        [
            sys.executable, "-m", "cost_model", "--emit-mlir", "--fuse-bias-relu", *options,
            REPO_ROOT / "examples" / fixture,
        ],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )


@pytest.mark.parametrize("destination_buffer", FUSED_ABIS)
def test_fused_bias_relu_bufferizes_in_place(tmp_path: Path, destination_buffer: bool) -> None:
    opt, _ = _llvm19_tools(tmp_path)
    emitted = _emit_fused_bias_relu(tmp_path, destination_buffer=destination_buffer)
    # Inspect the standalone kernel so caller-side allocations cannot affect the count.
    bufferized = _run([opt, LOWERING_PASSES[0]], cwd=tmp_path, stdin=emitted)
    assert len(re.findall(r"\bmemref\.alloc\b", bufferized)) == (0 if destination_buffer else 1)
    assert not re.search(r"\bmemref\.copy\b", bufferized)


def _f32(value: float) -> float:
    return struct.unpack("!f", struct.pack("!f", value))[0]


def _dot_f32(row: tuple[float, ...], column: tuple[float, ...], initial: float = 0.0) -> float:
    result = initial
    for lhs, rhs in zip(row, column, strict=True):
        result = _f32(result + _f32(lhs * rhs))
    return result


@pytest.mark.parametrize("destination_buffer", FUSED_ABIS)
@pytest.mark.parametrize(
    "expected_mismatches",
    [pytest.param(0, id="reference"), pytest.param(2, id="same-sum-wrong-oracle")],
)
@pytest.mark.parametrize("singleton_bias", [False, True], ids=["rank-one-bias", "rank-two-bias"])
def test_fused_bias_relu_cpu_execution(
    tmp_path: Path, expected_mismatches: int, destination_buffer: bool, singleton_bias: bool
) -> None:
    opt, runner = _llvm19_tools(tmp_path)
    fixture = "matmul_singleton_column_bias.json" if singleton_bias else "matmul_bias_relu.json"
    emitted = _emit_fused_bias_relu(tmp_path, destination_buffer=destination_buffer, fixture=fixture)
    lhs = ((1.0, -1.0, 0.5), (-1.0, 1.0, 2.0))
    rhs = (
        (16777216.0, -2.0, 0.0, 3.0),
        (16777216.0, 1.0, 5.0, 0.0),
        (0.0, 3.0, -1.0, -4.0),
    )
    bias = (1.0, -2.5, 5.0, 2.0)
    columns = tuple(zip(*rhs, strict=True))
    biased = [
        _f32(_dot_f32(row, column) + offset)
        for row in lhs
        for column, offset in zip(columns, bias, strict=True)
    ]
    assert len(biased) == 8 and min(biased) < 0 < max(biased)
    expected = [max(0.0, value) for value in biased]
    # In the first dot product, +2**24 and -2**24 cancel. Seeding with 1
    # rounds away the bias on the first addition instead of returning 1.
    assert expected[0] == 1.0 and _dot_f32(lhs[0], columns[0], initial=bias[0]) == 0.0
    if expected_mismatches:
        original_sum = sum(expected)
        expected[0] += 1.0
        expected[3] -= 1.0
        assert sum(expected) == original_sum

    container = "memref" if destination_buffer else "tensor"
    bias_shape = "1x4" if singleton_bias else "4"
    inputs = (
        ("lhs", f"{container}<2x3xf32>", lhs),
        ("rhs", f"{container}<3x4xf32>", rhs),
        ("bias", f"{container}<{bias_shape}xf32>", (bias,) if singleton_bias else bias),
    )
    input_types = ", ".join(type_ for _, type_, _ in inputs)
    result_type = f"{container}<2x4xf32>"
    if destination_buffer:
        lines = [
            *(
                f'  memref.global "private" constant @{name} : {type_} = dense<{json.dumps(values)}>'
                for name, type_, values in inputs
            ),
            "  func.func @main() -> i32 {",
            *(f"    %{name} = memref.get_global @{name} : {type_}" for name, type_, _ in inputs),
            f"    %actual = memref.alloca() : {result_type}",
            # A nonzero sentinel catches accidentally accumulating onto caller data.
            "    %sentinel = arith.constant 37.0 : f32",
            f"    linalg.fill ins(%sentinel : f32) outs(%actual : {result_type})",
            "    func.call @matmul_bias_relu_into(%lhs, %rhs, %bias, %actual)"
            f" : ({input_types}, {result_type}) -> ()",
        ]
    else:
        lines = [
            "  func.func @main() -> i32 {",
            *(
                f"    %{name} = arith.constant dense<{json.dumps(values)}> : {type_}"
                for name, type_, values in inputs
            ),
            "    %actual = func.call @matmul_bias_relu(%lhs, %rhs, %bias)"
            f" : ({input_types}) -> {result_type}",
        ]
    checked_mlir = _append_checker(
        emitted, lines, expected, product(range(2), range(4)), result_type,
        destination_buffer=destination_buffer,
    )
    lowered = _run([opt, *LOWERING_PASSES], cwd=tmp_path, stdin=checked_mlir)
    result = _run([runner, "-e", "main", "--entry-point-result=i32"], cwd=tmp_path, stdin=lowered)
    assert result.strip() == str(expected_mismatches), f"CPU runner mismatch count: {result!r}"
