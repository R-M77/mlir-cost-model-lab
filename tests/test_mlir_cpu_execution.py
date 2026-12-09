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


def _run(
    command: list[str | Path],
    *,
    cwd: Path,
    stdin: str = "",
    env: dict[str, str] | None = None,
) -> str:
    label = " ".join(map(str, command))
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            input=stdin,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AssertionError(f"could not run {label}: {exc}") from exc
    assert result.returncode == 0, (
        f"{label} exited with status {result.returncode}:\n{result.stderr}{result.stdout}"
    )
    return result.stdout


def _llvm19_tools(cwd: Path) -> tuple[Path, Path]:
    if LLVM_BIN_ENV not in os.environ:
        pytest.skip(f"set {LLVM_BIN_ENV} to opt into LLVM 19 CPU execution")
    bin_dir = Path(os.environ[LLVM_BIN_ENV])
    if not bin_dir.is_absolute():
        pytest.fail(f"{LLVM_BIN_ENV} must be an absolute LLVM 19 bin directory", pytrace=False)
    opt, runner = bin_dir / "mlir-opt", bin_dir / "mlir-cpu-runner"
    for tool in (opt, runner):
        if not tool.is_file() or not os.access(tool, os.X_OK):
            pytest.fail(f"{LLVM_BIN_ENV} requires an executable at {tool}", pytrace=False)
        version = _run([tool, "--version"], cwd=cwd).strip()
        major = re.search(r"\bLLVM version (\d+)\b", version)
        if major is None or major[1] != "19":
            first_line = version.partition("\n")[0]
            pytest.fail(f"{tool} must report LLVM version 19; got {first_line!r}", pytrace=False)
    return opt, runner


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
) -> str:
    # Insert a sibling function without changing the CLI-emitted function.
    assert emitted.endswith("\n}\n"), "expected a complete emitted MLIR module"
    lines.extend(
        [
            "    %count0 = arith.constant 0 : i32",
            *(f"    %i{i} = arith.constant {i} : index" for i in range(4)),
        ]
    )
    for n, (index, value) in enumerate(zip(indices, expected, strict=True), 1):
        subscripts = ", ".join(f"%i{i}" for i in index)
        lines.extend(
            (
                f"    %got{n} = tensor.extract %actual[{subscripts}] : {result_type}",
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


def test_fused_bias_relu_bufferizes_in_place(tmp_path: Path) -> None:
    opt, _ = _llvm19_tools(tmp_path)
    emitted = _run(
        [
            sys.executable, "-m", "cost_model", "--emit-mlir", "--fuse-bias-relu",
            REPO_ROOT / "examples" / "matmul_bias_relu.json",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    bufferized = _run([opt, LOWERING_PASSES[0]], cwd=tmp_path, stdin=emitted)
    assert len(re.findall(r"\bmemref\.alloc\b", bufferized)) == 1
    assert not re.search(r"\bmemref\.copy\b", bufferized)


def _f32(value: float) -> float:
    return struct.unpack("!f", struct.pack("!f", value))[0]


def _dot_f32(row: tuple[float, ...], column: tuple[float, ...], initial: float = 0.0) -> float:
    result = initial
    for lhs, rhs in zip(row, column, strict=True):
        result = _f32(result + _f32(lhs * rhs))
    return result


@pytest.mark.parametrize(
    "expected_mismatches",
    [pytest.param(0, id="reference"), pytest.param(2, id="same-sum-wrong-oracle")],
)
def test_fused_bias_relu_cpu_execution(tmp_path: Path, expected_mismatches: int) -> None:
    opt, runner = _llvm19_tools(tmp_path)
    emitted = _run(
        [
            sys.executable, "-m", "cost_model", "--emit-mlir", "--fuse-bias-relu",
            REPO_ROOT / "examples" / "matmul_bias_relu.json",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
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

    lhs_type, rhs_type, bias_type, result_type = (
        "tensor<2x3xf32>", "tensor<3x4xf32>", "tensor<4xf32>", "tensor<2x4xf32>"
    )
    lines = [
        "  func.func @main() -> i32 {",
        f"    %lhs = arith.constant dense<{json.dumps(lhs)}> : {lhs_type}",
        f"    %rhs = arith.constant dense<{json.dumps(rhs)}> : {rhs_type}",
        f"    %bias = arith.constant dense<{json.dumps(bias)}> : {bias_type}",
        "    %actual = func.call @matmul_bias_relu(%lhs, %rhs, %bias)"
        f" : ({lhs_type}, {rhs_type}, {bias_type}) -> {result_type}",
    ]
    checked_mlir = _append_checker(emitted, lines, expected, product(range(2), range(4)), result_type)
    lowered = _run([opt, *LOWERING_PASSES], cwd=tmp_path, stdin=checked_mlir)
    result = _run([runner, "-e", "main", "--entry-point-result=i32"], cwd=tmp_path, stdin=lowered)
    assert result.strip() == str(expected_mismatches), f"CPU runner mismatch count: {result!r}"
