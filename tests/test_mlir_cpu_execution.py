"""Opt-in CPU execution of the MLIR emitted by the rank-3 demo CLI."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LLVM_BIN_ENV = "MLIR_LLVM19_BIN"
LOWERING_PASSES = (
    "--one-shot-bufferize=bufferize-function-boundaries",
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
RHS_TYPE = "tensor<2x3x4xf32>"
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


def _reference() -> list[int]:
    return [
        sum(lhs * rhs for lhs, rhs in zip(row, column, strict=True))
        for left, right in zip(LHS, RHS, strict=True)
        for row in left
        for column in zip(*right, strict=True)
    ]


def _dense(values: tuple[tuple[tuple[int, ...], ...], ...]) -> str:
    return json.dumps([[[float(value) for value in row] for row in batch] for batch in values])


def _append_checker(emitted: str, expected: list[int]) -> str:
    # Insert a sibling function before the module's closing brace; leave @matmul untouched.
    assert emitted.endswith("\n}\n"), "expected a complete emitted MLIR module"
    lines = [
        "  func.func @main() -> i32 {",
        f"    %lhs = arith.constant dense<{_dense(LHS)}> : {LHS_TYPE}",
        f"    %rhs = arith.constant dense<{_dense(RHS)}> : {RHS_TYPE}",
        f"    %actual = func.call @matmul(%lhs, %rhs) : ({LHS_TYPE}, {RHS_TYPE}) -> {RESULT_TYPE}",
        "    %count0 = arith.constant 0 : i32",
        *(f"    %i{i} = arith.constant {i} : index" for i in range(4)),
    ]
    indices = product(range(2), range(2), range(4))
    for n, ((batch, row, col), value) in enumerate(zip(indices, expected, strict=True), 1):
        lines.extend(
            (
                f"    %got{n} = tensor.extract %actual[%i{batch}, %i{row}, %i{col}] : {RESULT_TYPE}",
                f"    %want{n} = arith.constant {value}.0 : f32",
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
def test_rank_three_matmul_cpu_execution(tmp_path: Path, expected_mismatches: int) -> None:
    opt, runner = _llvm19_tools(tmp_path)
    emitted = _run(
        [
            sys.executable, "-m", "cost_model", "--emit-mlir",
            REPO_ROOT / "examples" / "rank3_matmul.json",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    expected = _reference()
    assert len(expected) == 16
    if expected_mismatches:
        original_sum = sum(expected)
        expected[0] += 1
        expected[-1] -= 1
        assert sum(expected) == original_sum
    checked_mlir = _append_checker(emitted, expected)
    lowered = _run([opt, *LOWERING_PASSES], cwd=tmp_path, stdin=checked_mlir)
    result = _run([runner, "-e", "main", "--entry-point-result=i32"], cwd=tmp_path, stdin=lowered)
    # The runner prints the entry point's result; its process exit status is separate.
    assert result.strip() == str(expected_mismatches), f"CPU runner mismatch count: {result!r}"
