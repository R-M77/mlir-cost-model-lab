from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cost_model import (
    Graph,
    MatmulMlirEmissionError,
    Operation,
    Tensor,
    emit_matmul_mlir,
    emit_matmul_mlir_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RANK3_FIXTURE = REPO_ROOT / "examples" / "rank3_matmul.json"


def _run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cost_model", *args],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def test_cli_emits_exact_mlir_for_equal_batch_matmul() -> None:
    result = _run_cli("--emit-mlir", RANK3_FIXTURE)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == """module {
  func.func @matmul(%lhs: tensor<2x2x3xf32>, %rhs: tensor<2x3x4xf32>) -> tensor<2x2x4xf32> {
    %init = tensor.empty() : tensor<2x2x4xf32>
    %zero = arith.constant 0.0 : f32
    %zeroed = linalg.fill ins(%zero : f32) outs(%init : tensor<2x2x4xf32>) -> tensor<2x2x4xf32>
    %result = linalg.batch_matmul ins(%lhs, %rhs : tensor<2x2x3xf32>, tensor<2x3x4xf32>) outs(%zeroed : tensor<2x2x4xf32>) -> tensor<2x2x4xf32>
    return %result : tensor<2x2x4xf32>
  }
}
"""


def test_analysis_still_rejects_batched_matmul() -> None:
    result = _run_cli(RANK3_FIXTURE)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "error: matmul requires two rank-2 tensors\n"


def test_cli_emits_rank_two_matmul() -> None:
    result = _run_cli("--emit-mlir", "examples/matmul_lowering.json")

    assert result.returncode == 0, result.stderr
    assert "linalg.matmul ins(%lhs, %rhs : tensor<2x3xf32>, tensor<3x4xf32>)" in result.stdout
    assert "return %result : tensor<2x4xf32>" in result.stdout


def test_emitter_reuses_one_argument_for_a_repeated_operand() -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    payload["inputs"] = {"lhs": {"shape": [2, 3, 3], "dtype": "f32"}}
    payload["ops"][0]["inputs"] = ["lhs", "lhs"]

    module = emit_matmul_mlir(payload)

    assert "@matmul(%lhs: tensor<2x3x3xf32>) -> tensor<2x3x3xf32>" in module
    assert "linalg.batch_matmul ins(%lhs, %lhs :" in module


@pytest.mark.parametrize("option", ["--compact", "--optimize", "--lower-matmul"])
def test_cli_rejects_conflicting_report_modes(option: str) -> None:
    result = _run_cli("--emit-mlir", option, RANK3_FIXTURE)

    assert result.returncode == 2
    assert result.stdout == ""
    assert f"--emit-mlir cannot be combined with {option}" in result.stderr


def test_cli_emission_requires_a_single_graph() -> None:
    result = _run_cli("--emit-mlir", "--benchmark", "benchmarks/target_bounds.json")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "--emit-mlir requires a single graph path" in result.stderr


@pytest.mark.parametrize("operand", ["lhs", "rhs"])
def test_cli_rejects_singleton_batch_broadcast(tmp_path: Path, operand: str) -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    payload["inputs"][operand]["shape"][0] = 1
    fixture = tmp_path / "broadcast.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", fixture)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "error: rank-3 matmul requires equal batch dimensions\n"


@pytest.mark.parametrize("shape", [(1, 2, 4), (2, 3, 4), (2, 2, 5), (2, 4)])
def test_emitter_rejects_inexact_batched_result_shape(shape: tuple[int, ...]) -> None:
    inputs = {
        "lhs": Tensor("lhs", (2, 2, 3), "f32"),
        "rhs": Tensor("rhs", (2, 3, 4), "f32"),
    }
    graph = Graph(
        "batch",
        inputs,
        (Operation("matmul", "matmul", ("lhs", "rhs"), "output"),),
        ("output",),
        {**inputs, "output": Tensor("output", shape, "f32")},
    )

    with pytest.raises(MatmulMlirEmissionError, match="inferred matmul result shape"):
        emit_matmul_mlir_graph(graph)


@pytest.mark.parametrize(
    ("rhs_shape", "message"),
    [
        ([3, 4], "requires two rank-2 or two rank-3 tensors"),
        ([2, 5, 4], "dimensions do not align"),
        ([2, 3, 2**63], "requires positive signed 64-bit shape dimensions"),
    ],
)
def test_cli_rejects_unsupported_operand_shapes(
    tmp_path: Path, rhs_shape: list[int], message: str
) -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    payload["inputs"]["rhs"]["shape"] = rhs_shape
    fixture = tmp_path / "unsupported.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", fixture)

    assert result.returncode == 2
    assert result.stdout == ""
    assert message in result.stderr


def test_emitter_rejects_non_f32_matmul() -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    for tensor in payload["inputs"].values():
        tensor["dtype"] = "f16"

    with pytest.raises(MatmulMlirEmissionError, match="only supports f32 tensors"):
        emit_matmul_mlir(payload)


def test_cli_rejects_multi_operation_graph() -> None:
    result = _run_cli("--emit-mlir", "examples/matmul_bias_relu.json")

    assert result.returncode == 2
    assert result.stdout == ""
    assert "requires exactly one matmul operation" in result.stderr
