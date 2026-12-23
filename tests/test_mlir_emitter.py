from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cost_model import (
    Graph,
    GraphValidationError,
    MatmulMlirEmissionError,
    Operation,
    Tensor,
    emit_matmul_bias_relu_mlir,
    emit_matmul_mlir,
    emit_matmul_mlir_graph,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RANK2_FIXTURE = REPO_ROOT / "examples" / "matmul_lowering.json"
RANK3_FIXTURE = REPO_ROOT / "examples" / "rank3_matmul.json"
SHARED_RHS_FIXTURE = REPO_ROOT / "examples" / "shared_rhs_matmul.json"
EPILOGUE_FIXTURE = REPO_ROOT / "examples" / "matmul_bias_relu.json"
SINGLETON_COLUMN_BIAS_FIXTURE = REPO_ROOT / "examples" / "matmul_singleton_column_bias.json"
FUSED_ABIS = [
    pytest.param((), id="tensor"),
    pytest.param(("--destination-buffer",), id="destination"),
    pytest.param(("--destination-buffer", "--emit-c-interface"), id="c-interface"),
    pytest.param(("--destination-buffer", "--strided-destination"), id="strided-destination"),
    pytest.param(
        ("--destination-buffer", "--strided-destination", "--emit-c-interface"),
        id="strided-c-interface",
    ),
]


def _run_cli(*args: str | Path, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cost_model", *args],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def test_cli_help_mentions_shared_rank_two_rhs() -> None:
    result = _run_cli("--help")

    assert result.returncode == 0, result.stderr
    assert "shared rank-2 RHS" in " ".join(result.stdout.split())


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


def test_cli_emits_exact_mlir_for_shared_rhs_matmul() -> None:
    result = _run_cli("--emit-mlir", SHARED_RHS_FIXTURE)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == """module {
  func.func @matmul(%lhs: tensor<2x2x3xf32>, %rhs: tensor<3x4xf32>) -> tensor<2x2x4xf32> {
    %init = tensor.empty() : tensor<2x2x4xf32>
    %zero = arith.constant 0.0 : f32
    %zeroed = linalg.fill ins(%zero : f32) outs(%init : tensor<2x2x4xf32>) -> tensor<2x2x4xf32>
    %result = linalg.generic {
      indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>, affine_map<(b, m, n, k) -> (k, n)>, affine_map<(b, m, n, k) -> (b, m, n)>],
      iterator_types = ["parallel", "parallel", "parallel", "reduction"]
    } ins(%lhs, %rhs : tensor<2x2x3xf32>, tensor<3x4xf32>) outs(%zeroed : tensor<2x2x4xf32>) {
    ^bb0(%a: f32, %b: f32, %acc: f32):
      %product = arith.mulf %a, %b : f32
      %sum = arith.addf %acc, %product : f32
      linalg.yield %sum : f32
    } -> tensor<2x2x4xf32>
    return %result : tensor<2x2x4xf32>
  }
}
"""


@pytest.mark.parametrize("flag", ["--flatten-shared-rhs", "--f"], ids=["full-flag", "legacy-prefix"])
def test_cli_emits_exact_mlir_for_flattened_shared_rhs_matmul(flag: str) -> None:
    result = _run_cli("--emit-mlir", flag, SHARED_RHS_FIXTURE)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == """module {
  func.func @matmul(%lhs: tensor<2x2x3xf32>, %rhs: tensor<3x4xf32>) -> tensor<2x2x4xf32> {
    %flat_lhs = tensor.collapse_shape %lhs [[0, 1], [2]] : tensor<2x2x3xf32> into tensor<4x3xf32>
    %init = tensor.empty() : tensor<4x4xf32>
    %zero = arith.constant 0.0 : f32
    %zeroed = linalg.fill ins(%zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
    %flat_result = linalg.matmul ins(%flat_lhs, %rhs : tensor<4x3xf32>, tensor<3x4xf32>) outs(%zeroed : tensor<4x4xf32>) -> tensor<4x4xf32>
    %result = tensor.expand_shape %flat_result [[0, 1], [2]] output_shape [2, 2, 4] : tensor<4x4xf32> into tensor<2x2x4xf32>
    return %result : tensor<2x2x4xf32>
  }
}
"""


def test_analysis_still_rejects_batched_matmul() -> None:
    result = _run_cli(RANK3_FIXTURE)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "error: matmul requires two rank-2 tensors\n"


@pytest.mark.parametrize("args", [(), ("--lower-matmul",)], ids=["analysis", "lowering"])
def test_reports_still_reject_shared_rhs_matmul(args: tuple[str, ...]) -> None:
    result = _run_cli(*args, SHARED_RHS_FIXTURE)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "error: matmul requires two rank-2 tensors\n"


def test_cli_emits_rank_two_matmul() -> None:
    result = _run_cli("--emit-mlir", "examples/matmul_lowering.json")

    assert result.returncode == 0, result.stderr
    assert "linalg.matmul ins(%lhs, %rhs : tensor<2x3xf32>, tensor<3x4xf32>)" in result.stdout
    assert "return %result : tensor<2x4xf32>" in result.stdout


def test_cli_rejects_out_of_range_dense_matmul_result(tmp_path: Path) -> None:
    payload = json.loads(RANK2_FIXTURE.read_text(encoding="utf-8"))
    # Both operands fit; the result is the first out-of-range f32 size (2**63 bytes).
    payload["inputs"]["lhs"]["shape"] = [2**30, 1]
    payload["inputs"]["rhs"]["shape"] = [1, 2**31]
    fixture = tmp_path / "dense-result-overflow.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", fixture)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert result.stderr == (
        "error: dense f32 byte size must be at most 2**63 - 1 for tensor 'output'\n"
    )


def test_emitter_accepts_largest_in_range_dense_f32_footprint() -> None:
    payload = json.loads(RANK2_FIXTURE.read_text(encoding="utf-8"))
    columns = (2**63 - 1) // 4  # The RHS and result both occupy 2**63 - 4 bytes.
    payload["inputs"]["lhs"]["shape"] = [1, 1]
    payload["inputs"]["rhs"]["shape"] = [1, columns]

    module = emit_matmul_mlir(payload)

    assert f"return %result : tensor<1x{columns}xf32>" in module


@pytest.mark.parametrize(("rows", "columns", "operand"), [(2, 1, "lhs"), (1, 2, "rhs")])
def test_emitter_rejects_independently_oversized_dense_operand(
    rows: int, columns: int, operand: str
) -> None:
    payload = json.loads(RANK2_FIXTURE.read_text(encoding="utf-8"))
    # Only the named operand reaches 2**63 bytes; the result has two elements.
    payload["inputs"]["lhs"]["shape"] = [rows, 2**60]
    payload["inputs"]["rhs"]["shape"] = [2**60, columns]

    with pytest.raises(MatmulMlirEmissionError, match=f"dense f32 byte size .* tensor '{operand}'"):
        emit_matmul_mlir(payload)


@pytest.mark.parametrize(
    ("fixture", "rhs_shape", "flatten_shared_rhs"),
    [
        (RANK3_FIXTURE, [2, 1, 2**31], False),
        (SHARED_RHS_FIXTURE, [1, 2**31], False),
        (SHARED_RHS_FIXTURE, [1, 2**31], True),
    ],
    ids=["equal-batch", "shared-rhs", "flattened-shared-rhs"],
)
def test_emitter_rejects_out_of_range_batched_dense_result(
    fixture: Path, rhs_shape: list[int], flatten_shared_rhs: bool
) -> None:
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    # B*M fits in a dimension, and only the result reaches 2**63 bytes.
    payload["inputs"]["lhs"]["shape"] = [2, 2**29, 1]
    payload["inputs"]["rhs"]["shape"] = rhs_shape

    with pytest.raises(MatmulMlirEmissionError, match="dense f32 byte size .* tensor 'output'"):
        emit_matmul_mlir(payload, flatten_shared_rhs=flatten_shared_rhs)


@pytest.mark.parametrize(
    "fixture", ["examples/matmul_lowering.json", RANK3_FIXTURE], ids=["rank-2", "equal-batch"]
)
def test_cli_flattening_rejects_other_matmul_shapes(fixture: str | Path) -> None:
    result = _run_cli("--emit-mlir", "--flatten-shared-rhs", fixture)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert result.stderr == (
        "error: flattening requires a rank-3 LHS and a shared rank-2 RHS\n"
    )


def test_cli_flattening_rejects_first_out_of_range_row_count(tmp_path: Path) -> None:
    payload = json.loads(SHARED_RHS_FIXTURE.read_text(encoding="utf-8"))
    # Each original dimension fits in signed i64, but B*M is exactly 2**63.
    payload["inputs"]["lhs"]["shape"] = [2**62, 2, 3]
    fixture = tmp_path / "flatten-overflow.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", "--flatten-shared-rhs", fixture)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert result.stderr == "error: flattened B*M must be a positive signed 64-bit shape dimension\n"


def test_emitter_reuses_one_argument_for_a_repeated_operand() -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    payload["inputs"] = {"lhs": {"shape": [2, 3, 3], "dtype": "f32"}}
    payload["ops"][0]["inputs"] = ["lhs", "lhs"]

    module = emit_matmul_mlir(payload)

    assert "@matmul(%lhs: tensor<2x3x3xf32>) -> tensor<2x3x3xf32>" in module
    assert "linalg.batch_matmul ins(%lhs, %lhs :" in module


def test_graph_emitter_flattens_and_restores_batch_then_row() -> None:
    inputs = {
        "lhs": Tensor("lhs", (3, 2, 5), "f32"),
        "rhs": Tensor("rhs", (5, 4), "f32"),
    }
    graph = Graph(
        "shared_rhs",
        inputs,
        (Operation("matmul", "matmul", ("lhs", "rhs"), "output"),),
        ("output",),
        {**inputs, "output": Tensor("output", (3, 2, 4), "f32")},
    )

    module = emit_matmul_mlir_graph(graph, flatten_shared_rhs=True)

    assert "[[0, 1], [2]] : tensor<3x2x5xf32> into tensor<6x5xf32>" in module
    assert "output_shape [3, 2, 4] : tensor<6x4xf32> into tensor<3x2x4xf32>" in module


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


@pytest.mark.parametrize(
    "args",
    [("examples/matmul_lowering.json",), ("--benchmark", "benchmarks/target_bounds.json")],
    ids=["graph", "benchmark"],
)
def test_cli_flattening_requires_mlir_emission(args: tuple[str, ...]) -> None:
    result = _run_cli("--flatten-shared-rhs", *args)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert "--flatten-shared-rhs requires --emit-mlir" in result.stderr


@pytest.mark.parametrize(("operand", "batch_size"), [("lhs", 1), ("rhs", 1), ("rhs", 3)])
def test_cli_rejects_unequal_batches(tmp_path: Path, operand: str, batch_size: int) -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    payload["inputs"][operand]["shape"][0] = batch_size
    fixture = tmp_path / "broadcast.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", fixture)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "error: rank-3 matmul requires equal batch dimensions\n"


def test_cli_flattening_preserves_payload_validation_precedence(tmp_path: Path) -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    payload["inputs"]["rhs"]["shape"][0] = 3
    fixture = tmp_path / "unequal-batches.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", "--flatten-shared-rhs", fixture)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "error: rank-3 matmul requires equal batch dimensions\n"


@pytest.mark.parametrize(
    ("rhs_shape", "shape"),
    [
        ((2, 3, 4), (1, 2, 4)),
        ((2, 3, 4), (2, 3, 4)),
        ((2, 3, 4), (2, 2, 5)),
        ((2, 3, 4), (2, 4)),
        ((3, 4), (2, 4)),
    ],
)
def test_emitter_rejects_inexact_batched_result_shape(
    rhs_shape: tuple[int, ...], shape: tuple[int, ...]
) -> None:
    inputs = {
        "lhs": Tensor("lhs", (2, 2, 3), "f32"),
        "rhs": Tensor("rhs", rhs_shape, "f32"),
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
    ("lhs_shape", "rhs_shape", "message"),
    [
        ([2, 2, 3], [3], "a rank-3 lhs and rank-2 rhs"),
        ([2, 3], [2, 3, 4], "a rank-3 lhs and rank-2 rhs"),
        ([2, 2, 3], [2, 5, 4], "dimensions do not align"),
        ([2, 2, 3], [5, 4], "dimensions do not align"),
        ([2, 2, 3], [2, 3, 2**63], "requires positive signed 64-bit shape dimensions"),
    ],
)
def test_cli_rejects_unsupported_operand_shapes(
    tmp_path: Path, lhs_shape: list[int], rhs_shape: list[int], message: str
) -> None:
    payload = json.loads(RANK3_FIXTURE.read_text(encoding="utf-8"))
    payload["inputs"]["lhs"]["shape"] = lhs_shape
    payload["inputs"]["rhs"]["shape"] = rhs_shape
    fixture = tmp_path / "unsupported.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", fixture)

    assert result.returncode == 2
    assert result.stdout == ""
    assert message in result.stderr


def test_emitter_rejects_non_f32_matmul() -> None:
    payload = json.loads(SHARED_RHS_FIXTURE.read_text(encoding="utf-8"))
    for tensor in payload["inputs"].values():
        tensor["dtype"] = "f16"

    with pytest.raises(MatmulMlirEmissionError, match="only supports f32 tensors"):
        emit_matmul_mlir(payload)


def test_cli_emits_fused_bias_relu_epilogue() -> None:
    result = _run_cli("--emit-mlir", "--fuse-bias-relu", EPILOGUE_FIXTURE)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == """module {
  func.func @matmul_bias_relu(%lhs: tensor<2x3xf32>, %rhs: tensor<3x4xf32>, %bias: tensor<4xf32>) -> tensor<2x4xf32> {
    %init = tensor.empty() : tensor<2x4xf32>
    %zero = arith.constant 0.0 : f32
    %zeroed = linalg.fill ins(%zero : f32) outs(%init : tensor<2x4xf32>) -> tensor<2x4xf32>
    %product = linalg.matmul ins(%lhs, %rhs : tensor<2x3xf32>, tensor<3x4xf32>) outs(%zeroed : tensor<2x4xf32>) -> tensor<2x4xf32>
    %result = linalg.generic {
      indexing_maps = [affine_map<(m, n) -> (n)>, affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%bias : tensor<4xf32>) outs(%product : tensor<2x4xf32>) {
    ^bb0(%column_bias: f32, %value: f32):
      %sum = arith.addf %value, %column_bias : f32
      %relu = arith.maximumf %sum, %zero : f32
      linalg.yield %relu : f32
    } -> tensor<2x4xf32>
    return %result : tensor<2x4xf32>
  }
}
"""


@pytest.mark.parametrize("abi_flags", FUSED_ABIS)
def test_cli_emits_fused_singleton_column_bias(abi_flags: tuple[str, ...]) -> None:
    flags = ("--emit-mlir", "--fuse-bias-relu", *abi_flags)
    result = _run_cli(*flags, SINGLETON_COLUMN_BIAS_FIXTURE)
    rank_one = _run_cli(*flags, EPILOGUE_FIXTURE)

    assert result.returncode == 0, result.stderr
    assert rank_one.returncode == 0, rank_one.stderr
    assert result.stderr == rank_one.stderr == ""
    container = "memref" if "--destination-buffer" in abi_flags else "tensor"
    assert result.stdout == rank_one.stdout.replace(
        f"{container}<4xf32>", f"{container}<1x4xf32>"
    ).replace("affine_map<(m, n) -> (n)>", "affine_map<(m, n) -> (0, n)>")


@pytest.mark.parametrize("abi_flags", FUSED_ABIS)
@pytest.mark.parametrize(
    "source", [EPILOGUE_FIXTURE, SINGLETON_COLUMN_BIAS_FIXTURE], ids=["rank-one", "rank-two"]
)
def test_cli_rejects_bias_first_fused_add(
    tmp_path: Path, source: Path, abi_flags: tuple[str, ...]
) -> None:
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["ops"][1]["inputs"] = ["bias", "product"]
    fixture = tmp_path / "bias-first.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", "--fuse-bias-relu", *abi_flags, fixture)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "error: fused epilogue requires add(matmul result, bias) followed by relu\n"


def test_cli_emits_fused_bias_relu_into_destination_buffer() -> None:
    result = _run_cli("--emit-mlir", "--fuse-bias-relu", "--destination-buffer", EPILOGUE_FIXTURE)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == """module {
  func.func @matmul_bias_relu_into(%lhs: memref<2x3xf32>, %rhs: memref<3x4xf32>, %bias: memref<4xf32>, %dest: memref<2x4xf32>) {
    %zero = arith.constant 0.0 : f32
    linalg.fill ins(%zero : f32) outs(%dest : memref<2x4xf32>)
    linalg.matmul ins(%lhs, %rhs : memref<2x3xf32>, memref<3x4xf32>) outs(%dest : memref<2x4xf32>)
    linalg.generic {
      indexing_maps = [affine_map<(m, n) -> (n)>, affine_map<(m, n) -> (m, n)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%bias : memref<4xf32>) outs(%dest : memref<2x4xf32>) {
    ^bb0(%column_bias: f32, %value: f32):
      %sum = arith.addf %value, %column_bias : f32
      %relu = arith.maximumf %sum, %zero : f32
      linalg.yield %relu : f32
    }
    return
  }
}
"""


def test_cli_and_api_request_only_the_llvm_c_interface_attribute() -> None:
    flags = ("--emit-mlir", "--fuse-bias-relu", "--destination-buffer")
    plain = _run_cli(*flags, EPILOGUE_FIXTURE)
    requested = _run_cli(*flags, "--emit-c-interface", EPILOGUE_FIXTURE)
    assert plain.returncode == requested.returncode == 0, requested.stderr
    assert plain.stderr == requested.stderr == ""
    assert requested.stdout == plain.stdout.replace(
        ") {\n", ") attributes {llvm.emit_c_interface} {\n", 1
    )
    payload = json.loads(EPILOGUE_FIXTURE.read_text(encoding="utf-8"))
    assert emit_matmul_bias_relu_mlir(payload, destination_buffer=True, c_interface=True) == requested.stdout
    assert emit_matmul_bias_relu_mlir(payload, destination_buffer=True, c_interface=False) == plain.stdout
    assert emit_matmul_bias_relu_mlir(payload, c_interface=False) == emit_matmul_bias_relu_mlir(payload)


def test_fused_epilogue_api_c_interface_requires_destination() -> None:
    payload = json.loads(EPILOGUE_FIXTURE.read_text(encoding="utf-8"))
    with pytest.raises(MatmulMlirEmissionError, match="C interface requires destination_buffer=True"):
        emit_matmul_bias_relu_mlir(payload, c_interface=True)


@pytest.mark.parametrize(
    "args",
    [(), (EPILOGUE_FIXTURE,), ("--emit-mlir", "--fuse-bias-relu", EPILOGUE_FIXTURE)],
    ids=["alone", "graph", "tensor"],
)
def test_cli_c_interface_requires_destination(args: tuple[str | Path, ...]) -> None:
    result = _run_cli("--emit-c-interface", *args)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1].endswith("error: --emit-c-interface requires --destination-buffer")


@pytest.mark.parametrize("prefix", ["--emit-c", "--emit-c-interfac"])
def test_cli_c_interface_requires_full_flag(prefix: str) -> None:
    result = _run_cli("--emit", "--fuse-bias-relu", "--destination-buffer", prefix, EPILOGUE_FIXTURE)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1].endswith(f"error: unrecognized arguments: {prefix}")


@pytest.mark.parametrize("destination", [(), ("--destination-buffer",)], ids=["tensor", "destination"])
def test_cli_preserves_legacy_emit_prefix(destination: tuple[str, ...]) -> None:
    args = ("--fuse-bias-relu", *destination, EPILOGUE_FIXTURE)
    exact = _run_cli("--emit-mlir", *args)
    legacy = _run_cli("--emit", *args)
    assert exact.returncode == legacy.returncode == 0, legacy.stderr
    assert exact.stderr == legacy.stderr == ""
    assert exact.stdout == legacy.stdout


@pytest.mark.parametrize("c_interface", [False, True], ids=["memref", "c-interface"])
def test_cli_and_api_change_only_the_strided_destination_type(c_interface: bool) -> None:
    c_option = ("--emit-c-interface",) if c_interface else ()
    abi = ("--destination-buffer", *c_option)
    dense = _run_cli("--emit-mlir", "--fuse-bias-relu", *abi, EPILOGUE_FIXTURE)
    strided = _run_cli("--emit", "--fuse-bias-relu", *abi, "--strided-destination", EPILOGUE_FIXTURE)
    assert dense.returncode == strided.returncode == 0, strided.stderr
    assert dense.stderr == strided.stderr == ""
    dense_type = "memref<2x4xf32>"
    strided_type = "memref<2x4xf32, strided<[?, 1], offset: ?>>"
    assert dense.stdout.count(dense_type) == 4  # Signature, fill, matmul, and epilogue.
    assert strided.stdout == dense.stdout.replace(dense_type, strided_type)
    payload = json.loads(EPILOGUE_FIXTURE.read_text(encoding="utf-8"))
    assert emit_matmul_bias_relu_mlir(
        payload, destination_buffer=True, c_interface=c_interface, strided_destination=True
    ) == strided.stdout
    assert emit_matmul_bias_relu_mlir(
        payload, destination_buffer=True, c_interface=c_interface, strided_destination=False
    ) == dense.stdout


def test_fused_epilogue_api_strided_destination_requires_destination_buffer() -> None:
    payload = json.loads(EPILOGUE_FIXTURE.read_text(encoding="utf-8"))
    with pytest.raises(MatmulMlirEmissionError, match="strided destination requires destination_buffer=True"):
        emit_matmul_bias_relu_mlir(payload, strided_destination=True)


@pytest.mark.parametrize("flags", [(), ("--emit-mlir", "--fuse-bias-relu")], ids=["alone", "tensor"])
def test_cli_strided_destination_requires_destination_buffer(flags: tuple[str, ...]) -> None:
    result = _run_cli(*flags, "--strided-destination", EPILOGUE_FIXTURE)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1].endswith("error: --strided-destination requires --destination-buffer")


@pytest.mark.parametrize("prefix", ["--strided", "--strided-destinatio"])
def test_cli_strided_destination_requires_full_flag(prefix: str) -> None:
    result = _run_cli("--emit", "--fuse-bias-relu", "--destination-buffer", prefix, EPILOGUE_FIXTURE)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1].endswith(f"error: unrecognized arguments: {prefix}")


def test_cli_preserves_escaped_strided_destination_filename(tmp_path: Path) -> None:
    filename = "--strided-destination"
    (tmp_path / filename).write_bytes(EPILOGUE_FIXTURE.read_bytes())
    flags = ("--emit", "--fuse-bias-relu", "--destination-buffer")
    dense = _run_cli(*flags, EPILOGUE_FIXTURE)
    escaped = _run_cli(*flags, "--", filename, cwd=tmp_path)
    assert dense.returncode == escaped.returncode == 0, escaped.stderr
    assert dense.stderr == escaped.stderr == ""
    assert escaped.stdout == dense.stdout


def test_cli_strided_destination_preserves_malformed_graph_error(tmp_path: Path) -> None:
    fixture = tmp_path / "malformed.json"
    fixture.write_text("{", encoding="utf-8")
    flags = ("--emit-mlir", "--fuse-bias-relu", "--destination-buffer")
    dense = _run_cli(*flags, fixture)
    strided = _run_cli(*flags, "--strided-destination", fixture)
    assert dense.returncode == strided.returncode == 2
    assert dense.stdout == strided.stdout == ""
    assert dense.stderr == strided.stderr


@pytest.mark.parametrize("abi_flags", FUSED_ABIS)
def test_cli_rejects_out_of_range_dense_fused_result(tmp_path: Path, abi_flags: tuple[str, ...]) -> None:
    payload = json.loads(EPILOGUE_FIXTURE.read_text(encoding="utf-8"))
    # The matmul and epilogue results exceed the bound; all three inputs fit.
    payload["inputs"]["lhs"]["shape"] = [2**30, 1]
    payload["inputs"]["rhs"]["shape"] = [1, 2**31]
    payload["inputs"]["bias"]["shape"] = [2**31]
    fixture = tmp_path / "dense-fused-overflow.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", "--fuse-bias-relu", *abi_flags, fixture)

    assert result.returncode == 2, result.stdout
    assert result.stdout == ""
    assert result.stderr == (
        "error: dense f32 byte size must be at most 2**63 - 1 for tensor 'product'\n"
    )


def test_fused_epilogue_api_uses_shapes_and_connections_not_source_names() -> None:
    payload = {
        "name": "not an MLIR symbol!",
        "inputs": {
            "bias?!": {"shape": [3], "dtype": "f32"},
            "right!": {"shape": [2, 3], "dtype": "f32"},
            "left!": {"shape": [1, 2], "dtype": "f32"},
        },
        "ops": [
            {"name": "first", "op": "matmul", "inputs": ["left!", "right!"], "outputs": ["p!"]},
            {"name": "second", "op": "add", "inputs": ["p!", "bias?!"], "outputs": ["a!"]},
            {"name": "third", "op": "relu", "inputs": ["a!"], "outputs": ["r!"]},
        ],
        "outputs": ["r!"],
    }

    module = emit_matmul_bias_relu_mlir(payload)
    assert module == emit_matmul_bias_relu_mlir(payload, destination_buffer=False)
    assert (
        "@matmul_bias_relu(%lhs: tensor<1x2xf32>, %rhs: tensor<2x3xf32>, %bias: tensor<3xf32>)"
        " -> tensor<1x3xf32>"
    ) in module
    assert "!" not in module

    into = emit_matmul_bias_relu_mlir(payload, destination_buffer=True)
    assert (
        "@matmul_bias_relu_into(%lhs: memref<1x2xf32>, %rhs: memref<2x3xf32>, "
        "%bias: memref<3xf32>, %dest: memref<1x3xf32>) {"
    ) in into
    assert "!" not in into


@pytest.mark.parametrize(
    ("flags", "diagnostic"),
    [
        ((), "--fuse-bias-relu requires --emit-mlir"),
        (
            ("--emit-mlir", "--flatten-shared-rhs"),
            "--fuse-bias-relu cannot be combined with --flatten-shared-rhs",
        ),
    ],
    ids=["requires-emission", "conflicts-with-flattening"],
)
def test_cli_rejects_invalid_fused_epilogue_flags(flags: tuple[str, ...], diagnostic: str) -> None:
    result = _run_cli(*flags, "--fuse-bias-relu", EPILOGUE_FIXTURE)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1].endswith(f"error: {diagnostic}")


@pytest.mark.parametrize(
    ("flags", "diagnostic"),
    [
        ((), "--destination-buffer requires --emit-mlir and --fuse-bias-relu"),
        (("--emit-mlir",), "--destination-buffer requires --emit-mlir and --fuse-bias-relu"),
        (("--fuse-bias-relu",), "--fuse-bias-relu requires --emit-mlir"),
        (
            ("--emit-mlir", "--fuse-bias-relu", "--f"),
            "--fuse-bias-relu cannot be combined with --flatten-shared-rhs",
        ),
    ],
    ids=["alone", "missing-fusion", "missing-emission", "flatten-prefix-conflict"],
)
def test_cli_rejects_invalid_destination_buffer_flags(flags: tuple[str, ...], diagnostic: str) -> None:
    result = _run_cli(*flags, "--destination-buffer", EPILOGUE_FIXTURE)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1].endswith(f"error: {diagnostic}")


@pytest.mark.parametrize("prefix", ["--d", "--dest"])
def test_cli_destination_buffer_requires_full_flag(prefix: str) -> None:
    result = _run_cli("--e", "--fu", prefix, EPILOGUE_FIXTURE)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1].endswith(f"error: unrecognized arguments: {prefix}")


FUSED_BIAS_SHAPE_ERROR = "fused epilogue requires an exact bias shape [N] or [1, N] matching RHS columns"
FUSED_EPILOGUE_ERRORS = {
    "singleton-vector-bias": FUSED_BIAS_SHAPE_ERROR,
    "singleton-cell-bias": FUSED_BIAS_SHAPE_ERROR,
    "row-varying-bias": FUSED_BIAS_SHAPE_ERROR,
    "column-vector-bias": FUSED_BIAS_SHAPE_ERROR,
    "rank-three-bias": FUSED_BIAS_SHAPE_ERROR,
    "incompatible-bias": "add inputs cannot be broadcast together",
    "incompatible-singleton-row-bias": "add inputs cannot be broadcast together",
    "bypassed-add": "fused epilogue requires add(matmul result, bias) followed by relu",
    "extra-output": "fused epilogue requires the relu result as the only output",
    "wrong-op": "fused epilogue requires exactly matmul, add, and relu in order",
    "extra-input": "fused epilogue requires exactly three distinct graph inputs: two matrices and a bias",
    "repeated-matrix": "fused epilogue requires exactly three distinct graph inputs: two matrices and a bias",
    "rank-three-matmul": "matmul requires two rank-2 tensors",
    "non-f32": "fused epilogue only supports f32 tensors",
    "i64-overflow": "fused epilogue requires positive signed 64-bit shape dimensions",
}


@pytest.mark.parametrize("abi_flags", FUSED_ABIS)
@pytest.mark.parametrize("case", FUSED_EPILOGUE_ERRORS)
def test_cli_rejects_unsupported_fused_epilogue(
    tmp_path: Path, case: str, abi_flags: tuple[str, ...]
) -> None:
    payload = json.loads(EPILOGUE_FIXTURE.read_text(encoding="utf-8"))
    match case:
        case "singleton-vector-bias":
            payload["inputs"]["bias"]["shape"] = [1]
        case "singleton-cell-bias":
            payload["inputs"]["bias"]["shape"] = [1, 1]
        case "row-varying-bias":
            payload["inputs"]["bias"]["shape"] = [2, 4]
        case "column-vector-bias":
            payload["inputs"]["bias"]["shape"] = [2, 1]
        case "rank-three-bias":
            payload["inputs"]["bias"]["shape"] = [1, 1, 4]
        case "incompatible-bias":
            payload["inputs"]["bias"]["shape"] = [5]
        case "incompatible-singleton-row-bias":
            payload["inputs"]["bias"]["shape"] = [1, 5]
        case "bypassed-add":
            payload["ops"][2]["inputs"] = ["product"]
        case "extra-output":
            payload["outputs"].append("product")
        case "wrong-op":
            payload["ops"][1]["op"] = "mul"
        case "extra-input":
            payload["inputs"]["unused"] = {"shape": [4], "dtype": "f32"}
        case "repeated-matrix":
            payload["inputs"]["lhs"]["shape"] = [4, 4]
            payload["ops"][0]["inputs"] = ["lhs", "lhs"]
        case "rank-three-matmul":
            payload["inputs"]["lhs"]["shape"] = [2, 2, 3]
        case "non-f32":
            for tensor in payload["inputs"].values():
                tensor["dtype"] = "f16"
        case "i64-overflow":
            payload["inputs"]["lhs"]["shape"][0] = 2**63
        case _:
            pytest.fail(f"unknown epilogue case: {case}")
    fixture = tmp_path / f"{case}.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")

    result = _run_cli("--emit-mlir", "--fuse-bias-relu", *abi_flags, fixture)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == f"error: {FUSED_EPILOGUE_ERRORS[case]}\n"


def test_fused_epilogue_api_keeps_validation_precedence() -> None:
    payload = json.loads(SINGLETON_COLUMN_BIAS_FIXTURE.read_text(encoding="utf-8"))
    bias = payload["inputs"]["bias"]
    bias.update(shape=[1, 5], dtype="f16")
    payload["ops"][1]["inputs"] = ["bias", "product"]

    with pytest.raises(GraphValidationError, match="^add inputs must have the same dtype$") as exc:
        emit_matmul_bias_relu_mlir(payload)
    assert type(exc.value) is GraphValidationError

    for tensor in payload["inputs"].values():
        tensor["dtype"] = "f16"
    with pytest.raises(GraphValidationError, match="^add inputs cannot be broadcast together$") as exc:
        emit_matmul_bias_relu_mlir(payload)
    assert type(exc.value) is GraphValidationError

    bias["shape"] = [2, 4]
    with pytest.raises(MatmulMlirEmissionError) as exc:
        emit_matmul_bias_relu_mlir(payload)
    assert str(exc.value) == "fused epilogue requires add(matmul result, bias) followed by relu"

    payload["ops"][1]["inputs"] = ["product", "bias"]
    with pytest.raises(MatmulMlirEmissionError, match="^fused epilogue only supports f32 tensors$"):
        emit_matmul_bias_relu_mlir(payload)

    for tensor in payload["inputs"].values():
        tensor["dtype"] = "f32"
    with pytest.raises(MatmulMlirEmissionError) as exc:
        emit_matmul_bias_relu_mlir(payload)
    assert str(exc.value) == FUSED_BIAS_SHAPE_ERROR


def test_cli_rejects_multi_operation_graph() -> None:
    result = _run_cli("--emit-mlir", EPILOGUE_FIXTURE)

    assert result.returncode == 2
    assert result.stdout == ""
    assert "requires exactly one matmul operation" in result.stderr
