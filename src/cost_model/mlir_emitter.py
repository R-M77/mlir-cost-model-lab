"""Deterministic textual MLIR for a standalone matmul graph."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .models import Graph, Tensor
from .parser import GraphValidationError, _infer_matmul_shape, _parse_graph


class MatmulMlirEmissionError(GraphValidationError):
    """Raised when a graph is outside the MLIR emitter's scope."""


def _tensor_type(tensor: Tensor) -> str:
    return f"tensor<{'x'.join(map(str, tensor.shape))}xf32>"


def emit_matmul_mlir_graph(graph: Graph) -> str:
    """Emit one standalone f32 matmul: rank-2, equal-batch, or shared RHS."""
    if len(graph.operations) != 1 or graph.operations[0].kind != "matmul":
        raise MatmulMlirEmissionError("matmul MLIR emission requires exactly one matmul operation")
    (operation,) = graph.operations
    if len(operation.inputs) != 2 or set(graph.inputs) != set(operation.inputs):
        raise MatmulMlirEmissionError(
            "matmul MLIR emission requires only the matmul operands as inputs"
        )
    if graph.outputs != (operation.output,) or operation.output in graph.inputs:
        raise MatmulMlirEmissionError(
            "matmul MLIR emission requires the matmul result as the only output"
        )

    lhs_name, rhs_name = operation.inputs
    lhs, rhs = graph.inputs[lhs_name], graph.inputs[rhs_name]
    output = graph.values.get(operation.output)
    if not all(isinstance(tensor, Tensor) for tensor in (lhs, rhs)) or not isinstance(output, Tensor):
        raise MatmulMlirEmissionError(
            "matmul MLIR emission requires operand and result tensor definitions"
        )
    for name, tensor in ((lhs_name, lhs), (rhs_name, rhs), (operation.output, output)):
        if tensor.name != name or graph.values.get(name) != tensor:
            raise MatmulMlirEmissionError(
                "matmul MLIR emission requires consistent graph value definitions"
            )
        if tensor.dtype != "f32":
            raise MatmulMlirEmissionError("matmul MLIR emission only supports f32 tensors")
        if not isinstance(tensor.shape, tuple) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or not 0 < dim < 2**63
            for dim in tensor.shape
        ):
            raise MatmulMlirEmissionError(
                "matmul MLIR emission requires positive signed 64-bit shape dimensions"
            )

    try:
        expected_shape = _infer_matmul_shape(lhs.shape, rhs.shape, allow_batched_matmul=True)
    except GraphValidationError as exc:
        raise MatmulMlirEmissionError(str(exc)) from exc
    if output.shape != expected_shape:
        raise MatmulMlirEmissionError("matmul MLIR emission requires the inferred matmul result shape")

    lhs_type, rhs_type, output_type = map(_tensor_type, (lhs, rhs, output))
    rhs_ssa = "%lhs" if lhs_name == rhs_name else "%rhs"
    arguments = f"%lhs: {lhs_type}"
    if lhs_name != rhs_name:
        arguments += f", {rhs_ssa}: {rhs_type}"
    operands = f"ins(%lhs, {rhs_ssa} : {lhs_type}, {rhs_type}) outs(%zeroed : {output_type})"
    if len(lhs.shape) == 3 and len(rhs.shape) == 2:
        contraction = (
            "linalg.generic {\n"
            "      indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>, "
            "affine_map<(b, m, n, k) -> (k, n)>, affine_map<(b, m, n, k) -> (b, m, n)>],\n"
            '      iterator_types = ["parallel", "parallel", "parallel", "reduction"]\n'
            f"    }} {operands} {{\n"
            "    ^bb0(%a: f32, %b: f32, %acc: f32):\n"
            "      %product = arith.mulf %a, %b : f32\n"
            "      %sum = arith.addf %acc, %product : f32\n"
            "      linalg.yield %sum : f32\n"
            "    }"
        )
    else:
        linalg_op = "linalg.matmul" if len(lhs.shape) == 2 else "linalg.batch_matmul"
        contraction = f"{linalg_op} {operands}"
    return (
        "module {\n"
        f"  func.func @matmul({arguments}) -> {output_type} {{\n"
        f"    %init = tensor.empty() : {output_type}\n"
        "    %zero = arith.constant 0.0 : f32\n"
        f"    %zeroed = linalg.fill ins(%zero : f32) outs(%init : {output_type}) -> {output_type}\n"
        f"    %result = {contraction} -> {output_type}\n"
        f"    return %result : {output_type}\n"
        "  }\n"
        "}\n"
    )


def emit_matmul_mlir(payload: Mapping[str, Any]) -> str:
    """Validate a graph payload and emit its standalone matmul as textual MLIR."""
    # The report pipeline keeps its rank-2-only matmul rules.
    return emit_matmul_mlir_graph(_parse_graph(payload, allow_batched_matmul=True))
