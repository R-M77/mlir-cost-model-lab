"""Deterministic textual MLIR for matmul and a narrow matmul epilogue."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .models import Graph, Tensor
from .parser import GraphValidationError, _infer_matmul_shape, _parse_graph, parse_graph


class MatmulMlirEmissionError(GraphValidationError):
    """Raised when a graph is outside the MLIR emitter's scope."""


def _validate_dense_f32_byte_sizes(*tensors: Tensor) -> None:
    for tensor in tensors:
        if tensor.nbytes >= 2**63:
            raise MatmulMlirEmissionError(
                f"dense f32 byte size must be at most 2**63 - 1 for tensor {tensor.name!r}"
            )


def _shaped_f32_type(tensor: Tensor, container: str = "tensor") -> str:
    return f"{container}<{'x'.join(map(str, tensor.shape))}xf32>"


def emit_matmul_mlir_graph(graph: Graph, *, flatten_shared_rhs: bool = False) -> str:
    """Emit one standalone f32 matmul, optionally flattening the shared-RHS form."""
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

    shared_rhs = len(lhs.shape) == 3 and len(rhs.shape) == 2
    if flatten_shared_rhs and not shared_rhs:
        raise MatmulMlirEmissionError("flattening requires a rank-3 LHS and a shared rank-2 RHS")
    flat_rows = lhs.shape[0] * lhs.shape[1] if flatten_shared_rhs else None
    if flat_rows is not None and not 0 < flat_rows < 2**63:
        raise MatmulMlirEmissionError(
            "flattened B*M must be a positive signed 64-bit shape dimension"
        )

    # Flattening preserves the element counts of the LHS and the result.
    _validate_dense_f32_byte_sizes(lhs, rhs, output)
    lhs_type, rhs_type, output_type = map(_shaped_f32_type, (lhs, rhs, output))
    rhs_ssa = "%lhs" if lhs_name == rhs_name else "%rhs"
    arguments = f"%lhs: {lhs_type}"
    if lhs_name != rhs_name:
        arguments += f", {rhs_ssa}: {rhs_type}"
    accumulator_type = output_type
    contraction_result = "%result"
    collapse = expand = ""
    operands = f"ins(%lhs, {rhs_ssa} : {lhs_type}, {rhs_type}) outs(%zeroed : {output_type})"
    if flat_rows is not None:
        batch, rows, reduction = lhs.shape
        columns = rhs.shape[1]
        flat_lhs_type = f"tensor<{flat_rows}x{reduction}xf32>"
        accumulator_type = f"tensor<{flat_rows}x{columns}xf32>"
        reassociation = "[[0, 1], [2]]"
        collapse = (
            f"    %flat_lhs = tensor.collapse_shape %lhs {reassociation}"
            f" : {lhs_type} into {flat_lhs_type}\n"
        )
        contraction = (
            f"linalg.matmul ins(%flat_lhs, {rhs_ssa} : {flat_lhs_type}, {rhs_type})"
            f" outs(%zeroed : {accumulator_type})"
        )
        contraction_result = "%flat_result"
        expand = (
            f"    %result = tensor.expand_shape {contraction_result} {reassociation}"
            f" output_shape [{batch}, {rows}, {columns}] : {accumulator_type} into {output_type}\n"
        )
    elif shared_rhs:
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
        f"{collapse}"
        f"    %init = tensor.empty() : {accumulator_type}\n"
        "    %zero = arith.constant 0.0 : f32\n"
        f"    %zeroed = linalg.fill ins(%zero : f32) outs(%init : {accumulator_type})"
        f" -> {accumulator_type}\n"
        f"    {contraction_result} = {contraction} -> {accumulator_type}\n"
        f"{expand}"
        f"    return %result : {output_type}\n"
        "  }\n"
        "}\n"
    )


def emit_matmul_mlir(payload: Mapping[str, Any], *, flatten_shared_rhs: bool = False) -> str:
    """Validate a graph payload and emit its standalone matmul as textual MLIR."""
    # The report pipeline keeps its rank-2-only matmul rules.
    return emit_matmul_mlir_graph(
        _parse_graph(payload, allow_batched_matmul=True), flatten_shared_rhs=flatten_shared_rhs
    )


def emit_matmul_bias_relu_mlir(
    payload: Mapping[str, Any],
    *,
    destination_buffer: bool = False,
    c_interface: bool = False,
    strided_destination: bool = False,
) -> str:
    """Emit a rank-2 f32 matmul followed by a column-bias and ReLU epilogue.

    With destination_buffer=True, overwrite a caller-owned writable memref
    of the static result shape, disjoint from all inputs. The default layout is
    identity. With strided_destination=True, the caller instead provides a valid
    view with a nonnegative element offset, row stride at least N, and unit
    inner stride. The kernel does not validate the descriptor at runtime.
    With c_interface=True, also request LLVM's generated C wrapper for that ABI.
    """
    if c_interface and not destination_buffer:
        raise MatmulMlirEmissionError("C interface requires destination_buffer=True")
    if strided_destination and not destination_buffer:
        raise MatmulMlirEmissionError("strided destination requires destination_buffer=True")
    graph = parse_graph(payload)
    if tuple(op.kind for op in graph.operations) != ("matmul", "add", "relu"):
        raise MatmulMlirEmissionError("fused epilogue requires exactly matmul, add, and relu in order")
    matmul, add, relu = graph.operations
    lhs_name, rhs_name = matmul.inputs
    product_name, bias_name = add.inputs
    if product_name != matmul.output or relu.inputs != (add.output,):
        raise MatmulMlirEmissionError(
            "fused epilogue requires add(matmul result, bias) followed by relu"
        )
    operands = {lhs_name, rhs_name, bias_name}
    if len(operands) != 3 or operands != set(graph.inputs):
        raise MatmulMlirEmissionError(
            "fused epilogue requires exactly three distinct graph inputs: two matrices and a bias"
        )
    if graph.outputs != (relu.output,):
        raise MatmulMlirEmissionError("fused epilogue requires the relu result as the only output")

    lhs, rhs, bias = (graph.inputs[name] for name in (lhs_name, rhs_name, bias_name))
    if any(tensor.dtype != "f32" for tensor in (lhs, rhs, bias)):
        raise MatmulMlirEmissionError("fused epilogue only supports f32 tensors")
    columns = rhs.shape[1]
    if bias.shape not in ((columns,), (1, columns)):
        raise MatmulMlirEmissionError(
            "fused epilogue requires an exact bias shape [N] or [1, N] matching RHS columns"
        )
    if any(dim >= 2**63 for tensor in (lhs, rhs, bias) for dim in tensor.shape):
        raise MatmulMlirEmissionError("fused epilogue requires positive signed 64-bit shape dimensions")

    product = graph.values[matmul.output]
    _validate_dense_f32_byte_sizes(
        lhs, rhs, bias, product, graph.values[add.output], graph.values[relu.output]
    )
    container = "memref" if destination_buffer else "tensor"
    lhs_type, rhs_type, bias_type, result_type = (
        _shaped_f32_type(tensor, container) for tensor in (lhs, rhs, bias, product)
    )
    if strided_destination:
        rows, columns = product.shape
        result_type = f"memref<{rows}x{columns}xf32, strided<[?, 1], offset: ?>>"
    arguments = f"%lhs: {lhs_type}, %rhs: {rhs_type}, %bias: {bias_type}"
    matmul_inputs = f"ins(%lhs, %rhs : {lhs_type}, {rhs_type})"
    epilogue_dest = "%dest" if destination_buffer else "%product"
    bias_indices = "n" if len(bias.shape) == 1 else "0, n"
    epilogue = (
        "linalg.generic {\n"
        f"      indexing_maps = [affine_map<(m, n) -> ({bias_indices})>, affine_map<(m, n) -> (m, n)>],\n"
        '      iterator_types = ["parallel", "parallel"]\n'
        f"    }} ins(%bias : {bias_type}) outs({epilogue_dest} : {result_type}) {{\n"
        "    ^bb0(%column_bias: f32, %value: f32):\n"
        "      %sum = arith.addf %value, %column_bias : f32\n"
        "      %relu = arith.maximumf %sum, %zero : f32\n"
        "      linalg.yield %relu : f32\n"
        "    }"
    )
    if destination_buffer:
        destination = f"outs(%dest : {result_type})"
        attributes = " attributes {llvm.emit_c_interface}" if c_interface else ""
        return (
            "module {\n"
            f"  func.func @matmul_bias_relu_into({arguments}, %dest: {result_type}){attributes} {{\n"
            "    %zero = arith.constant 0.0 : f32\n"
            f"    linalg.fill ins(%zero : f32) {destination}\n"
            f"    linalg.matmul {matmul_inputs} {destination}\n"
            f"    {epilogue}\n"
            "    return\n"
            "  }\n"
            "}\n"
        )
    return (
        "module {\n"
        f"  func.func @matmul_bias_relu({arguments}) -> {result_type} {{\n"
        f"    %init = tensor.empty() : {result_type}\n"
        "    %zero = arith.constant 0.0 : f32\n"
        f"    %zeroed = linalg.fill ins(%zero : f32) outs(%init : {result_type}) -> {result_type}\n"
        f"    %product = linalg.matmul {matmul_inputs}"
        f" outs(%zeroed : {result_type}) -> {result_type}\n"
        f"    %result = {epilogue} -> {result_type}\n"
        f"    return %result : {result_type}\n"
        "  }\n"
        "}\n"
    )
