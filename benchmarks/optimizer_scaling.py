"""Time complete optimizer reports on synthetic chains with different output counts."""

from statistics import median
from time import perf_counter_ns

from cost_model import optimize_graph, parse_graph


def chain(size: int, stride: int):
    return parse_graph({
        "name": "relu_chain",
        "inputs": {"v0": {"shape": [32], "dtype": "f32"}},
        "ops": [
            {"name": f"r{i}", "op": "relu", "inputs": [f"v{i - 1}"], "outputs": [f"v{i}"]}
            for i in range(1, size + 1)
        ],
        "outputs": [f"v{i}" for i in range(stride, size + 1, stride)],
    })


def main() -> None:
    print("operations,outputs,fusions,median_ms")
    for size in (1000, 4000, 8000):
        for stride in (size, 2):
            graph = chain(size, stride)
            expected = size - len(graph.outputs)
            optimize_graph(graph)  # Warm up outside the timing window.
            samples = []
            for _ in range(7):
                start = perf_counter_ns()
                report = optimize_graph(graph)
                samples.append(perf_counter_ns() - start)
                if len(report["optimized"]["applied_fusions"]) != expected:
                    raise RuntimeError("unexpected number of legal fusions")
                del report
            print(f"{size},{len(graph.outputs)},{expected},{median(samples) / 1e6:.3f}")


if __name__ == "__main__":
    main()
