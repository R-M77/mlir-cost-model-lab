"""CLI regressions for input that exceeds Python's JSON decoder limits."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "cost_model", *args],
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "PYTHONINTMAXSTRDIGITS": "4300",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("limit", ["integer", "nesting"])
@pytest.mark.parametrize(
    ("args", "prefix", "schema_error"),
    [
        pytest.param((), "invalid JSON", "graph JSON must contain an object", id="graph"),
        pytest.param(
            ("--benchmark",),
            "invalid benchmark JSON",
            "benchmark[0] must be a non-empty string",
            id="benchmark",
        ),
        pytest.param(
            ("--benchmark", str(REPO_ROOT / "benchmarks" / "target_bounds.json"), "--budget"),
            "invalid budget JSON",
            "invalid budget must contain an object",
            id="budget",
        ),
    ],
)
def test_json_decoder_limit_cli(
    tmp_path: Path, args: tuple[str, ...], prefix: str, schema_error: str, limit: str
) -> None:
    path = tmp_path / "input.json"
    if limit == "integer":
        path.write_text("1" * 4301, encoding="utf-8")
        expected = {f"error: {prefix}: numeric value exceeds decoder limits\n"}
    else:
        path.write_text("[" * 2000 + "0" + "]" * 2000, encoding="utf-8")
        # Python versions that decode this depth still reject the nested array.
        expected = {
            f"error: {prefix}: nesting exceeds decoder limits\n",
            f"error: {schema_error}\n",
        }

    result = _run_cli(*args, str(path))

    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert result.stderr in expected
