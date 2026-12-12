"""Runs model-generated pandas/matplotlib code in a separate Python process.

NOTE: this isolates crashes and infinite loops (timeout), but it is NOT a security
sandbox. The code can still touch your files. Only use with data/users you trust.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1]

_RUNNER = r'''
import sys, traceback
sys.path.insert(0, {src_dir!r})
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from da_agents.data import load_dataset

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
df = load_dataset({data_path!r})
ns = {{"df": df, "pd": pd, "np": np, "plt": plt}}
code = open({code_path!r}, encoding="utf-8").read()
try:
    exec(compile(code, "<agent_code>", "exec"), ns)
except Exception:
    traceback.print_exc()
    sys.exit(1)
finally:
    for i, num in enumerate(plt.get_fignums()):
        fig = plt.figure(num)
        path = f"{{ {out_dir!r} }}/{prefix}_{{i}}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        print("__FIGURE__" + path)
'''


@dataclass
class ExecResult:
    ok: bool
    stdout: str
    error: str = ""
    figures: list[str] = field(default_factory=list)


def run_code(code: str, data_path: str, output_dir: str, timeout: int = 60, max_output: int = 6000) -> ExecResult:
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "fig_" + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmp:
        code_path = Path(tmp) / "agent_code.py"
        code_path.write_text(code, encoding="utf-8")
        runner_path = Path(tmp) / "runner.py"
        runner_path.write_text(
            _RUNNER.format(
                src_dir=str(_SRC_DIR),
                data_path=str(Path(data_path).resolve()),
                code_path=str(code_path),
                out_dir=out_dir.as_posix(),
                prefix=prefix,
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
                encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return ExecResult(ok=False, stdout="", error=f"Code timed out after {timeout} seconds.")

    figures, out_lines = [], []
    for line in proc.stdout.splitlines():
        if line.startswith("__FIGURE__"):
            figures.append(line[len("__FIGURE__"):])
        else:
            out_lines.append(line)
    stdout = "\n".join(out_lines)
    if len(stdout) > max_output:
        stdout = stdout[:max_output] + f"\n... [truncated {len(stdout) - max_output} chars]"
    if proc.returncode != 0:
        return ExecResult(ok=False, stdout=stdout, error=proc.stderr[-3000:], figures=figures)
    return ExecResult(ok=True, stdout=stdout, figures=figures)
