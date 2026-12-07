"""Formatting of result tables."""

import numpy as np


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    std = np.std(arr, ddof=1) if arr.size > 1 else float("nan")
    return f"{np.mean(arr):.3f} ± {std:.3f}"


def to_markdown(df):
    def cell(v):
        return f"{v:g}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.to_numpy()]
    return "\n".join(lines)
