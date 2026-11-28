"""Generate small synthetic data in the exact C-MAPSS file format.

Used only by the test suite and for smoke-testing the pipeline when the real
dataset isn't present. Numbers produced from this data are NOT research results.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import COLUMNS


def _engine(rng, unit, life, stop=None):
    rows = []
    n = life if stop is None else stop
    const = [0, 4, 5, 9, 15, 17, 18]  # constant sensors, like FD001
    base = rng.normal(0, 1, 21)
    base[const] = 0
    sens = rng.uniform(0.5, 2.0, 21)
    sens[const] = 0
    for c in range(1, n + 1):
        wear = np.exp(4 * c / life) - 1  # exponential degradation toward failure
        s = 500 + base + sens * wear + rng.normal(0, 0.3, 21) * (sens > 0)
        settings = rng.normal(0, 0.002, 3)
        rows.append([unit, c, *settings, *s])
    return rows


def write_fake_subset(out_dir, subset="FD001", n_train=40, n_test=20, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    def dump(name, rows):
        with open(out / name, "w") as f:
            for r in rows:
                f.write(" ".join(f"{v:.4f}" if i > 1 else str(int(v)) for i, v in enumerate(r)) + "\n")

    train = []
    for u in range(1, n_train + 1):
        train += _engine(rng, u, int(rng.integers(150, 300)))
    test, rul = [], []
    for u in range(1, n_test + 1):
        life = int(rng.integers(150, 300))
        stop = int(rng.integers(40, life - 5))
        test += _engine(rng, u, life, stop)
        rul.append(life - stop)
    dump(f"train_{subset}.txt", train)
    dump(f"test_{subset}.txt", test)
    (out / f"RUL_{subset}.txt").write_text("\n".join(map(str, rul)) + "\n")
    assert len(COLUMNS) == 26
    return out
