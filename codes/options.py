"""MAPSI options dataclass."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MapsiOptions:
    """Options for MAPSI inversion."""

    N: int = 42
    folds: int = 20
    regularizer: str = "ridge"
    lambdas: np.ndarray = field(default_factory=lambda: np.logspace(-3, 4, 30)[::-1])
    cvsplit: float = 0.5
    mctrials: int = 100_000
    optimality: float = 1e-8
    steptol: float = 1e-12
    n_sub: int = 4
    n_jobs: int = -1  # joblib; -1 = all cores

    def __post_init__(self) -> None:
        self.N = int(self.N)
        if self.N < 3:
            raise ValueError("N must be >= 3")
        self.folds = int(self.folds)
        if self.folds <= 0:
            raise ValueError("folds must be positive")
        if self.regularizer != "ridge":
            raise ValueError("Only 'ridge' regularizer is implemented")
        self.lambdas = np.sort(np.asarray(self.lambdas, dtype=np.float64))[::-1]
        if self.lambdas.size == 0:
            raise ValueError("lambdas must be nonempty")
        if not (0.0 <= self.cvsplit <= 1.0):
            raise ValueError("cvsplit must be in [0, 1]")
        self.mctrials = int(self.mctrials)
        self.n_sub = int(self.n_sub)
