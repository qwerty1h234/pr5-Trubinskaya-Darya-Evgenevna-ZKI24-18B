"""Универсальная минимизация методом итерационного локального поиска."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import math
import random
from typing import Generic, TypeVar

State = TypeVar("State")


@dataclass(frozen=True)
class OptimizationResult(Generic[State]):
    """Лучшее состояние, значение целевой функции и число итераций."""

    state: State
    value: float
    iterations: int


# pylint: disable-next=too-many-arguments
def minimize(initial: State, objective: Callable[[State], float],
             improve: Callable[[State], State], perturb: Callable[[State, random.Random], State],
             *, iterations: int = 20, seed: int = 42,
             callback: Callable[[int, float], None] | None = None) -> OptimizationResult[State]:
    """Минимизировать произвольную функцию с заданными локальным поиском и возмущением.

    Состояние может быть числом, списком, перестановкой или другим копируемым
    объектом. improve возвращает локально улучшенное состояние, perturb —
    новое состояние для выхода из текущего минимума. Лучшее решение сохраняется
    независимо от промежуточного ухудшения. Переданный initial не изменяется.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a non-negative integer")
    generator = random.Random(seed)
    best = deepcopy(initial)
    best_value = float(objective(best))
    if not math.isfinite(best_value):
        raise ValueError("The objective must return a finite number")
    current = deepcopy(best)
    for iteration in range(iterations + 1):
        candidate = improve(deepcopy(current))
        value = float(objective(candidate))
        if not math.isfinite(value):
            raise ValueError("The objective must return a finite number")
        if value < best_value:
            best, best_value = deepcopy(candidate), value
        if callback is not None:
            callback(iteration, best_value)
        if iteration < iterations:
            base = best if iteration % 5 == 4 else candidate
            current = perturb(deepcopy(base), generator)
    return OptimizationResult(best, best_value, iterations)
