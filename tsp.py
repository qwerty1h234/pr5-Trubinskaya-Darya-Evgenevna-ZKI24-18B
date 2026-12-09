"""Эвристика евклидовой задачи коммивояжёра: 2-opt, Or-opt и двойной мост."""

from collections.abc import Callable, Sequence
import math
import random

import numpy as np

from optimizer import OptimizationResult, minimize

Point = tuple[float, float]
Candidates = list[list[tuple[int, float]]]
EPSILON = 1e-9


def _distance(points: list[Point], first: int, second: int) -> float:
    """Евклидово расстояние между двумя вершинами."""
    return math.hypot(points[first][0] - points[second][0], points[first][1] - points[second][1])


def _candidates(points: np.ndarray, count: int) -> Candidates:
    """Найти ближайшие вершины, не сохраняя полную квадратную матрицу расстояний."""
    result = []
    count = min(count, len(points) - 1)
    if not count:
        return [[] for _ in points]
    for index, point in enumerate(points):
        distances = np.hypot(points[:, 0] - point[0], points[:, 1] - point[1])
        distances[index] = np.inf
        cutoff = float(np.partition(distances, count - 1)[count - 1])
        closer = np.flatnonzero(distances < cutoff)
        tied = np.flatnonzero(distances == cutoff)[:count - len(closer)]
        selected = np.concatenate((closer, tied))
        ordered = sorted((int(other) for other in selected), key=lambda other, values=distances: (values[other], other))
        result.append([(other, float(distances[other])) for other in ordered])
    return result


def _positions(route: list[int]) -> list[int]:
    """Построить обратное отображение вершины в позицию маршрута."""
    result = [0] * len(route)
    for position, city in enumerate(route):
        result[city] = position
    return result


class _TourState:
    """Маршрут и кэш длин рёбер для быстрой проверки локальных перестановок."""

    def __init__(self, route: list[int], points: list[Point]) -> None:
        """Подготовить длины исходящих рёбер и позиции городов."""
        self.route = route
        self.points = points
        self.positions = _positions(route)
        self.edges = [_distance(points, city, route[(index + 1) % len(route)]) for index, city in enumerate(route)]

    def exchange(self, first: int, second: int, distance: float, incoming: bool = False) -> bool:
        """Проверить и применить 2-opt для исходящих либо входящих рёбер двух вершин."""
        size = len(self.route)
        left, right = sorted(((first - int(incoming)) % size, (second - int(incoming)) % size))
        if left == right or right - left == 1 or right - left == size - 1:
            return False
        old = self.edges[left] + self.edges[right]
        if distance >= old - EPSILON:
            return False
        if incoming:
            new_edges = _distance(self.points, self.route[left], self.route[right]), distance
        else:
            new_edges = distance, _distance(self.points, self.route[(left + 1) % size], self.route[(right + 1) % size])
        if sum(new_edges) >= old - EPSILON:
            return False
        self.route[left + 1:right + 1] = reversed(self.route[left + 1:right + 1])
        self.edges[left + 1:right] = reversed(self.edges[left + 1:right])
        self.edges[left], self.edges[right] = new_edges
        for position in range(left + 1, right + 1):
            self.positions[self.route[position]] = position
        return True

    def relocate(self, index: int, length: int, target: int, bridge: float) -> bool:
        """Перенести цепочку после target только при строгом уменьшении длины."""
        other = self.positions[target]
        if index - 1 <= other < index + length:
            return False
        size = len(self.route)
        shortcut = _distance(self.points, self.route[index - 1], self.route[(index + length) % size])
        last_after = _distance(self.points, self.route[index + length - 1], self.route[(other + 1) % size])
        old = self.edges[index - 1] + self.edges[index + length - 1] + self.edges[other]
        if shortcut + bridge + last_after >= old - EPSILON:
            return False
        self._move(index, length, other, (shortcut, bridge, last_after))
        return True

    def _move(self, index: int, length: int, other: int, new_edges: tuple[float, float, float]) -> None:
        """Обновить перестановку и кэш после принятого переноса цепочки."""
        piece = self.route[index:index + length]
        internal = self.edges[index:index + length - 1]
        del self.route[index:index + length]
        del self.edges[index:index + length]
        self.edges[index - 1] = new_edges[0]
        if other > index:
            other -= length
        self.route[other + 1:other + 1] = piece
        self.edges[other] = new_edges[1]
        self.edges[other + 1:other + 1] = internal + [new_edges[2]]
        self.positions = _positions(self.route)


def _two_opt(route: list[int], points: list[Point], neighbors: Candidates) -> int:
    """Улучшать маршрут заменой двух рёбер в обоих направлениях обхода."""
    state = _TourState(route, points)
    changes = 0
    while True:
        improved = 0
        for index, city in enumerate(route):
            for other, distance in neighbors[city]:
                position = state.positions[other]
                if state.exchange(index, position, distance) or state.exchange(index, position, distance, True):
                    improved += 1
                    break
        changes += improved
        if not improved:
            return changes


def _or_opt(route: list[int], points: list[Point], neighbors: Candidates, length: int) -> int:
    """Перенести цепочки из одной–трёх вершин на более выгодные позиции."""
    state = _TourState(route, points)
    changes = 0
    for index in range(1, len(route) - length + 1):
        for target, bridge in neighbors[route[index]]:
            if state.relocate(index, length, target, bridge):
                changes += 1
                break
    return changes


class TourProblem:
    """Задача замкнутого обхода всех точек с фиксированной стартовой вершиной."""

    def __init__(self, coordinates: Sequence[Point], start: int = 0, neighbors: int = 32) -> None:
        """Проверить координаты и подготовить списки ближайших соседей."""
        array = np.asarray(coordinates, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] == 0 or not np.isfinite(array).all():
            raise ValueError("Нужен непустой набор точек с двумя конечными координатами.")
        if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < len(array):
            raise ValueError("Неверный индекс начального пункта.")
        if isinstance(neighbors, bool) or not isinstance(neighbors, int) or neighbors < 1:
            raise ValueError("Количество соседей должно быть положительным целым числом.")
        self.points = [tuple(map(float, point)) for point in array]
        self.start = start
        self.neighbors = _candidates(array, neighbors)

    def initial_route(self) -> list[int]:
        """Создать начальный маршрут методом ближайшего непосещённого соседа."""
        array = np.asarray(self.points)
        used = np.zeros(len(array), dtype=bool)
        current = self.start
        route = [current]
        used[current] = True
        for _ in range(len(array) - 1):
            distances = np.hypot(array[:, 0] - array[current, 0], array[:, 1] - array[current, 1])
            distances[used] = np.inf
            current = int(np.argmin(distances))
            used[current] = True
            route.append(current)
        return route

    def validate(self, route: list[int]) -> None:
        """Проверить старт и ровно одно посещение каждой вершины."""
        if len(route) != len(self.points) or not route or route[0] != self.start:
            raise ValueError("Маршрут должен включать все пункты и начинаться с указанного пункта.")
        if sorted(route) != list(range(len(self.points))):
            raise ValueError("В маршруте должны присутствовать все пункты без повторений.")

    def objective(self, route: list[int]) -> float:
        """Вычислить полную длину, включая возвращение к началу."""
        return math.fsum(_distance(self.points, first, second) for first, second in zip(route, route[1:] + route[:1]))

    def improve(self, route: list[int]) -> list[int]:
        """Чередовать 2-opt и переносы цепочек до локального минимума."""
        self.validate(route)
        for _ in range(10):
            changes = _two_opt(route, self.points, self.neighbors)
            for length in (1, 2, 3):
                if len(route) > length + 2:
                    changes += _or_opt(route, self.points, self.neighbors, length)
            if not changes:
                break
        return route

    @staticmethod
    def perturb(route: list[int], generator: random.Random) -> list[int]:
        """Выполнить перестановку участков double-bridge, сохранив стартовую вершину."""
        if len(route) < 6:
            tail = route[1:]
            generator.shuffle(tail)
            return route[:1] + tail
        first, second, third, fourth = sorted(generator.sample(range(1, len(route)), 4))
        return route[:first] + route[third:fourth] + route[second:third] + route[first:second] + route[fourth:]


# pylint: disable-next=too-many-arguments
def solve(coordinates: Sequence[Point], start: int = 0, *, iterations: int = 60,
          neighbors: int = 32, seed: int = 42,
          callback: Callable[[int, float], None] | None = None) -> OptimizationResult[list[int]]:
    """Построить начальный маршрут и выполнить iterations вызовов локального поиска.

    При iterations=0 возвращается маршрут ближайшего соседа без 2-opt и Or-opt.
    """
    problem = TourProblem(coordinates, start, neighbors)
    result = minimize(problem.initial_route(), problem.objective, problem.improve, problem.perturb,
                      iterations=iterations, seed=seed, callback=callback)
    problem.validate(result.state)
    return result
