"""Проверки универсального оптимизатора, маршрутов и выходных файлов."""

import csv
import itertools
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from data_io import City, data_hash, load_cities, save_result, verify_result
from optimizer import minimize
from tsp import TourProblem, _TourState, solve


class OptimizerTests(unittest.TestCase):
    """Проверить минимизацию задач, не связанных с маршрутами."""

    def test_zero_iterations(self) -> None:
        """При нуле только оценить копию исходного состояния, не выполняя поиск."""
        initial = [7]
        improve = Mock(side_effect=AssertionError("improve must not run"))
        perturb = Mock(side_effect=AssertionError("perturb must not run"))
        objective = Mock(side_effect=lambda state: state[0] ** 2)
        progress = Mock()
        result = minimize(initial, objective, improve, perturb, iterations=0, callback=progress)
        self.assertEqual(result.state, initial)
        self.assertIsNot(result.state, initial)
        self.assertEqual(result.value, 49)
        self.assertEqual(result.iterations, 0)
        improve.assert_not_called()
        perturb.assert_not_called()
        objective.assert_called_once()
        progress.assert_called_once_with(0, 49)

    def test_exact_iteration_count(self) -> None:
        """N итераций означают N улучшений и N-1 промежуточных возмущений."""
        for count in (1, 2, 5, 6, 12):
            with self.subTest(iterations=count):
                improve = Mock(side_effect=lambda value: value - 1)
                perturb = Mock(side_effect=lambda value, _generator: value)
                progress = Mock()
                result = minimize(100, float, improve, perturb, iterations=count, callback=progress)
                self.assertEqual(improve.call_count, count)
                self.assertEqual(perturb.call_count, count - 1)
                self.assertEqual(result.value, 100 - count)
                self.assertEqual(result.iterations, count)
                self.assertEqual([call.args[0] for call in progress.call_args_list], list(range(count + 1)))

    def test_numeric_objective(self) -> None:
        """Минимизировать квадрат расстояния числа до трёх."""
        result = minimize(20.0, lambda value: (value - 3) ** 2,
                          lambda value: 3 + (value - 3) / 2,
                          lambda value, generator: value + generator.uniform(-0.2, 0.2),
                          iterations=40, seed=7)
        self.assertLess(result.value, 0.001)
        self.assertAlmostEqual(result.value, (result.state - 3) ** 2)

    def test_original_state_and_best_retained(self) -> None:
        """Не менять аргумент и не терять лучший результат при плохих возмущениях."""
        original = [0]
        result = minimize(original, lambda state: abs(state[0]), lambda state: state,
                          lambda state, _generator: [state[0] + 1], iterations=10)
        self.assertEqual(original, [0])
        self.assertEqual(result.state, [0])
        with self.assertRaises(ValueError):
            minimize(0, lambda _: math.nan, lambda value: value, lambda value, _: value)


class TourTests(unittest.TestCase):
    """Проверить перестановки и точность локальных замен рёбер."""

    def test_zero_returns_nearest_neighbor(self) -> None:
        """Нулевой запуск возвращает именно начальный маршрут, без скрытых улучшений."""
        points = [(0, 0), (3, 0), (0, 4), (5, 5), (1, 2)]
        problem = TourProblem(points, start=2)
        initial = problem.initial_route()
        with patch.object(TourProblem, "improve", side_effect=AssertionError("Local search must not run")):
            with patch.object(TourProblem, "perturb", side_effect=AssertionError("Perturbation must not run")):
                result = solve(points, 2, iterations=0)
        self.assertEqual(result.state, initial)
        self.assertEqual(result.value, problem.objective(initial))
        self.assertEqual(result.iterations, 0)

    def test_small_optimum_and_start(self) -> None:
        """Сопоставить результат с полным перебором на небольшом наборе."""
        points = [(0, 0), (3, 0), (3, 4), (0, 4), (1, 2)]
        problem = TourProblem(points, start=2, neighbors=10)
        expected = min(problem.objective([2, *tail]) for tail in itertools.permutations([0, 1, 3, 4]))
        result = solve(points, 2, iterations=10, neighbors=10)
        problem.validate(result.state)
        self.assertAlmostEqual(result.value, expected)

    def test_single_and_identical_points(self) -> None:
        """Одноточечные задачи и совпадающие координаты не теряют вершины."""
        for points in ([(1, 1)], [(1, 1)] * 8):
            result = solve(points, iterations=2)
            self.assertEqual(sorted(result.state), list(range(len(points))))
            self.assertEqual(result.value, 0)
        with self.assertRaises(ValueError):
            solve([], iterations=0)

    def test_move_cache(self) -> None:
        """Сверить кэш каждого ребра с независимым пересчётом после принятых ходов."""
        generator = random.Random(42)
        points = [(generator.randrange(50), generator.randrange(50)) for _ in range(25)]
        route = list(range(len(points)))
        state = _TourState(route, points)
        for _ in range(500):
            before = math.fsum(state.edges)
            first, second = generator.sample(range(len(points)), 2)
            distance = math.dist(points[route[first]], points[route[second]])
            state.exchange(first, second, distance, bool(generator.randrange(2)))
            index = generator.randrange(1, len(route))
            length = min(generator.randrange(1, 4), len(route) - index)
            target = generator.randrange(len(points))
            state.relocate(index, length, target, math.dist(points[route[index]], points[target]))
            self._check_cache(state, points, before)

    def _check_cache(self, state: _TourState, points: list[tuple[int, int]], before: float) -> None:
        """Проверить кэш, перестановку и монотонность локальных улучшений."""
        route = state.route
        expected = [math.dist(points[city], points[route[(position + 1) % len(route)]])
                    for position, city in enumerate(route)]
        self.assertLessEqual(math.fsum(expected), before + 1e-8)
        for actual, value in zip(state.edges, expected):
            self.assertAlmostEqual(actual, value)
        self.assertEqual(route[0], 0)
        self.assertEqual(sorted(route), list(range(len(points))))
        for position, city in enumerate(route):
            self.assertEqual(state.positions[city], position)


class FileTests(unittest.TestCase):
    """Проверить форматы, числовые показатели и командную строку."""

    def test_output_verification_and_tampering(self) -> None:
        """Проверка должна обнаруживать подмену расстояний и повторные посещения."""
        cities = [City(3753, "Start", 0, 0), City(17, "A", 3, 0), City(91, "B", 3, 4)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_result(cities, [0, 1, 2], root, {"data_sha256": "dataset"})
            report = verify_result(cities, root, 3753, "dataset")
            self.assertEqual(report["raw_length"], 12)
            self.assertAlmostEqual(report["score"], 0.12)
            self.assertEqual(report["open_raw_length"], 7)
            (root / "submission.csv").write_text("Id,Predicted\n0,0\n1,0\n2,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_result(cities, root, 3753, "dataset")
            save_result(cities, [0, 1, 2], root, {"data_sha256": "dataset"})
            (root / "route.csv").write_text("step,id\n0,3753\n1,17\n2,17\n3,3753\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_result(cities, root, 3753, "dataset")

    def test_cli_and_input_formats(self) -> None:
        """Запустить приложение с нестандартными ID и путями с пробелами."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "города с пробелами.csv"
            source.write_text("id;latitude_dd;longitude_dd\n3753;0;0\n17;3;0\n91;3;4\n", encoding="utf-8")
            cities = load_cities(source, ";")
            digest = data_hash(source)
            source.write_bytes(source.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8-sig"))
            self.assertEqual(data_hash(source), digest)
            command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).with_name("app.py")),
                       "--input", str(source), "--delimiter", ";", "--output-dir", str(root / "result"),
                       "--iterations", "0"]
            for arguments in (command, command + ["--verify-only"]):
                process = subprocess.run(arguments, cwd=root, capture_output=True, timeout=30, check=False)
                self.assertEqual(process.returncode, 0, process.stderr)
                if "--verify-only" not in arguments:
                    text = process.stdout.decode("utf-8")
                    self.assertIn("Начальный маршрут построен.", text)
                    self.assertIn("Выполнено этапов улучшения: 0.", text)
                    self.assertIn("улучшение не выполнялось", text)
                    self.assertNotIn("Этап улучшения 1.", text)
                    self.assertIn("Общая длина маршрута (скор):", text)
                    self.assertIn("ФАЙЛЫ РЕЗУЛЬТАТА", text)
            self.assertEqual(verify_result(cities, root / "result", 3753, digest)["city_count"], 3)
            with (root / "result" / "solution.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.reader(stream, delimiter=";"))), 2)


if __name__ == "__main__":
    unittest.main()
