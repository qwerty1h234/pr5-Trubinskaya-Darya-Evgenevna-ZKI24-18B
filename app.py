"""Консольное построение и проверка маршрута по населённым пунктам."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np

from data_io import City, data_hash, load_cities, save_result, verify_result
from tsp import solve

ROOT = Path(__file__).resolve().parent


def _parser() -> argparse.ArgumentParser:
    """Описать параметры набора данных, оптимизации и проверки результата."""
    parser = argparse.ArgumentParser(description="Построение и проверка маршрута через все населённые пункты.",
                                     add_help=False)
    group = parser.add_argument_group("Параметры запуска")
    group.add_argument("-h", "--help", action="help", help="показать эту справку")
    group.add_argument("--input", type=Path, default=ROOT / "data.csv", help="CSV с населёнными пунктами")
    group.add_argument("--output-dir", type=Path, default=ROOT / "results", help="папка результата; по умолчанию results")
    group.add_argument("--delimiter", default=",", help="разделитель входного CSV; по умолчанию запятая")
    group.add_argument("--start-id", type=int, default=3753, help="ID начального пункта; по умолчанию 3753 (Красноярск)")
    group.add_argument("--iterations", type=int, default=60,
                       help="число этапов улучшения; 0 — только начальный маршрут; по умолчанию 60")
    group.add_argument("--neighbors", type=int, default=32, help="число соседей для поиска улучшений; по умолчанию 32")
    group.add_argument("--seed", type=int, default=42, help="число для воспроизводимости расчёта; по умолчанию 42")
    group.add_argument("--verify-only", action="store_true", help="проверить готовые файлы без нового расчёта")
    return parser


def _progress(step: int, value: float) -> None:
    """Раздельно показать начальный маршрут и результаты итераций улучшения."""
    score = f"{value / 100:.6f}".replace(".", ",")
    if step == 0:
        print(f"Начальный маршрут построен. Его длина (скор): {score}.", flush=True)
    else:
        print(f"Этап улучшения {step}. Лучший скор: {score}.", flush=True)


def _show_result(report: dict[str, Any], start: City, directory: Path) -> None:
    """Пояснить результат расчёта и назначение сохранённых файлов."""
    score = f"{report['score']:.6f}".replace(".", ",")
    print("\nРЕЗУЛЬТАТ")
    print(f"Населённых пунктов: {report['city_count']}.")
    print(f"Начало и конец маршрута: {start.name or 'пункт'} (ID {start.identifier}).")
    print("Проверка пройдена: каждый пункт посещён один раз, возвращение в начало учтено.")
    print(f"Выполнено этапов улучшения: {report['iterations']}.")
    print(f"Общая длина маршрута (скор): {score}.")
    print("Чем меньше скор, тем короче маршрут. Это расстояние в координатах, не километры.")
    print("Для расчёта значения координат из data.csv делятся на 100.")
    if report["iterations"] == 0:
        print("\nУказано 0 итераций: показан начальный маршрут, улучшение не выполнялось.")
        print("Для улучшения запустите: python app.py --iterations 60 --output-dir improved_result")
    print(f"\nФАЙЛЫ РЕЗУЛЬТАТА\nПапка: {directory.resolve()}")
    print("route.csv — полный порядок посещения пунктов по их ID из data.csv.")
    print("submission.csv — расстояния всех переходов; их сумма равна указанному скору.")
    print("solution.csv — дополнительный формат задания: без обратного перехода, в единицах входного CSV.")
    print("report.json — параметры расчёта и точные значения длины.")


def _run(options: argparse.Namespace) -> None:
    """Построить либо проверить маршрут и пояснить результат пользователю."""
    if options.iterations < 0:
        raise ValueError("Число этапов улучшения не может быть отрицательным.")
    cities = load_cities(options.input, options.delimiter)
    indices = {city.identifier: index for index, city in enumerate(cities)}
    if options.start_id not in indices:
        raise ValueError("Указанный ID начального пункта отсутствует во входном файле.")
    digest = data_hash(options.input)
    if not options.verify_only:
        outputs = ("solution.csv", "submission.csv", "route.csv", "report.json")
        if options.input.resolve() in {(options.output_dir / name).resolve() for name in outputs}:
            raise ValueError("Файлы результата не должны перезаписывать входной файл.")
        began = perf_counter()
        coordinates = [(city.latitude, city.longitude) for city in cities]
        print(f"Подготовка маршрута для {len(cities)} населённых пунктов.", flush=True)
        if options.iterations == 0:
            print("Будет построен только начальный маршрут, без улучшений.", flush=True)
        else:
            print(f"Запрошено этапов улучшения: {options.iterations}. Расчёт может занять несколько минут.", flush=True)
        result = solve(coordinates, indices[options.start_id], iterations=options.iterations,
                       neighbors=options.neighbors, seed=options.seed,
                       callback=_progress)
        metadata = {"data_sha256": digest, "iterations": result.iterations, "neighbors": options.neighbors,
                    "seed": options.seed, "numpy_version": np.__version__, "seconds": round(perf_counter() - began, 3)}
        save_result(cities, result.state, options.output_dir, metadata)
    else:
        print("Проверка сохранённого маршрута. Новый расчёт не выполняется.", flush=True)
    report = verify_result(cities, options.output_dir, options.start_id, digest)
    _show_result(report, cities[indices[options.start_id]], options.output_dir)


def main(argv: list[str] | None = None) -> int:
    """Запустить CLI; вернуть ненулевой код при неверных данных или параметрах."""
    options = _parser().parse_args(argv)
    try:
        _run(options)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        print(f"Не удалось выполнить операцию: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Расчёт остановлен пользователем.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
