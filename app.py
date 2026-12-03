"""Консольное построение и проверка маршрута по населённым пунктам."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from data_io import data_hash, load_cities, save_result, verify_result
from tsp import solve

ROOT = Path(__file__).resolve().parent


def _parser() -> argparse.ArgumentParser:
    """Описать параметры набора данных, оптимизации и проверки результата."""
    parser = argparse.ArgumentParser(description="Euclidean traveling salesman route optimization.")
    parser.add_argument("--input", type=Path, default=ROOT / "data.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--delimiter", default=",", help="input CSV delimiter (default: comma)")
    parser.add_argument("--start-id", type=int, default=3753)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--neighbors", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-only", action="store_true", help="check existing results without optimizing")
    return parser


def _run(options: argparse.Namespace) -> None:
    """Построить либо проверить маршрут и вывести обе шкалы расстояния."""
    cities = load_cities(options.input, options.delimiter)
    indices = {city.identifier: index for index, city in enumerate(cities)}
    if options.start_id not in indices:
        raise ValueError("Start ID is absent from input data")
    digest = data_hash(options.input)
    if not options.verify_only:
        outputs = ("solution.csv", "submission.csv", "route.csv", "report.json")
        if options.input.resolve() in {(options.output_dir / name).resolve() for name in outputs}:
            raise ValueError("Output files must not overwrite the input")
        began = perf_counter()
        coordinates = [(city.latitude, city.longitude) for city in cities]
        print(f"Cities: {len(cities)}; start ID: {options.start_id}", flush=True)
        result = solve(coordinates, indices[options.start_id], iterations=options.iterations,
                       neighbors=options.neighbors, seed=options.seed,
                       callback=lambda step, value: print(f"Iteration {step}: best score {value / 100:.6f}", flush=True))
        metadata = {"data_sha256": digest, "iterations": options.iterations, "neighbors": options.neighbors,
                    "seed": options.seed, "numpy_version": np.__version__, "seconds": round(perf_counter() - began, 3)}
        save_result(cities, result.state, options.output_dir, metadata)
    report = verify_result(cities, options.output_dir, options.start_id, digest)
    print(f"Verified cities: {report['city_count']}; closed edges: {report['edge_count']}")
    print(f"Raw-coordinate length: {report['raw_length']:.10f}")
    print(f"Score (coordinates / 100): {report['score']:.10f}")
    print(f"Result directory: {options.output_dir.resolve()}")


def main(argv: list[str] | None = None) -> int:
    """Запустить CLI; вернуть ненулевой код при неверных данных или параметрах."""
    options = _parser().parse_args(argv)
    try:
        _run(options)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Optimization interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
