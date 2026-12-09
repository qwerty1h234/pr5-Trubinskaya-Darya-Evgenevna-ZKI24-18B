"""Чтение городов, сохранение маршрута и независимая проверка его длины."""

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class City:
    """Идентификатор города и координаты в целых единицах входного CSV."""

    identifier: int
    name: str
    latitude: float
    longitude: float


def load_cities(path: Path, delimiter: str = ",") -> list[City]:
    """Прочитать CSV, сохранив исходные ID и проверив координаты."""
    if len(delimiter) != 1:
        raise ValueError("Разделитель CSV должен состоять из одного символа.")
    cities = []
    identifiers = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not {"id", "latitude_dd", "longitude_dd"} <= set(reader.fieldnames or []):
            raise ValueError("Во входном CSV нужны столбцы id, latitude_dd и longitude_dd.")
        for line, row in enumerate(reader, 2):
            try:
                city = City(int(row["id"]), row.get("settlement", ""),
                            float(row["latitude_dd"]), float(row["longitude_dd"]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Неверные данные населённого пункта в строке {line}.") from error
            if not math.isfinite(city.latitude) or not math.isfinite(city.longitude):
                raise ValueError(f"Координаты в строке {line} должны быть конечными числами.")
            if city.identifier in identifiers:
                raise ValueError(f"Повторяется ID населённого пункта: {city.identifier}.")
            identifiers.add(city.identifier)
            cities.append(city)
    if not cities:
        raise ValueError("Во входном файле нет населённых пунктов.")
    return cities


def route_distances(cities: list[City], identifiers: list[int], start_id: int) -> list[float]:
    """Проверить замкнутый маршрут и заново вычислить каждое ребро без кэша оптимизатора."""
    lookup = {city.identifier: city for city in cities}
    if len(identifiers) != len(cities) + 1 or identifiers[0] != start_id or identifiers[-1] != start_id:
        raise ValueError("Маршрут должен начинаться и заканчиваться указанным пунктом и содержать все переходы.")
    if len(set(identifiers[:-1])) != len(cities) or set(identifiers[:-1]) != set(lookup):
        raise ValueError("Маршрут должен посещать каждый пункт из входного файла ровно один раз.")
    distances = []
    for first, second in zip(identifiers, identifiers[1:]):
        left, right = lookup[first], lookup[second]
        distances.append(math.dist((left.latitude, left.longitude), (right.latitude, right.longitude)))
    return distances


def _write_rows(path: Path, rows: Any, delimiter: str = ",") -> None:
    """Записать CSV с однозначным разделителем и переносами строк."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, delimiter=delimiter, lineterminator="\n").writerows(rows)


def save_result(cities: list[City], route: list[int], directory: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Сохранить ID, расстояния в двух форматах и проверяемые показатели маршрута."""
    identifiers = [cities[index].identifier for index in route]
    identifiers.append(identifiers[0])
    distances = route_distances(cities, identifiers, identifiers[0])
    directory.mkdir(parents=True, exist_ok=True)
    _write_rows(directory / "route.csv", [("step", "id"), *enumerate(identifiers)])
    # Формат README курса: N-1 расстояний в исходных целых координатах, без заголовка.
    _write_rows(directory / "solution.csv", enumerate(distances[:-1]), delimiter=";")
    # Формат соревнования: все N рёбер замкнутого маршрута в исходных градусах.
    _write_rows(directory / "submission.csv", [("Id", "Predicted"), *enumerate(value / 100 for value in distances)])
    report = {**metadata, "city_count": len(cities), "start_id": identifiers[0],
              "closed": True, "edge_count": len(distances), "raw_length": math.fsum(distances),
              "coordinate_divisor": 100, "score": math.fsum(value / 100 for value in distances),
              "open_raw_length": math.fsum(distances[:-1])}
    with (directory / "report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def data_hash(path: Path) -> str:
    """Вычислить SHA-256 текста UTF-8 без BOM, нормализовав переводы строк."""
    digest = hashlib.sha256()
    with path.open(encoding="utf-8-sig") as stream:
        for block in iter(lambda: stream.read(65536), ""):
            digest.update(block.encode("utf-8"))
    return digest.hexdigest()


def _verify_edges(path: Path, distances: list[float], delimiter: str, header: bool) -> None:
    """Проверить нумерацию и длину каждого перехода в выходном CSV."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter=delimiter)
        if header and next(rows, None) != ["Id", "Predicted"]:
            raise ValueError(f"Неверные названия столбцов в файле {path.name}.")
        for index, expected in enumerate(distances):
            row = next(rows, None)
            if row is None or len(row) != 2 or int(row[0]) != index:
                raise ValueError(f"Неверная запись перехода {index} в файле {path.name}.")
            value = float(row[1])
            if value < 0 or not math.isfinite(value) or not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-10):
                raise ValueError(f"Расстояние перехода {index} в файле {path.name} не соответствует координатам.")
        if next(rows, None) is not None:
            raise ValueError(f"В файле {path.name} есть лишние строки.")


def verify_result(cities: list[City], directory: Path, start_id: int, source_hash: str) -> dict[str, Any]:
    """Независимо проверить перестановку городов, CSV, метаданные и общий скор."""
    with (directory / "route.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["step", "id"]:
            raise ValueError("В route.csv должны быть столбцы step и id.")
        identifiers = []
        for step, row in enumerate(reader):
            if int(row["step"]) != step:
                raise ValueError("Нарушена нумерация шагов в route.csv.")
            identifiers.append(int(row["id"]))
    distances = route_distances(cities, identifiers, start_id)
    _verify_edges(directory / "solution.csv", distances[:-1], ";", False)
    _verify_edges(directory / "submission.csv", [value / 100 for value in distances], ",", True)
    with (directory / "report.json").open(encoding="utf-8") as stream:
        report = json.load(stream)
    expected = {"data_sha256": source_hash, "city_count": len(cities), "start_id": start_id,
                "closed": True, "edge_count": len(cities), "coordinate_divisor": 100}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Отчёт не соответствует входным данным или маршруту.")
    numeric = {"raw_length": math.fsum(distances), "score": math.fsum(value / 100 for value in distances),
               "open_raw_length": math.fsum(distances[:-1])}
    if any(not math.isclose(report.get(key, math.nan), value, rel_tol=1e-12) for key, value in numeric.items()):
        raise ValueError("Длина маршрута в отчёте не совпадает с проверочным расчётом.")
    return report
