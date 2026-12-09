import argparse
import csv
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Geod


BREAKS = (0.50, 0.75, 0.80, 0.85, 0.90)
CLASSES = ("Basic", "Moderate", "Elevated", "High")


@lru_cache(maxsize=32)
def row_areas(north):
    geod = Geod(ellps="WGS84")
    step = 1 / 120
    result = []
    for row in range(1200):
        top = north - row * step
        bottom = north - (row + 1) * step
        area, _ = geod.polygon_area_perimeter(
            [0, step, step, 0], [top, top, bottom, bottom]
        )
        result.append(abs(area) / 1e6)
    return np.asarray(result)


def score_intervals(score_path, stage_path, cover_path):
    with rasterio.open(stage_path) as stage, rasterio.open(cover_path) as cover:
        transform = cover.transform
        if (cover.crs is None or cover.crs.to_epsg() != 4326
                or cover.shape != (1200, 1200) or cover.crs != stage.crs
                or cover.shape != stage.shape or transform != stage.transform
                or not np.allclose((transform.a, transform.b, transform.d, transform.e),
                                   (1 / 120, 0, 0, -1 / 120), rtol=0, atol=1e-12)):
            raise ValueError(f"Expected aligned 10-degree native tiles at {cover_path}")
        eligible = stage.read(1, masked=True).filled(0) == 1
        fractions = cover.read(1, masked=True)
        if (np.any(np.ma.getmaskarray(fractions)[eligible])
                or np.any((fractions.data[eligible] < 0) | (fractions.data[eligible] > 10000))):
            raise ValueError(f"Invalid land-cover counts at {cover_path}")
        retained = eligible & (fractions.data >= 1000)
        bounds = tuple(cover.bounds)
    if not np.any(retained):
        return bounds, np.zeros(6)
    with rasterio.open(score_path) as score:
        if score.crs is None or score.crs.to_epsg() != 4326 or score.shape != retained.shape or score.transform != transform:
            raise ValueError(f"Misaligned score tile at {score_path}")
        values = score.read(1, masked=True)[retained]
    if np.any(np.ma.getmaskarray(values)) or not np.isfinite(values.data).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"Invalid score in retained cells at {score_path}")
    cutoffs = np.asarray(BREAKS, dtype=values.dtype)
    groups = np.searchsorted(cutoffs, values.data, side="right")
    rows = np.nonzero(retained)[0]
    areas = row_areas(transform.f)[rows] * fractions.data[retained] / 10000
    return bounds, np.bincount(groups, weights=areas, minlength=6)


def totals_by_interval(tiles):
    if not tiles:
        raise ValueError("No input tiles")
    totals = [math.fsum(tile[1][i] for tile in tiles) for i in range(6)]
    total = math.fsum(totals)
    if total <= 0:
        raise ValueError("No retained area")
    return totals, total


def write_ranks(tiles, ranks_path):
    _, total = totals_by_interval(tiles)
    ranked = sorted(((bounds, math.fsum(areas)) for bounds, areas in tiles),
                    key=lambda item: (-item[1], item[0]))
    with ranks_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("rank", "west", "south", "east", "north", "suitable_km2", "cumulative_pct"))
        cumulative = 0.0
        for rank, (bounds, area) in enumerate(ranked, 1):
            cumulative += area
            writer.writerow((rank, *bounds, area, 100 * cumulative / total))


def write_classes(tiles, classes_path):
    totals, total = totals_by_interval(tiles)
    with classes_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("high_lower_bound", "class", "suitable_km2", "share_pct"))
        for cutoff in (0.80, 0.85, 0.90):
            index = bisect_right(BREAKS, cutoff)
            areas = (totals[0], totals[1], math.fsum(totals[2:index]), math.fsum(totals[index:]))
            for name, area in zip(CLASSES, areas):
                writer.writerow((cutoff, name, area, 100 * area / total))


def write_tables(tiles, ranks_path, classes_path):
    write_ranks(tiles, ranks_path)
    write_classes(tiles, classes_path)


def read_tiles(manifest):
    inputs = set()
    tiles = []
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            paths = (manifest.parent / row[name] for name in ("score", "stage", "cover"))
            bounds, areas = score_intervals(*paths)
            west, south, east, north = bounds
            if not np.allclose(np.asarray(bounds) / 10, np.round(np.asarray(bounds) / 10), atol=1e-9, rtol=0):
                raise ValueError(f"Tile outside the original 10-degree grid: {bounds}")
            key = (round(west), round(south), round(east), round(north))
            if key in inputs:
                raise ValueError(f"Duplicate tile: {bounds}")
            inputs.add(key)
            tiles.append((key, areas))
    return tiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, help="CSV with score, stage and cover raster paths")
    parser.add_argument("ranked_blocks", type=Path)
    parser.add_argument("score_classes", type=Path)
    args = parser.parse_args()
    write_tables(read_tiles(args.manifest), args.ranked_blocks, args.score_classes)


if __name__ == "__main__":
    main()
