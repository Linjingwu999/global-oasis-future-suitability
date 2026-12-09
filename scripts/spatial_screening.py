import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from pyproj import Geod
import rasterio


CLASSES = (10, 30, 40, 50, 80, 90)
FLOW = (1, 10, 25)
CELL = 1 / 120
GEOD = Geod(ellps="WGS84")


def decision(values, passes):
    return np.where(np.isfinite(values), passes, 254).astype("uint8")


def intersect(left, right):
    return np.where((left == 0) | (right == 0), 0,
                    np.where((left == 1) & (right == 1), 1, 254))


def hydrological_areas(domain, candidates, weights, sources):
    rows = {}
    common = domain & np.logical_and.reduce([s != 254 for s in candidates.values()])
    for flow, status in candidates.items():
        for support, mask in (("all", domain), ("common", common)):
            for code, label in ((0, "fail"), (1, "pass"), (254, "unknown")):
                rows["water_" + label, support, flow, 0] = weights @ (
                    mask & (status == code)).sum(axis=1)

    confirmed = sum((values == 1).astype("uint8") for values in sources)
    passed = domain & (candidates[10] == 1)
    for name, values in zip(("river", "gmia", "groundwater", "worldcereal"), sources):
        only = passed & (confirmed == 1) & (values == 1)
        rows["only_" + name, "all", 10, 0] = weights @ only.sum(axis=1)
    rows["multiple_sources", "all", 10, 0] = weights @ (passed & (confirmed >= 2)).sum(axis=1)
    return rows


def land_cover_areas(path, read, domain, candidate, weights):
    rows = {}
    compatible = np.zeros(domain.shape)
    for code in CLASSES:
        counts = read(f"wc_{code}")
        if np.any(domain & np.isfinite(counts) & ((counts < 0) | (counts != np.floor(counts)))):
            raise ValueError(f"Invalid WorldCover count: {path}")
        compatible += counts
    if np.any(domain & (compatible > 10000)):
        raise ValueError(f"WorldCover counts exceed native support: {path}")
    for threshold in (10, 20, 30, 40, 50):
        retained = domain & (candidate == 1) & (compatible >= threshold * 100)
        rows["envelope", "all", 10, threshold] = weights @ np.where(
            retained, compatible / 10000, 0).sum(axis=1)
    return rows


def tile_areas(path, hydrology=True, land_cover=True):
    with rasterio.open(path) as source:
        t = source.transform
        if source.crs != rasterio.crs.CRS.from_epsg(4326) or not np.allclose(
                [t.a, t.b, t.d, t.e], [CELL, 0, 0, -CELL], rtol=0, atol=1e-12):
            raise ValueError(f"Expected north-up WGS84 30 arc-second grid: {path}")
        bands = dict(zip(source.descriptions, source.indexes))
        def read(name):
            return source.read(bands[name], masked=True).astype("float64").filled(np.nan)

        domain = read("dryland") == 1
        def state(name):
            values = read(name)
            if not np.isin(values[domain], (0, 1, 254)).all():
                raise ValueError(f"Invalid {name} inside drylands: {path}")
            return values

        def criterion(name, maximum):
            values = read(name)
            return decision(values, values <= maximum)

        front = intersect(state("climate"), criterion("elevation_m", 2500))
        front = intersect(front, criterion("slope_deg", 5))
        front = intersect(front, criterion("oasis_distance_km", 100))
        gmia = state("gmia")
        groundwater = state("groundwater")
        irrigation = state("worldcereal")
        supplement = (gmia == 1) | (groundwater == 1) | (irrigation == 1)
        known = (gmia != 254) & (groundwater != 254) & (irrigation != 254)
        candidates = {}
        main_river = state("river_q10")
        for flow in (FLOW if hydrology else (10,)):
            river = main_river if flow == 10 else state(f"river_q{flow}")
            water = np.where((river == 1) | supplement, 1,
                             np.where((river != 254) & known, 0, 254))
            candidates[flow] = intersect(front, water)
        north = t.f - np.arange(source.height) * CELL
        weights = np.array([abs(GEOD.polygon_area_perimeter(
            (0, CELL, CELL, 0), (n, n, n - CELL, n - CELL))[0]) / 1e6 for n in north])
        rows = {}
        if hydrology:
            sources = (main_river, gmia, groundwater, irrigation)
            rows.update(hydrological_areas(domain, candidates, weights, sources))
        if land_cover:
            rows.update(land_cover_areas(path, read, domain, candidates[10], weights))
        return rows, (t.c, t.f, source.width, source.height)


def main(hydrology=True, land_cover=True):
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    totals = defaultdict(float)
    coverage = defaultdict(set)
    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            scenario = tuple(row[k] for k in ("model", "ssp", "period"))
            values, tile = tile_areas(args.manifest.parent / row["raster"], hydrology, land_cover)
            if tile in coverage[scenario]:
                raise ValueError(f"Duplicate tile for {scenario}: {tile}")
            coverage[scenario].add(tile)
            for key, value in values.items():
                totals[scenario + key] += value
    if not coverage or any(s != next(iter(coverage.values())) for s in coverage.values()):
        raise ValueError("Supply the same non-empty tile footprint for each projection")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "ssp", "period", "stage", "support", "flow_m3_s",
                         "cover_percent", "area_km2"))
        writer.writerows((*key, value) for key, value in sorted(totals.items()))


if __name__ == "__main__":
    main()
