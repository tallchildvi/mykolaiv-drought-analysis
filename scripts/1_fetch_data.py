from pathlib import Path
import requests
import geopandas as gpd

import numpy as np
import pandas as pd
from shapely.geometry import Point

GRID_STEP_DEG = 0.15 

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_boundaries():
    """Завантажує межі Миколаївської області (ADM1) та її районів (ADM2)."""
    oblast_path = RAW_DIR / "mykolaiv_oblast.geojson"
    raions_path = RAW_DIR / "mykolaiv_raions.geojson"

    if oblast_path.exists() and raions_path.exists():
        print("Межі вже збережені локально, завантажую з диска...")
        return gpd.read_file(oblast_path), gpd.read_file(raions_path)

    print("Завантажую межі України (ADM1 та ADM2) з geoBoundaries...")

    meta_adm1 = requests.get(
        "https://www.geoboundaries.org/api/current/gbOpen/UKR/ADM1/", timeout=30
    ).json()
    adm1_json = requests.get(meta_adm1["simplifiedGeometryGeoJSON"], timeout=60).json()
    adm1 = gpd.GeoDataFrame.from_features(adm1_json["features"], crs="EPSG:4326")

    oblast_gdf = adm1[adm1["shapeName"].str.contains("Mykolaiv", case=False, na=False)].copy()
    if oblast_gdf.empty:
        raise RuntimeError("Не знайдено Миколаївську область у geoBoundaries ADM1.")

    meta_adm2 = requests.get(
        "https://www.geoboundaries.org/api/current/gbOpen/UKR/ADM2/", timeout=30
    ).json()
    adm2_json = requests.get(meta_adm2["simplifiedGeometryGeoJSON"], timeout=60).json()
    adm2 = gpd.GeoDataFrame.from_features(adm2_json["features"], crs="EPSG:4326")

    oblast_geom = oblast_gdf.geometry.union_all()
    raions_gdf = adm2[adm2.geometry.representative_point().within(oblast_geom)].copy()

    oblast_gdf.to_file(oblast_path, driver="GeoJSON")
    raions_gdf.to_file(raions_path, driver="GeoJSON")

    print(f"Збережено область і {len(raions_gdf)} районів:")
    for name in sorted(raions_gdf["shapeName"].tolist()):
        print(f"  - {name}")
    return oblast_gdf, raions_gdf

def build_grid(oblast_gdf: gpd.GeoDataFrame, raions_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Генерує регулярну сітку точок усередині Миколаївської області та прив'язує до районів."""
    grid_path = RAW_DIR / "grid_points.csv"
    if grid_path.exists():
        print("Сітка точок вже існує, читаю з диска...")
        return pd.read_csv(grid_path)

    print(f"Будую регулярну сітку з кроком {GRID_STEP_DEG}°...")
    oblast_geom = oblast_gdf.geometry.union_all()
    minx, miny, maxx, maxy = oblast_geom.bounds

    lons = np.arange(minx, maxx + GRID_STEP_DEG, GRID_STEP_DEG)
    lats = np.arange(miny, maxy + GRID_STEP_DEG, GRID_STEP_DEG)

    points = []
    for lat in lats:
        for lon in lons:
            pt = Point(lon, lat)
            if oblast_geom.contains(pt):
                points.append({"lat": round(float(lat), 4), "lon": round(float(lon), 4), "geometry": pt})

    pts_gdf = gpd.GeoDataFrame(points, crs="EPSG:4326")
    joined = gpd.sjoin(pts_gdf, raions_gdf[["shapeName", "geometry"]], how="left", predicate="within")
    joined = joined.drop_duplicates(subset=["lat", "lon"]).reset_index(drop=True)
    joined["point_id"] = range(1, len(joined) + 1)
    joined["raion"] = joined["shapeName"].fillna("Mykolaiv Oblast")

    grid_df = joined[["point_id", "lat", "lon", "raion"]].copy()
    grid_df.to_csv(grid_path, index=False)

    print(f"Створено {len(grid_df)} точок. Розподіл по районах:")
    print(grid_df["raion"].value_counts().to_string())
    return grid_df

if __name__ == "__main__":
    oblast, raions = download_boundaries()
    build_grid(oblast, raions)