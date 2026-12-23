from pathlib import Path
import requests
import geopandas as gpd

import numpy as np
import pandas as pd
from shapely.geometry import Point

import time 

GRID_STEP_DEG = 0.15 

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2000-01-01"
END_DATE = "2025-12-31"
BATCH_SIZE = 5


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

def fetch_batch(lats, lons, max_retries=5):
    """Запитує щоденні дані ERA5-Land з Open-Meteo Archive."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": ",".join(str(x) for x in lats),
        "longitude": ",".join(str(x) for x in lons),
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join([
            "precipitation_sum",
            "et0_fao_evapotranspiration",
            "temperature_2m_mean",
            "soil_moisture_0_to_7cm_mean",
            "soil_moisture_7_to_28cm_mean",
        ]),
        "timezone": "UTC",
    }

    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, params=params, timeout=120)
        if resp.status_code == 200:
            data = resp.json()
            return data if isinstance(data, list) else [data]
        if resp.status_code == 429:
            wait = 15 * attempt
            print(f"  Ліміт API (429), чекаю {wait} сек...")
            time.sleep(wait)
        else:
            print(f"  HTTP {resp.status_code} (спроба {attempt}/{max_retries})")
            time.sleep(5 * attempt)

    raise RuntimeError("Не вдалося отримати дані з Open-Meteo Archive.")


def fetch_climate_data(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Завантажує ERA5-Land по всіх точках сітки та агрегує до помісячних значень."""
    out_path = PROC_DIR / "mykolaiv_monthly_climate.csv"
    if out_path.exists():
        print(f"Дані вже завантажені у {out_path}, пропускаю.")
        return pd.read_csv(out_path)

    print(f"Завантажую ERA5-Land ({START_DATE} .. {END_DATE}) для {len(grid_df)} точок...")
    monthly_chunks = []
    skipped_water = 0
    total_batches = (len(grid_df) + BATCH_SIZE - 1) // BATCH_SIZE

    for b_idx in range(0, len(grid_df), BATCH_SIZE):
        batch = grid_df.iloc[b_idx : b_idx + BATCH_SIZE]
        batch_num = b_idx // BATCH_SIZE + 1
        print(f"  Батч {batch_num}/{total_batches} (точки {batch['point_id'].min()}–{batch['point_id'].max()})...")

        results = fetch_batch(batch["lat"].tolist(), batch["lon"].tolist())

        for (_, row), item in zip(batch.iterrows(), results):
            daily = pd.DataFrame(item["daily"])
            # Відсіюємо морські точки
            if daily["soil_moisture_7_to_28cm_mean"].isna().all():
                skipped_water += 1
                continue

            daily["time"] = pd.to_datetime(daily["time"])
            daily["year"] = daily["time"].dt.year
            daily["month"] = daily["time"].dt.month

            monthly = (
                daily.groupby(["year", "month"], as_index=False)
                .agg(
                    precip_mm=("precipitation_sum", "sum"),
                    et0_mm=("et0_fao_evapotranspiration", "sum"),
                    temp_c=("temperature_2m_mean", "mean"),
                    soil_moisture_top=("soil_moisture_0_to_7cm_mean", "mean"),
                    soil_moisture_root=("soil_moisture_7_to_28cm_mean", "mean"),
                )
            )
            monthly["water_balance_mm"] = monthly["precip_mm"] - monthly["et0_mm"]
            monthly["point_id"] = int(row["point_id"])
            monthly["lat"] = row["lat"]
            monthly["lon"] = row["lon"]
            monthly["raion"] = row["raion"]
            monthly_chunks.append(monthly)

        time.sleep(2.0)

    full_df = pd.concat(monthly_chunks, ignore_index=True)
    cols = [
        "point_id", "lat", "lon", "raion", "year", "month",
        "precip_mm", "et0_mm", "water_balance_mm", "temp_c",
        "soil_moisture_top", "soil_moisture_root",
    ]
    full_df = full_df[cols].round(4)
    full_df.to_csv(out_path, index=False)

    print(f"\nГотово! Збережено {len(full_df):,} записів у {out_path}")
    print(f"Наземних точок: {full_df['point_id'].nunique()} (відсіяно морських: {skipped_water})")
    print(f"Період: {full_df['year'].min()}–{full_df['year'].max()}")
    return full_df

if __name__ == "__main__":
    oblast, raions = download_boundaries()
    grid = build_grid(oblast, raions)
    fetch_climate_data(grid)