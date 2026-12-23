from pathlib import Path
import calendar
import time
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

GRID_STEP_DEG = 0.15
START_YEAR = 2000
END_YEAR = 2025

# Середні дні року для кожного місяця (для розрахунку радіації Ra в ET0)
MID_MONTH_DOY = [15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]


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

    meta_adm2 = requests.get(
        "https://www.geoboundaries.org/api/current/gbOpen/UKR/ADM2/", timeout=30
    ).json()
    adm2_json = requests.get(meta_adm2["simplifiedGeometryGeoJSON"], timeout=60).json()
    adm2 = gpd.GeoDataFrame.from_features(adm2_json["features"], crs="EPSG:4326")
    oblast_geom = oblast_gdf.geometry.union_all()
    raions_gdf = adm2[adm2.geometry.representative_point().within(oblast_geom)].copy()

    oblast_gdf.to_file(oblast_path, driver="GeoJSON")
    raions_gdf.to_file(raions_path, driver="GeoJSON")
    return oblast_gdf, raions_gdf


def build_grid(oblast_gdf: gpd.GeoDataFrame, raions_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Генерує регулярну сітку точок усередині області та прив'язує до районів."""
    grid_path = RAW_DIR / "grid_points.csv"
    if grid_path.exists():
        print("Сітка точок вже існує, читаю з диска...")
        return pd.read_csv(grid_path)

    print(f"Будую регулярну сітку з кроком {GRID_STEP_DEG}°...")
    land_geom = raions_gdf.geometry.union_all()
    minx, miny, maxx, maxy = land_geom.bounds

    lons = np.arange(minx, maxx + GRID_STEP_DEG, GRID_STEP_DEG)
    lats = np.arange(miny, maxy + GRID_STEP_DEG, GRID_STEP_DEG)

    points = []
    for lat in lats:
        for lon in lons:
            pt = Point(lon, lat)
            if land_geom.contains(pt):
                points.append({"lat": round(float(lat), 4), "lon": round(float(lon), 4), "geometry": pt})

    pts_gdf = gpd.GeoDataFrame(points, crs="EPSG:4326")
    joined = gpd.sjoin(pts_gdf, raions_gdf[["shapeName", "geometry"]], how="left", predicate="within")
    joined = joined.drop_duplicates(subset=["lat", "lon"]).reset_index(drop=True)
    joined["point_id"] = range(1, len(joined) + 1)
    joined["raion"] = joined["shapeName"].fillna("Mykolaiv Oblast")

    grid_df = joined[["point_id", "lat", "lon", "raion"]].copy()
    grid_df.to_csv(grid_path, index=False)
    print(f"Створено {len(grid_df)} наземних точок.")
    return grid_df


def hargreaves_et0_month(lat_deg: float, year: int, month: int, tmean: float, tmax: float, tmin: float) -> float:
    """Рахує місячне потенційне випаровування ET0 (мм/міс) за FAO-56 Hargreaves-Samani."""
    if any(pd.isna(v) for v in (tmean, tmax, tmin)):
        return np.nan
    phi = np.deg2rad(lat_deg)
    doy = MID_MONTH_DOY[month - 1]
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    ra = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )
    ra_mm = 0.408 * ra
    dt = max(tmax - tmin, 0.0)
    et0_day = max(0.0023 * (tmean + 17.8) * np.sqrt(dt) * ra_mm, 0.0)
    days = calendar.monthrange(year, month)[1]
    return float(et0_day * days)


def fetch_nasa_power_point(lat: float, lon: float, max_retries: int = 4) -> pd.DataFrame:
    """Завантажує помісячні агрокліматичні дані NASA POWER (2000–2025) для однієї клітинки."""
    url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = {
        "parameters": "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,GWETTOP,GWETROOT",
        "community": "AG",
        "longitude": round(float(lon), 4),
        "latitude": round(float(lat), 4),
        "start": START_YEAR,
        "end": END_YEAR,
        "format": "JSON",
    }

    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, params=params, timeout=60)
        if resp.status_code == 200:
            p = resp.json()["properties"]["parameter"]
            rows = []
            for ym, precip_day in p["PRECTOTCORR"].items():
                year = int(ym[:4])
                month = int(ym[4:])
                if month > 12:  # пропускаємо річне середнє (місяць 13)
                    continue

                def clean(val):
                    return np.nan if val is None or val <= -900 else float(val)

                pr_d = clean(precip_day)
                tmean = clean(p["T2M"].get(ym))
                tmax = clean(p["T2M_MAX"].get(ym))
                tmin = clean(p["T2M_MIN"].get(ym))
                sm_top = clean(p["GWETTOP"].get(ym))
                sm_root = clean(p["GWETROOT"].get(ym))

                days = calendar.monthrange(year, month)[1]
                precip_mm = pr_d * days if pd.notna(pr_d) else np.nan
                et0_mm = hargreaves_et0_month(lat, year, month, tmean, tmax, tmin)
                wb_mm = precip_mm - et0_mm if pd.notna(precip_mm) and pd.notna(et0_mm) else np.nan

                rows.append({
                    "year": year,
                    "month": month,
                    "precip_mm": precip_mm,
                    "et0_mm": et0_mm,
                    "water_balance_mm": wb_mm,
                    "temp_c": tmean,
                    "soil_moisture_top": sm_top,
                    "soil_moisture_root": sm_root,
                })
            return pd.DataFrame(rows)

        print(f"  HTTP {resp.status_code} (спроба {attempt}/{max_retries}), чекаю...")
        time.sleep(3 * attempt)

    raise RuntimeError(f"Не вдалося завантажити NASA POWER для ({lat}, {lon}).")


def fetch_climate_data(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Завантажує дані NASA POWER для всіх наземних точок (з кешем унікальних клітинок)."""
    out_path = PROC_DIR / "mykolaiv_monthly_climate.csv"

    # Відкидаємо 4 морські точки на півдні (якщо grid_points.csv був побудований по ADM1)
    land_df = grid_df[~((grid_df["raion"] == "Mykolaiv Oblast") & (grid_df["lat"] < 46.60))].copy()
    land_df["cell_lat"] = (land_df["lat"] * 2).round() / 2
    land_df["cell_lon"] = (land_df["lon"] / 0.625).round() * 0.625

    unique_cells = land_df[["cell_lat", "cell_lon"]].drop_duplicates().reset_index(drop=True)
    print(f"Завантажую NASA POWER ({START_YEAR}–{END_YEAR}) для {len(unique_cells)} клітинок (покривають {len(land_df)} точок)...")

    cell_cache = {}
    for idx, crow in unique_cells.iterrows():
        clat, clon = float(crow["cell_lat"]), float(crow["cell_lon"])
        print(f"  [{idx + 1}/{len(unique_cells)}] Клітинка ({clat:.2f}°N, {clon:.3f}°E)...")
        cell_cache[(clat, clon)] = fetch_nasa_power_point(clat, clon)
        time.sleep(0.3)

    chunks = []
    for _, row in land_df.iterrows():
        cdf = cell_cache[(float(row["cell_lat"]), float(row["cell_lon"]))].copy()
        cdf["point_id"] = int(row["point_id"])
        cdf["lat"] = row["lat"]
        cdf["lon"] = row["lon"]
        cdf["raion"] = row["raion"]
        chunks.append(cdf)

    full_df = pd.concat(chunks, ignore_index=True)
    cols = [
        "point_id", "lat", "lon", "raion", "year", "month",
        "precip_mm", "et0_mm", "water_balance_mm", "temp_c",
        "soil_moisture_top", "soil_moisture_root",
    ]
    full_df = full_df[cols].round(4)
    full_df.to_csv(out_path, index=False)

    print(f"\nГотово! Збережено {len(full_df):,} записів у {out_path}")
    print(f"Наземних точок: {full_df['point_id'].nunique()} | Районів: {full_df['raion'].nunique()} | Період: {full_df['year'].min()}–{full_df['year'].max()}")
    return full_df


if __name__ == "__main__":
    oblast, raions = download_boundaries()
    grid = build_grid(oblast, raions)
    fetch_climate_data(grid)