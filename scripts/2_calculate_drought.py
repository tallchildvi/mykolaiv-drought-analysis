from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# SPEI-3 за червень–серпень охоплює весь критичний період квітень–серпень
SPEI_SEASON_MONTHS = [6, 7, 8]
GROW_SEASON_MONTHS = [4, 5, 6, 7, 8]
DROUGHT_THRESHOLD = -1.0
SEVERE_THRESHOLD = -1.5


def load_climate_data() -> pd.DataFrame:
    """Читає помісячні кліматичні дані."""
    full_path = PROC_DIR / "mykolaiv_monthly_climate.csv"
    if not full_path.exists():
        raise FileNotFoundError(f"Не знайдено {full_path}. Спочатку запусти scripts/1_fetch_data.py.")

    df = pd.read_csv(full_path)
    df = df.drop_duplicates(subset=["point_id", "year", "month"])
    df = df.sort_values(["point_id", "year", "month"]).reset_index(drop=True)
    print(f"Завантажено {len(df):,} рядків | Точок: {df['point_id'].nunique()} | Років: {df['year'].nunique()}")
    return df


def _spei_series(values: pd.Series) -> pd.Series:
    """Рахує SPEI для ряду одного календарного місяця (log-logistic + fallback на емпіричний)."""
    valid = values.dropna()
    if len(valid) < 10:
        return pd.Series(np.nan, index=values.index)

    arr = valid.to_numpy(dtype=float)
    try:
        c, loc, scale = stats.fisk.fit(arr)
        cdf = stats.fisk.cdf(arr, c, loc=loc, scale=scale)
        if not np.all(np.isfinite(cdf)) or np.std(cdf) < 1e-3:
            raise ValueError("Нестабільна підгонка fisk")
        cdf = np.clip(cdf, 0.001, 0.999)
        spei_vals = stats.norm.ppf(cdf)
    except Exception:
        ranks = stats.rankdata(arr, method="average")
        cdf = ranks / (len(arr) + 1.0)
        spei_vals = stats.norm.ppf(cdf)

    out = pd.Series(np.nan, index=values.index)
    out.loc[valid.index] = spei_vals
    return out


def compute_monthly_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Додає 3-місячний водний баланс, SPEI-3 та Z-score вологості ґрунту."""
    df = df.copy()
    df["wb_3m"] = (
        df.groupby("point_id")["water_balance_mm"]
        .transform(lambda s: s.rolling(window=3, min_periods=3).sum())
    )
    df["spei_3"] = (
        df.groupby(["point_id", "month"])["wb_3m"]
        .transform(_spei_series)
    )

    def _zscore(s: pd.Series) -> pd.Series:
        std = s.std(ddof=1)
        return (s - s.mean()) / std if std and std > 0 else pd.Series(0.0, index=s.index)

    df["sm_root_z"] = (
        df.groupby(["point_id", "month"])["soil_moisture_root"]
        .transform(_zscore)
    )

    out_path = PROC_DIR / "mykolaiv_monthly_indices.csv"
    df.round(4).to_csv(out_path, index=False)
    print(f"Збережено помісячні індекси у {out_path}")
    return df


def classify_drought(spei_val: float) -> str:
    """Класифікація посухи за міжнародною шкалою SPEI."""
    if spei_val <= -1.5:
        return "Сильна посуха"
    if spei_val <= -1.0:
        return "Помірна посуха"
    if spei_val <= -0.5:
        return "Слабкий дефіцит"
    return "Норма / волого"


def aggregate_drought_tables(df: pd.DataFrame):
    """Формує 3 підсумкові таблиці: (точка×рік), по роках для області, частота по точках."""
    spei_season = (
        df[df["month"].isin(SPEI_SEASON_MONTHS)]
        .groupby(["point_id", "lat", "lon", "raion", "year"], as_index=False)
        .agg(
            spei_season=("spei_3", "mean"),
            spei_min_month=("spei_3", "min"),
        )
    )

    grow_season = (
        df[df["month"].isin(GROW_SEASON_MONTHS)]
        .groupby(["point_id", "year"], as_index=False)
        .agg(
            precip_season_mm=("precip_mm", "sum"),
            temp_season_c=("temp_c", "mean"),
            sm_root_mean=("soil_moisture_root", "mean"),
            sm_root_z=("sm_root_z", "mean"),
        )
    )

    point_year = spei_season.merge(grow_season, on=["point_id", "year"], how="inner")
    point_year["is_drought"] = (point_year["spei_season"] <= DROUGHT_THRESHOLD).astype(int)
    point_year["is_severe"] = (point_year["spei_season"] <= SEVERE_THRESHOLD).astype(int)

    yearly = (
        point_year.groupby("year", as_index=False)
        .agg(
            spei_mean=("spei_season", "mean"),
            spei_min=("spei_season", "min"),
            spei_max=("spei_season", "max"),
            sm_root_mean=("sm_root_mean", "mean"),
            sm_root_min=("sm_root_mean", "min"),
            sm_root_max=("sm_root_mean", "max"),
            sm_root_z_mean=("sm_root_z", "mean"),
            precip_season_mm=("precip_season_mm", "mean"),
            temp_season_c=("temp_season_c", "mean"),
            drought_area_pct=("is_drought", lambda s: s.mean() * 100),
            severe_area_pct=("is_severe", lambda s: s.mean() * 100),
        )
    )
    yearly["category"] = yearly["spei_mean"].apply(classify_drought)

    total_years = point_year["year"].nunique()
    spatial_freq = (
        point_year.groupby(["point_id", "lat", "lon", "raion"], as_index=False)
        .agg(
            drought_years=("is_drought", "sum"),
            severe_years=("is_severe", "sum"),
            mean_spei=("spei_season", "mean"),
            mean_sm_root=("sm_root_mean", "mean"),
        )
    )
    spatial_freq["drought_freq_pct"] = (spatial_freq["drought_years"] / total_years) * 100

    point_year.round(4).to_csv(PROC_DIR / "point_year_drought.csv", index=False)
    yearly.round(4).to_csv(PROC_DIR / "yearly_drought_summary.csv", index=False)
    spatial_freq.round(4).to_csv(PROC_DIR / "spatial_drought_frequency.csv", index=False)

    print("\n=== ТОП-8 найпосушливіших років (за середнім SPEI-3) ===")
    top_drought = yearly.sort_values("spei_mean").head(8)[
        ["year", "spei_mean", "spei_min", "drought_area_pct", "sm_root_z_mean", "precip_season_mm", "category"]
    ]
    print(top_drought.to_string(index=False))


if __name__ == "__main__":
    climate_df = load_climate_data()
    monthly_df = compute_monthly_indices(climate_df)
    aggregate_drought_tables(monthly_df)    