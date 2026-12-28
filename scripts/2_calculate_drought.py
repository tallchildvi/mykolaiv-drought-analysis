from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# Основний сезонний індекс: єдиний SPEI-5 за серпень (охоплює квітень–серпень без усереднення SPEI-3)
SEASON_END_MONTH = 8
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
    """Непараметричний SPEI за формулою Грінгортена."""
    valid = values.dropna()
    n = len(valid)
    if n < 10:
        return pd.Series(np.nan, index=values.index)

    ranks = stats.rankdata(valid.to_numpy(dtype=float), method="average")
    cdf = (ranks - 0.44) / (n + 0.12)
    spei_vals = stats.norm.ppf(cdf)

    out = pd.Series(np.nan, index=values.index)
    out.loc[valid.index] = spei_vals
    return out


def compute_monthly_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Додає SPEI-1, SPEI-3, SPEI-5 та Z-score кореневого насичення GWETROOT."""
    df = df.copy()
    g_wb = df.groupby("point_id")["water_balance_mm"]
    df["wb_3m"] = g_wb.transform(lambda s: s.rolling(window=3, min_periods=3).sum())
    df["wb_5m"] = g_wb.transform(lambda s: s.rolling(window=5, min_periods=5).sum())

    for wb_col, spei_col in [
        ("water_balance_mm", "spei_1"),
        ("wb_3m", "spei_3"),
        ("wb_5m", "spei_5"),
    ]:
        df[spei_col] = df.groupby(["point_id", "month"])[wb_col].transform(_spei_series)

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
    """Класифікація посухи за стандартною шкалою SPEI."""
    if spei_val <= -1.5:
        return "Сильна посуха"
    if spei_val <= -1.0:
        return "Помірна посуха"
    if spei_val <= -0.5:
        return "Слабкий дефіцит"
    return "Норма / волого"


def aggregate_drought_tables(df: pd.DataFrame):
    """Формує 3 підсумкові таблиці: (точка×рік), по роках для області, частота по точках."""
    # Основний сезонний показник — єдиний SPEI-5 за серпень (квітень–серпень)
    spei_season = (
        df[df["month"] == SEASON_END_MONTH][
            ["point_id", "lat", "lon", "raion", "year", "spei_5", "spei_3"]
        ]
        .rename(columns={"spei_5": "spei_season", "spei_3": "spei_3_aug"})
        .copy()
    )

    # Додаткове пізньолітнє вікно SPEI-3 за вересень (липень–вересень)
    spei_sep = (
        df[df["month"] == 9][["point_id", "year", "spei_3"]]
        .rename(columns={"spei_3": "spei_3_sep"})
        .copy()
    )

    # Внутрішньосезонні показники (квітень–серпень)
    grow_season = (
        df[df["month"].isin(GROW_SEASON_MONTHS)]
        .groupby(["point_id", "year"], as_index=False)
        .agg(
            precip_season_mm=("precip_mm", "sum"),
            temp_season_c=("temp_c", "mean"),
            sm_root_mean=("soil_moisture_root", "mean"),
            sm_root_z=("sm_root_z", "mean"),
            spei_1_min=("spei_1", "min"),
            spei_1_drought_months=("spei_1", lambda s: int((s <= DROUGHT_THRESHOLD).sum())),
        )
    )
    grow_season["has_month_drought"] = (grow_season["spei_1_drought_months"] >= 1).astype(int)

    point_year = (
        spei_season
        .merge(spei_sep, on=["point_id", "year"], how="left")
        .merge(grow_season, on=["point_id", "year"], how="inner")
    )
    point_year["is_drought"] = (point_year["spei_season"] <= DROUGHT_THRESHOLD).astype(int)
    point_year["is_severe"] = (point_year["spei_season"] <= SEVERE_THRESHOLD).astype(int)
    point_year["is_drought_aug3"] = (point_year["spei_3_aug"] <= DROUGHT_THRESHOLD).astype(int)
    point_year["is_drought_sep3"] = (point_year["spei_3_sep"] <= DROUGHT_THRESHOLD).astype(int)

    yearly = (
        point_year.groupby("year", as_index=False)
        .agg(
            spei_mean=("spei_season", "mean"),
            spei_min=("spei_season", "min"),
            spei_max=("spei_season", "max"),
            spei_1_min_mean=("spei_1_min", "mean"),
            month_drought_area_pct=("has_month_drought", lambda s: s.mean() * 100),
            spei_3_aug_mean=("spei_3_aug", "mean"),
            spei_3_aug_area_pct=("is_drought_aug3", lambda s: s.mean() * 100),
            spei_3_sep_mean=("spei_3_sep", "mean"),
            spei_3_sep_area_pct=("is_drought_sep3", lambda s: s.mean() * 100),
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

    # Перевірка розподілу сезонного індексу (щоб переконатися, що пороги -1.0/-1.5 коректні)
    s_vals = point_year["spei_season"].dropna()
    print(
        f"\nРозподіл SPEI-5 (квітень–серпень, n={len(s_vals)}): "
        f"mean={s_vals.mean():+.4f}, std={s_vals.std(ddof=1):.4f}, "
        f"<=-1.0: {(s_vals <= -1.0).mean() * 100:.1f}%, "
        f"<=-1.5: {(s_vals <= -1.5).mean() * 100:.1f}%"
    )

    print("\n 8 найпосушливіших сезонів (SPEI-5, квітень–серпень) ")
    cols = [
        "year", "spei_mean", "drought_area_pct", "spei_1_min_mean",
        "spei_3_aug_mean", "spei_3_sep_mean", "sm_root_z_mean", "category",
    ]
    print(yearly.sort_values("spei_mean").head(8)[cols].to_string(index=False))

    print("\n Контрольна перевірка 2024 року ")
    print(yearly[yearly["year"] == 2024][cols].to_string(index=False))


if __name__ == "__main__":
    climate_df = load_climate_data()
    monthly_df = compute_monthly_indices(climate_df)
    aggregate_drought_tables(monthly_df)