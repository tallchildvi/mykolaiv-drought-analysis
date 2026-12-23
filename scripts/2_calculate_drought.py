from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def load_climate_data() -> pd.DataFrame:
    """Читає повний набір даних або чекпоінт, якщо завантаження ще триває."""
    full_path = PROC_DIR / "mykolaiv_monthly_climate.csv"
    ckpt_path = RAW_DIR / "climate_checkpoint.csv"

    if full_path.exists():
        print(f"Читаю повні дані: {full_path}")
        df = pd.read_csv(full_path)
    elif ckpt_path.exists():
        print(f"Повного файлу ще немає — працюю з чекпоінтом: {ckpt_path}")
        df = pd.read_csv(ckpt_path)
    else:
        raise FileNotFoundError("Не знайдено ні mykolaiv_monthly_climate.csv, ні climate_checkpoint.csv.")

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
        # Непараметричний fallback
        ranks = stats.rankdata(arr, method="average")
        cdf = ranks / (len(arr) + 1.0)
        spei_vals = stats.norm.ppf(cdf)

    out = pd.Series(np.nan, index=values.index)
    out.loc[valid.index] = spei_vals
    return out


def compute_monthly_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Додає 3-місячний водний баланс, SPEI-3 та Z-score вологості ґрунту."""
    df = df.copy()

    # 3-місячна сума водного балансу (опади - ET0) для кожної точки
    df["wb_3m"] = (
        df.groupby("point_id")["water_balance_mm"]
        .transform(lambda s: s.rolling(window=3, min_periods=3).sum())
    )

    # SPEI-3 окремо для кожної пари (точка, календарний місяць)
    df["spei_3"] = (
        df.groupby(["point_id", "month"])["wb_3m"]
        .transform(_spei_series)
    )

    # Стандартизована аномалія вологості ґрунту в кореневому шарі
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
    print(df[["year", "month", "wb_3m", "spei_3", "sm_root_z"]].dropna().head(6).to_string(index=False))
    return df


if __name__ == "__main__":
    climate_df = load_climate_data()
    compute_monthly_indices(climate_df)