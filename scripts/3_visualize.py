from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"
MAPS_DIR = BASE_DIR / "outputs" / "maps"
ANIM_DIR = BASE_DIR / "outputs" / "animations"

for d in (CHARTS_DIR, MAPS_DIR, ANIM_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.8


def plot_drought_timeline():
    """Будує двопанельний графік 2000–2025: SPEI-3 (min/max/mean) та вологість ґрунту (min/max/mean)."""
    yearly = pd.read_csv(PROC_DIR / "yearly_drought_summary.csv").sort_values("year")
    years = yearly["year"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.6), dpi=200, sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    # --- Верхня панель: SPEI-3 ---
    ax1.axhspan(-3.0, -1.5, color="#fee2e2", alpha=0.55, zorder=0)
    ax1.axhspan(-1.5, -1.0, color="#ffedd5", alpha=0.65, zorder=0)
    ax1.axhline(0, color="#64748b", linewidth=0.9, linestyle="-", alpha=0.6)
    ax1.axhline(-1.0, color="#ea580c", linewidth=1.1, linestyle="--", label="Поріг помірної посухи (SPEI = −1.0)")
    ax1.axhline(-1.5, color="#dc2626", linewidth=1.1, linestyle=":", label="Поріг сильної посухи (SPEI = −1.5)")

    # Коридор min–max по території області
    ax1.fill_between(
        years, yearly["spei_min"], yearly["spei_max"],
        color="#3b82f6", alpha=0.18, label="Діапазон по області (min – max)",
    )
    ax1.plot(years, yearly["spei_mean"], color="#1e3a8a", linewidth=2.2, marker="o", markersize=4.5, label="Середнє по області")

    # Підсвічуємо посушливі роки (SPEI <= -1.0 або >=30% площі під посухою)
    drought_mask = (yearly["spei_mean"] <= -1.0) | (yearly["drought_area_pct"] >= 30.0)
    drought_df = yearly[drought_mask]
    ax1.scatter(
        drought_df["year"], drought_df["spei_mean"],
        color="#dc2626", edgecolor="white", s=75, linewidth=1.2, zorder=5,
        label="Посушливі роки",
    )

    for _, row in drought_df.iterrows():
        ax1.annotate(
            f"{int(row['year'])}",
            xy=(row["year"], row["spei_mean"]),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#991b1b",
        )

    ax1.set_ylabel("Індекс посухи SPEI-3\n(червень–серпень)", fontsize=10, fontweight="bold", color="#1e293b")
    ax1.set_ylim(min(-2.2, yearly["spei_min"].min() - 0.35), max(1.8, yearly["spei_max"].max() + 0.3))
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_title(
        "Посухи в Миколаївській області (2000–2025): кліматичний індекс SPEI-3 та вологість ґрунту",
        fontsize=13, fontweight="bold", color="#0f172a", pad=12,
    )

    # --- Нижня панель: Вологість ґрунту (кореневий шар) min/max/mean ---
    sm_mean = yearly["sm_root_mean"] * 100
    sm_min = yearly["sm_root_min"] * 100
    sm_max = yearly["sm_root_max"] * 100
    long_term_mean = sm_mean.mean()

    ax2.fill_between(
        years, sm_min, sm_max,
        color="#10b981", alpha=0.22, label="Діапазон вологості ґрунту по області (min – max)",
    )
    ax2.plot(years, sm_mean, color="#047857", linewidth=2.2, marker="s", markersize=4.2, label="Середня вологість ґрунту (квітень–серпень)")
    ax2.axhline(long_term_mean, color="#475569", linewidth=1.0, linestyle="--", label=f"Багаторічна норма ({long_term_mean:.1f}%)")

    # Підсвічуємо провали вологості в ті самі посушливі роки
    ax2.scatter(
        drought_df["year"], drought_df["sm_root_mean"] * 100,
        color="#dc2626", edgecolor="white", s=65, linewidth=1.1, zorder=5,
    )

    ax2.set_ylabel("Вологість ґрунту\n(кореневий шар, %)", fontsize=10, fontweight="bold", color="#1e293b")
    ax2.set_xlabel("Рік", fontsize=10, fontweight="bold", color="#1e293b")
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax2.tick_params(axis="x", rotation=45, labelsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    out_path = CHARTS_DIR / "drought_timeline.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Графік збережено у {out_path}")
    print("Виявлені посушливі роки:", drought_df["year"].astype(int).tolist())
    plt.show()


if __name__ == "__main__":
    plot_drought_timeline()