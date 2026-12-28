from pathlib import Path
import io
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm, ListedColormap
from PIL import Image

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
    """Динаміка SPEI-5, пікового місячного SPEI-1 та насичення кореневого шару GWETROOT."""
    yearly = pd.read_csv(PROC_DIR / "yearly_drought_summary.csv").sort_values("year")
    years = yearly["year"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.6), dpi=200, sharex=True,
        gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    # Верхня панель: SPEI-5 (квітень–серпень) + піковий місяць SPEI-1
    ax1.axhspan(-3.0, -1.5, color="#fee2e2", alpha=0.5, zorder=0)
    ax1.axhspan(-1.5, -1.0, color="#ffedd5", alpha=0.6, zorder=0)
    ax1.axhline(0, color="#64748b", linewidth=0.8, alpha=0.6)
    ax1.axhline(-1.0, color="#ea580c", linewidth=1.0, linestyle="--", label="SPEI = −1.0 (помірна)")
    ax1.axhline(-1.5, color="#dc2626", linewidth=1.0, linestyle=":", label="SPEI = −1.5 (сильна)")

    ax1.fill_between(years, yearly["spei_min"], yearly["spei_max"], color="#3b82f6", alpha=0.16, label="SPEI-5 (min–max)")
    ax1.plot(years, yearly["spei_mean"], color="#1e3a8a", linewidth=2.1, marker="o", markersize=4.2, label="SPEI-5 (сер. по області)")
    ax1.plot(
        years, yearly["spei_1_min_mean"], color="#9a3412", linewidth=0.9, linestyle=":",
        marker="v", markersize=4.2, alpha=0.75, label="Найсухіший місяць (сер. min SPEI-1)",
    )

    drought_mask = (yearly["spei_mean"] <= -1.0) | (yearly["drought_area_pct"] >= 30.0)
    drought_df = yearly[drought_mask]
    ax1.scatter(drought_df["year"], drought_df["spei_mean"], color="#dc2626", edgecolor="white", s=70, linewidth=1.1, zorder=5, label="Посушливі сезони")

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

    # Позначити роки з короткою внутрішньосезонною посухою, не видні в SPEI-5 (напр. 2024)
    intra_only = yearly[(~drought_mask) & (yearly["spei_1_min_mean"] <= -1.5)]
    for _, row in intra_only.iterrows():
        ax1.annotate(
            f"{int(row['year'])}*",
            xy=(row["year"], row["spei_1_min_mean"]),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            color="#9a3412",
        )

    ax1.set_ylabel("SPEI-5 (квітень–серпень)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ymin = min(-2.2, yearly["spei_min"].min() - 0.3, yearly["spei_1_min_mean"].min() - 0.3)
    ymax = max(1.8, yearly["spei_max"].max() + 0.3)
    ax1.set_ylim(ymin, ymax)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_title("Миколаївська область, 2000–2025: SPEI-5, пікові місяці SPEI-1 та GWETROOT", fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)

    # Нижня панель: відносний ступінь насичення кореневого шару GWETROOT (0–1)
    long_term_mean = yearly["sm_root_mean"].mean()

    ax2.fill_between(years, yearly["sm_root_min"], yearly["sm_root_max"], color="#10b981", alpha=0.2, label="Діапазон (min–max)")
    ax2.plot(years, yearly["sm_root_mean"], color="#047857", linewidth=2.1, marker="s", markersize=4.0, label="Середнє GWETROOT (квітень–серпень)")
    ax2.axhline(long_term_mean, color="#475569", linewidth=1.0, linestyle="--", label=f"Середнє за 26 р. ({long_term_mean:.3f})")
    ax2.scatter(drought_df["year"], drought_df["sm_root_mean"], color="#dc2626", edgecolor="white", s=60, linewidth=1.1, zorder=5)

    ax2.set_ylabel("GWETROOT (насичення 0–1)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax2.set_xlabel("Рік", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax2.tick_params(axis="x", rotation=45, labelsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    out_path = CHARTS_DIR / "drought_timeline.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Збережено {out_path}")


def plot_monthly_spei1_heatmap():
    """Теплова карта SPEI-1 по місяцях (квітень–жовтень) для виявлення коротких посух."""
    df = pd.read_csv(PROC_DIR / "mykolaiv_monthly_indices.csv")
    months = [4, 5, 6, 7, 8, 9, 10]
    month_labels = ["Кві", "Тра", "Чер", "Лип", "Сер", "Вер", "Жов"]

    piv = (
        df[df["month"].isin(months)]
        .groupby(["year", "month"])["spei_1"]
        .mean()
        .unstack("month")
        .reindex(columns=months)
        .sort_index()
    )

    bounds = [-2.2, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.2]
    colors = ["#991b1b", "#ef4444", "#fb923c", "#fef08a", "#dcfce7", "#86efac", "#2563eb"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(9.2, 8.8), dpi=200)
    fig.patch.set_facecolor("white")
    im = ax.imshow(piv.to_numpy(), cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(month_labels, fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index.astype(int), fontsize=8.3)

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iat[i, j]
            if pd.notna(val):
                ax.text(
                    j, i, f"{val:+.1f}",
                    ha="center", va="center", fontsize=6.8,
                    color="white" if val <= -1.5 or val >= 1.0 else "#1e293b",
                    fontweight="bold" if val <= -1.0 else "normal",
                )

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.032, pad=0.06)
    cbar.set_ticks([-1.85, -1.25, -0.75, -0.25, 0.25, 0.75, 1.6])
    cbar.set_ticklabels(["Сильна", "Помірна", "Дефіцит", "Близько\nнорми", "Норма", "Волого", "Дуже\nволого"], fontsize=8)
    cbar.ax.tick_params(length=0)

    ax.set_title("Місячний SPEI-1 по області (2000–2025): короткі посухи всередині сезону", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
    out_path = CHARTS_DIR / "drought_monthly_heatmap.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Збережено {out_path}")


def plot_top_drought_years(n_years: int = 6):
    """Районна картограма 6 найсухіших сезонів (SPEI-5, квітень–серпень) у UTM 36N."""
    raions = gpd.read_file(RAW_DIR / "mykolaiv_raions.geojson").to_crs(epsg=32636)
    yearly = pd.read_csv(PROC_DIR / "yearly_drought_summary.csv")
    py_df = pd.read_csv(PROC_DIR / "point_year_drought.csv")

    top_years = yearly.sort_values("spei_mean").head(n_years).sort_values("year")

    bounds = [-2.2, -1.5, -1.0, -0.5, 0.0, 1.0]
    colors = ["#991b1b", "#ef4444", "#fb923c", "#fef08a", "#dcfce7"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.4), dpi=200)
    fig.patch.set_facecolor("white")

    for ax, (_, yrow) in zip(axes.flat, top_years.iterrows()):
        yr = int(yrow["year"])
        raion_vals = py_df[py_df["year"] == yr].groupby("raion", as_index=False)["spei_season"].mean()
        merged = raions.merge(raion_vals, left_on="shapeName", right_on="raion", how="left")

        merged.plot(column="spei_season", ax=ax, cmap=cmap, norm=norm, edgecolor="#334155", linewidth=0.65)
        raions.dissolve().boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.3)

        for _, rrow in merged.iterrows():
            if pd.notna(rrow["spei_season"]) and rrow["spei_season"] <= -1.0:
                pt = rrow.geometry.representative_point()
                ax.text(
                    pt.x, pt.y, f"{rrow['spei_season']:.1f}",
                    fontsize=6.2, ha="center", va="center",
                    color="white" if rrow["spei_season"] <= -1.5 else "#1e293b",
                    fontweight="bold",
                )

        is_major = yrow["drought_area_pct"] >= 30
        ax.set_title(
            f"{yr}  ·  SPEI-5 {yrow['spei_mean']:.2f}  ·  {yrow['drought_area_pct']:.0f}% площі",
            fontsize=10.0, fontweight="bold", color="#991b1b" if is_major else "#334155", pad=6,
        )
        ax.set_axis_off()

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.18, 0.05, 0.64, 0.024])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", ticks=[-1.85, -1.25, -0.75, -0.25, 0.5])
    cbar.ax.set_xticklabels([
        "Сильна\n(≤ −1.5)",
        "Помірна\n(−1.5 … −1.0)",
        "Дефіцит\n(−1.0 … −0.5)",
        "Близько норми\n(−0.5 … 0.0)",
        "Норма\n(> 0.0)",
    ], fontsize=8.6)
    cbar.ax.tick_params(length=0)

    fig.suptitle("6 найсухіших сезонів по районах (SPEI-5, квітень–серпень, 2000–2025)", fontsize=13.0, fontweight="bold", color="#0f172a", y=0.97)
    plt.subplots_adjust(left=0.03, right=0.97, top=0.91, bottom=0.13, wspace=0.05, hspace=0.14)

    out_path = MAPS_DIR / "top_drought_years_grid.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Збережено {out_path}")


def plot_drought_risk_raions():
    """Повторюваність посух (SPEI-5) і середнє насичення ґрунту GWETROOT по районах."""
    raions = gpd.read_file(RAW_DIR / "mykolaiv_raions.geojson").to_crs(epsg=32636)
    py_df = pd.read_csv(PROC_DIR / "point_year_drought.csv")

    raion_year = (
        py_df.groupby(["raion", "year"], as_index=False)
        .agg(spei_season=("spei_season", "mean"), sm_root=("sm_root_mean", "mean"))
    )
    raion_year["is_drought"] = (raion_year["spei_season"] <= -1.0).astype(int)

    raion_stats = (
        raion_year.groupby("raion", as_index=False)
        .agg(drought_years=("is_drought", "sum"), mean_gwet=("sm_root", "mean"))
    )
    merged = raions.merge(raion_stats, left_on="shapeName", right_on="raion", how="left")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 7.0), dpi=200)
    fig.patch.set_facecolor("white")

    merged.plot(
        column="drought_years", ax=ax1, cmap="YlOrRd", edgecolor="#334155", linewidth=0.75,
        legend=True, legend_kwds={"label": "Кількість років із SPEI-5 ≤ −1.0", "orientation": "horizontal", "pad": 0.04, "shrink": 0.8},
    )
    raions.dissolve().boundary.plot(ax=ax1, edgecolor="#0f172a", linewidth=1.4)
    for _, row in merged.iterrows():
        pt = row.geometry.representative_point()
        yrs = int(row["drought_years"]) if pd.notna(row["drought_years"]) else 0
        ax1.text(
            pt.x, pt.y, f"{row['shapeName']}\n({yrs})",
            fontsize=6.5, ha="center", va="center", fontweight="bold",
            color="white" if yrs >= merged["drought_years"].max() - 1 else "#1e293b",
        )
    ax1.set_title("Частота посух (2000–2025)", fontsize=11.8, fontweight="bold", color="#0f172a", pad=8)
    ax1.set_axis_off()

    merged.plot(
        column="mean_gwet", ax=ax2, cmap="RdYlGn", edgecolor="#334155", linewidth=0.75,
        legend=True, legend_kwds={"label": "GWETROOT (відносне насичення 0–1)", "orientation": "horizontal", "pad": 0.04, "shrink": 0.8},
    )
    raions.dissolve().boundary.plot(ax=ax2, edgecolor="#0f172a", linewidth=1.4)
    for _, row in merged.iterrows():
        pt = row.geometry.representative_point()
        if pd.notna(row["mean_gwet"]):
            ax2.text(
                pt.x, pt.y, f"{row['shapeName']}\n{row['mean_gwet']:.2f}",
                fontsize=6.5, ha="center", va="center", fontweight="bold", color="#0f172a",
            )
    ax2.set_title("Середнє GWETROOT (квітень–серпень)", fontsize=11.8, fontweight="bold", color="#0f172a", pad=8)
    ax2.set_axis_off()

    fig.suptitle("Повторюваність посух і відносне насичення ґрунту по районах (2000–2025)", fontsize=13.0, fontweight="bold", color="#0f172a", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = MAPS_DIR / "drought_risk_raions.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Збережено {out_path}")


def create_drought_gif():
    """GIF-анімація SPEI-5 по районах за 2000–2025 роки."""
    raions = gpd.read_file(RAW_DIR / "mykolaiv_raions.geojson").to_crs(epsg=32636)
    yearly = pd.read_csv(PROC_DIR / "yearly_drought_summary.csv").sort_values("year")
    py_df = pd.read_csv(PROC_DIR / "point_year_drought.csv")

    bounds = [-2.2, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.2]
    colors = ["#991b1b", "#ef4444", "#fb923c", "#fef08a", "#dcfce7", "#86efac", "#2563eb"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N)

    frames, durations = [], []
    for _, yrow in yearly.iterrows():
        yr = int(yrow["year"])
        raion_vals = py_df[py_df["year"] == yr].groupby("raion", as_index=False)["spei_season"].mean()
        merged = raions.merge(raion_vals, left_on="shapeName", right_on="raion", how="left")

        fig, ax = plt.subplots(figsize=(7.2, 7.0), dpi=130)
        fig.patch.set_facecolor("white")
        merged.plot(column="spei_season", ax=ax, cmap=cmap, norm=norm, edgecolor="#334155", linewidth=0.7)
        raions.dissolve().boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.4)
        ax.set_axis_off()

        is_drought_yr = yrow["drought_area_pct"] >= 30
        ax.set_title(
            f"{yr}  ·  SPEI-5: {yrow['spei_mean']:+.2f}  ·  Посуха: {yrow['drought_area_pct']:.0f}%",
            fontsize=12.2, fontweight="bold", color="#b91c1c" if is_drought_yr else "#0f172a", pad=10,
        )

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03)
        cbar.set_ticks([-1.85, -1.25, -0.75, -0.25, 0.25, 0.75, 1.6])
        cbar.set_ticklabels(["Сильна", "Помірна", "Дефіцит", "Близько\nнорми", "Норма", "Волого", "Дуже\nволого"], fontsize=7.5)
        cbar.ax.tick_params(length=0)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
        durations.append(1500 if is_drought_yr else 650)

    out_gif = ANIM_DIR / "mykolaiv_drought_2000_2025.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"Збережено {out_gif}")


if __name__ == "__main__":
    plot_drought_timeline()
    plot_monthly_spei1_heatmap()
    plot_top_drought_years(6)
    plot_drought_risk_raions()
    create_drought_gif()