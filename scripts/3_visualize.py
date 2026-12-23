from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from scipy.interpolate import griddata
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm, ListedColormap
import io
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

def interpolate_to_oblast(points_df: pd.DataFrame, value_col: str, land_geom, res: int = 220):
    """Інтерполює точкові значення на регулярну сітку всередині контуру області."""
    minx, miny, maxx, maxy = land_geom.bounds
    gx = np.linspace(minx, maxx, res)
    gy = np.linspace(miny, maxy, res)
    xi, yi = np.meshgrid(gx, gy)

    coords = points_df[["lon", "lat"]].to_numpy()
    vals = points_df[value_col].to_numpy(dtype=float)

    zi = griddata(coords, vals, (xi, yi), method="linear")
    zi_near = griddata(coords, vals, (xi, yi), method="nearest")
    zi = np.where(np.isnan(zi), zi_near, zi)

    mask = shapely.contains_xy(land_geom, xi, yi)
    zi = np.where(mask, zi, np.nan)
    return xi, yi, zi


def plot_top_drought_years(n_years: int = 6):
    """Будує чітку районну картограму 6 найпосушливіших років у проєкції UTM 36N."""
    raions = gpd.read_file(RAW_DIR / "mykolaiv_raions.geojson").to_crs(epsg=32636)
    yearly = pd.read_csv(PROC_DIR / "yearly_drought_summary.csv")
    py_df = pd.read_csv(PROC_DIR / "point_year_drought.csv")

    top_years = yearly.sort_values("spei_mean").head(n_years).sort_values("year")

    # Дискретна контрастна шкала саме для посухи (без порожньої синьої половини)
    bounds = [-2.2, -1.5, -1.0, -0.5, 0.0, 1.0]
    colors = ["#991b1b", "#ef4444", "#fb923c", "#fef08a", "#dcfce7"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.6), dpi=200)
    fig.patch.set_facecolor("white")

    for ax, (_, yrow) in zip(axes.flat, top_years.iterrows()):
        yr = int(yrow["year"])
        raion_vals = (
            py_df[py_df["year"] == yr]
            .groupby("raion", as_index=False)["spei_season"]
            .mean()
        )
        merged = raions.merge(raion_vals, left_on="shapeName", right_on="raion", how="left")

        merged.plot(
            column="spei_season",
            ax=ax,
            cmap=cmap,
            norm=norm,
            edgecolor="#334155",
            linewidth=0.65,
            missing_kwds={"color": "#e2e8f0"},
        )
        raions.dissolve().boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.3)

        # Короткі підписи значень для найсухіших/ключових районів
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
            f"{yr} рік  |  SPEI: {yrow['spei_mean']:.2f}  |  Посуха: {yrow['drought_area_pct']:.0f}% площі",
            fontsize=10.2,
            fontweight="bold",
            color="#991b1b" if is_major else "#334155",
            pad=6,
        )
        ax.set_axis_off()

    # Дискретна легенда знизу
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.18, 0.05, 0.64, 0.025])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", ticks=[-1.85, -1.25, -0.75, -0.25, 0.5])
    cbar.ax.set_xticklabels([
        "Сильна посуха\n(SPEI ≤ −1.5)",
        "Помірна посуха\n(−1.5 … −1.0)",
        "Дефіцит вологи\n(−1.0 … −0.5)",
        "Близько до норми\n(−0.5 … 0.0)",
        "Норма / волого\n(> 0.0)",
    ], fontsize=8.8)
    cbar.ax.tick_params(length=0)

    fig.suptitle(
        "Як посуха розподілялась по районах Миколаївської області у 6 найсухіших роках (2000–2025)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )
    plt.subplots_adjust(left=0.03, right=0.97, top=0.91, bottom=0.13, wspace=0.05, hspace=0.14)

    out_path = MAPS_DIR / "top_drought_years_grid.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Оновлену картограму збережено у {out_path}")
    plt.show()

def plot_drought_risk_raions():
    """Слайд 3: поруч (1) частота посух за 26 років та (2) середня вологість ґрунту по районах."""
    raions = gpd.read_file(RAW_DIR / "mykolaiv_raions.geojson").to_crs(epsg=32636)
    py_df = pd.read_csv(PROC_DIR / "point_year_drought.csv")

    # Агрегація по районах
    raion_year = (
        py_df.groupby(["raion", "year"], as_index=False)
        .agg(spei_season=("spei_season", "mean"), sm_root=("sm_root_mean", "mean"))
    )
    raion_year["is_drought"] = (raion_year["spei_season"] <= -1.0).astype(int)

    raion_stats = (
        raion_year.groupby("raion", as_index=False)
        .agg(
            drought_years=("is_drought", "sum"),
            mean_sm_pct=("sm_root", lambda s: s.mean() * 100),
        )
    )
    merged = raions.merge(raion_stats, left_on="shapeName", right_on="raion", how="left")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 7.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Ліва карта: кількість посушливих років (2000–2025)
    merged.plot(
        column="drought_years",
        ax=ax1,
        cmap="YlOrRd",
        edgecolor="#334155",
        linewidth=0.75,
        legend=True,
        legend_kwds={"label": "Кількість посушливих років (SPEI ≤ −1.0)", "orientation": "horizontal", "pad": 0.04, "shrink": 0.8},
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
    ax1.set_title("Частота посух по районах (2000–2025)", fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_axis_off()

    # Права карта: багаторічна середня вологість кореневого шару ґрунту (%)
    merged.plot(
        column="mean_sm_pct",
        ax=ax2,
        cmap="RdYlGn",
        edgecolor="#334155",
        linewidth=0.75,
        legend=True,
        legend_kwds={"label": "Середня вологість ґрунту у квітні–серпні (%)", "orientation": "horizontal", "pad": 0.04, "shrink": 0.8},
    )
    raions.dissolve().boundary.plot(ax=ax2, edgecolor="#0f172a", linewidth=1.4)
    for _, row in merged.iterrows():
        pt = row.geometry.representative_point()
        sm_val = row["mean_sm_pct"]
        if pd.notna(sm_val):
            ax2.text(
                pt.x, pt.y, f"{row['shapeName']}\n{sm_val:.0f}%",
                fontsize=6.5, ha="center", va="center", fontweight="bold",
                color="#0f172a",
            )
    ax2.set_title("Фонова вологість кореневого шару ґрунту (квітень–серпень)", fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_axis_off()

    fig.suptitle(
        "Географія ризику посух у Миколаївській області: де б'є найчастіше і де ґрунт найсухіший",
        fontsize=13.5, fontweight="bold", color="#0f172a", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = MAPS_DIR / "drought_risk_raions.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Карту ризику збережено у {out_path}")
    plt.show()


def create_drought_gif():
    """Генерує GIF-анімацію просторової динаміки SPEI-3 по районах за 2000–2025 роки."""
    raions = gpd.read_file(RAW_DIR / "mykolaiv_raions.geojson").to_crs(epsg=32636)
    yearly = pd.read_csv(PROC_DIR / "yearly_drought_summary.csv").sort_values("year")
    py_df = pd.read_csv(PROC_DIR / "point_year_drought.csv")

    bounds = [-2.2, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.2]
    colors = ["#991b1b", "#ef4444", "#fb923c", "#fef08a", "#dcfce7", "#86efac", "#2563eb"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N)

    frames = []
    durations = []
    years_list = yearly["year"].astype(int).tolist()
    print(f"Генерую GIF-анімацію за {len(years_list)} років...")

    for _, yrow in yearly.iterrows():
        yr = int(yrow["year"])
        raion_vals = (
            py_df[py_df["year"] == yr]
            .groupby("raion", as_index=False)["spei_season"]
            .mean()
        )
        merged = raions.merge(raion_vals, left_on="shapeName", right_on="raion", how="left")

        fig, ax = plt.subplots(figsize=(7.2, 7.0), dpi=130)
        fig.patch.set_facecolor("white")

        merged.plot(
            column="spei_season", ax=ax, cmap=cmap, norm=norm,
            edgecolor="#334155", linewidth=0.7,
        )
        raions.dissolve().boundary.plot(ax=ax, edgecolor="#0f172a", linewidth=1.4)
        ax.set_axis_off()

        is_drought_yr = yrow["drought_area_pct"] >= 30
        title_color = "#b91c1c" if is_drought_yr else "#0f172a"
        ax.set_title(
            f"Миколаївська область — {yr} рік\n"
            f"Середній SPEI-3: {yrow['spei_mean']:+.2f}  |  Площа в посусі: {yrow['drought_area_pct']:.0f}%",
            fontsize=12.5, fontweight="bold", color=title_color, pad=10,
        )

        # Компактна легенда знизу
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03)
        cbar.set_ticks([-1.85, -1.25, -0.75, -0.25, 0.25, 0.75, 1.6])
        cbar.set_ticklabels(["Сильна\nпосуха", "Помірна", "Дефіцит", "Близько\nнорми", "Норма", "Волого", "Дуже\nволого"], fontsize=7.5)
        cbar.ax.tick_params(length=0)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
        # Робимо паузу довшою на ключових посушливих роках, щоб встигнути роздивитись
        durations.append(1500 if is_drought_yr else 650)

    out_gif = ANIM_DIR / "mykolaiv_drought_2000_2025.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"GIF-анімацію збережено у {out_gif}")

if __name__ == "__main__":
    plot_drought_timeline()
    plot_top_drought_years(6)
    plot_drought_risk_raions()
    create_drought_gif()