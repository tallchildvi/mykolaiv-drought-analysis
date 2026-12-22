from pathlib import Path
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
MAPS_DIR = BASE_DIR / "outputs" / "maps"
MAPS_DIR.mkdir(parents=True, exist_ok=True)


def plot_grid():
    oblast = gpd.read_file(RAW_DIR / "mykolaiv_oblast.geojson")
    raions = gpd.read_file(RAW_DIR / "mykolaiv_raions.geojson")
    grid_df = pd.read_csv(RAW_DIR / "grid_points.csv")

    fig, ax = plt.subplots(figsize=(10, 9), dpi=150)

    # Райони та зовнішній контур області
    raions.plot(ax=ax, facecolor="#f4f6f8", edgecolor="#8c9aa8", linewidth=0.9)
    oblast.boundary.plot(ax=ax, edgecolor="#1f2937", linewidth=1.8)

    # Точки сітки, розфарбовані по районах
    unique_raions = sorted(grid_df["raion"].unique())
    cmap = plt.get_cmap("tab20", len(unique_raions))

    for idx, raion_name in enumerate(unique_raions):
        sub = grid_df[grid_df["raion"] == raion_name]
        ax.scatter(
            sub["lon"],
            sub["lat"],
            s=42,
            color=cmap(idx),
            edgecolor="white",
            linewidth=0.6,
            label=f"{raion_name} ({len(sub)})",
            zorder=4,
        )

    # Підписи районів
    for _, row in raions.iterrows():
        pt = row.geometry.representative_point()
        ax.text(
            pt.x,
            pt.y,
            row["shapeName"],
            fontsize=7.5,
            fontweight="bold",
            color="#374151",
            ha="center",
            va="center",
            alpha=0.85,
            zorder=5,
        )

    ax.set_title(
        f"Просторова сітка ERA5-Land у Миколаївській області ({len(grid_df)} точок)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Довгота (°E)")
    ax.set_ylabel("Широта (°N)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(
        title="Райони (к-ть точок)",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
        title_fontsize=8.5,
        frameon=True,
    )

    plt.tight_layout()
    out_path = MAPS_DIR / "grid_preview.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Карту сітки збережено у {out_path}")
    plt.show()


if __name__ == "__main__":
    plot_grid()