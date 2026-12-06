"""Draw the 1991 GDP choropleth as PNG and SVG, without generating PDF."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np


def make_normalization(values, options: dict) -> LogNorm:
    numeric = np.asarray(values, dtype=float)
    positive = numeric[np.isfinite(numeric) & (numeric > 0)]
    if not len(positive):
        raise ValueError("Logarithmic colors need at least one positive GDP value.")
    minimum, maximum = options["vmin_usd"], options["vmax_usd"]
    if minimum <= 0 or maximum <= minimum:
        raise ValueError("Logarithmic bounds must satisfy 0 < vmin < vmax.")
    if positive.min() < minimum or positive.max() > maximum:
        raise ValueError("The GDP values exceed the chosen scale; do not silently clip.")
    return LogNorm(vmin=minimum, vmax=maximum, clip=False)


def load_prepared(root: Path):
    config = json.loads((root / "analysis_config.json").read_text(encoding="utf-8"))
    audit = json.loads((root / "outputs/gdp_join_audit.json").read_text(encoding="utf-8"))
    if audit["year"] != config["gdp_map_year"] or audit["unmatched_source_names"]:
        raise ValueError("GDP preparation is stale or contains unmatched source observations.")
    source_hash = hashlib.sha256((root / config["source_csv"]).read_bytes()).hexdigest()
    if source_hash != audit["source_sha256"]:
        raise ValueError("Source hash changed; rerun prepare_gdp_map.py.")
    prepared_path = root / "outputs/gdp_1991_joined.geojson"
    expected_hashes = {
        prepared_path: audit["joined_geojson_sha256"],
        root / config["gdp_map"]["boundary_archive"]: audit["boundary"]["sha256"],
        root / config["gdp_map"]["country_aliases"]: audit["mapping_aliases_sha256"],
    }
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != expected for path, expected in expected_hashes.items()):
        raise ValueError("Prepared data, aliases or boundaries changed; rerun prepare_gdp_map.py.")
    world = gpd.read_file(prepared_path)
    if len(world) != audit["boundary"]["feature_count"]:
        raise ValueError("The prepared boundary feature count does not match the join audit.")
    observed = world.loc[world["gdp_available"]]
    if len(observed) != audit["colored_boundary_feature_count"]:
        raise ValueError("The prepared colorable feature count does not match the join audit.")
    if not observed["year"].eq(config["gdp_map_year"]).all():
        raise ValueError("The map contains observations from another year.")
    if world.crs is None or not world.geometry.is_valid.all():
        raise ValueError("The prepared map requires valid geometries and a CRS.")
    return config, audit, world


def create_map(world: gpd.GeoDataFrame, audit: dict, options: dict):
    available = world["gdp_available"].eq(True)
    if available.any() and not world.loc[available, "gdp_usd"].gt(0).all():
        raise ValueError("Nonpositive GDP cannot enter the logarithmic color scale.")
    norm = make_normalization(world.loc[available, "gdp_usd"], options)
    projected = world.to_crs(options["projection"])
    if not np.isfinite(projected.total_bounds).all():
        raise ValueError("Projection produced invalid world bounds.")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": "#253047", "figure.facecolor": "white"}):
        fig = plt.figure(figsize=(12, 7.6))
        ax = fig.add_axes([0.035, 0.24, 0.93, 0.64])
        fig.text(0.055, 0.958, f"GDP distribution across countries and territories, {audit['year']}",
                 ha="left", va="top", fontsize=18, fontweight="bold")
        fig.text(0.055, 0.912, "Total GDP (USD), logarithmic color scale; contemporary boundaries",
                 fontsize=10.5, ha="left", color="#626D7E")
        # Draw missing features separately: missing values never enter the numeric norm.
        if (~available).any():
            projected.loc[~available].plot(ax=ax, color=options["missing_color"],
                                           edgecolor="#FFFFFF", linewidth=0.26, zorder=1)
        projected.loc[available].plot(ax=ax, column="gdp_usd", cmap=options["colormap"],
                                     norm=norm, edgecolor="#FFFFFF", linewidth=0.26, zorder=2)
        ax.set_axis_off()
        ax.margins(0.015)
        scale = matplotlib.cm.ScalarMappable(norm=norm, cmap=options["colormap"])
        scale.set_array([])
        cb_ax = fig.add_axes([0.22, 0.162, 0.58, 0.022])
        colorbar = fig.colorbar(scale, cax=cb_ax, orientation="horizontal")
        ticks = [1e8, 1e9, 1e10, 1e11, 1e12, 1e13]
        colorbar.set_ticks(ticks, labels=["100M", "1B", "10B", "100B", "1T", "10T"])
        colorbar.ax.xaxis.set_major_locator(FixedLocator(ticks))
        colorbar.ax.xaxis.set_minor_locator(NullLocator())
        colorbar.ax.tick_params(length=3, labelsize=9, colors="#596579")
        colorbar.outline.set_visible(False)
        colorbar.set_label("GDP (USD, logarithmic scale)", fontsize=10, labelpad=8)
        fig.legend(handles=[Patch(facecolor=options["missing_color"], edgecolor="#A9AFB7",
                                  label="No 1991 GDP data")],
                   loc="upper left", bbox_to_anchor=(0.048, 0.202), frameon=False,
                   fontsize=9, handlelength=1.4)
        fig.text(0.055, 0.078,
                 f"Coverage: {audit['matched_source_count']}/{audit['source_observation_count']} source records matched; missing regions remain gray.",
                 fontsize=9, color="#626D7E")
        fig.text(0.055, 0.050,
                 "Sources: Kaggle GDP dataset; Natural Earth 1:10m Admin 0 Countries v5.1.1. Projection: Robinson.",
                 fontsize=8.5, color="#626D7E")
        fig.text(0.055, 0.022,
                 "Modern boundaries are used for historical values; territorial outlines follow the source and are not a sovereignty claim.",
                 fontsize=8.3, color="#626D7E")
        return fig, ax, norm, colorbar


def main() -> None:
    config, audit, world = load_prepared(ROOT)
    options = config["gdp_map"]
    fig, _, norm, _ = create_map(world, audit, options)
    paths = []
    try:
        with plt.rc_context({"svg.fonttype": "none"}):
            for extension in ["png", "svg"]:
                path = ROOT / "outputs" / f"gdp_world_{audit['year']}.{extension}"
                fig.savefig(path, dpi=options["png_dpi"], facecolor="white")
                paths.append(path)
    finally:
        plt.close(fig)
    manifest = {
        "task": "Part I, question 2 / actions 5-6", "year": audit["year"],
        "chart_type": "choropleth", "metric": "total GDP", "unit": "USD",
        "price_basis": "not established by source CSV",
        "colormap": options["colormap"], "colormap_type": "sequential",
        "normalization": "LogNorm", "vmin_usd": norm.vmin, "vmax_usd": norm.vmax,
        "colorbar_tick_usd": [1e8, 1e9, 1e10, 1e11, 1e12, 1e13],
        "colormap_value_changes_only": True, "raw_gdp_values_transformed": False,
        "imputed": False, "projection": options["projection"],
        "source_records_matched": audit["matched_source_count"],
        "boundary_features_with_gdp": audit["colored_boundary_feature_count"],
        "boundary_features_without_gdp": audit["no_data_boundary_feature_count"],
        "missing_color": options["missing_color"], "source_sha256": audit["source_sha256"],
        "boundary_sha256": audit["boundary"]["sha256"],
        "boundary_version": audit["boundary"]["version"],
        "matplotlib_version": matplotlib.__version__,
        "outputs": [str(path.relative_to(ROOT)) for path in paths],
        "new_pdf_created": False,
    }
    (ROOT / "outputs/gdp_map_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("GDP map exported with cividis + logarithmic normalization; no PDF generated.")
    for path in paths:
        print(f"Exported: {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
