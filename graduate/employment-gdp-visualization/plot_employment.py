"""Create the grouped employment chart as PNG, SVG and vector PDF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
EXPORT_STYLE = {"pdf.fonttype": 42, "svg.fonttype": "none"}

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from audit_data import select_employment


def load_selection(root: Path) -> tuple[dict, dict]:
    """Read raw data and reject a stale or altered audited selection."""
    config = json.loads((root / "analysis_config.json").read_text(encoding="utf-8"))
    source = (root / config["source_csv"]).resolve()
    if not source.is_relative_to(root):
        raise ValueError("The source CSV must be inside the project directory.")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    selection = select_employment(pd.read_csv(source), config)
    prepared_path = root / "outputs" / f"selected_employment_{selection['year']}.json"
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    if prepared["source_sha256"] != source_hash:
        raise ValueError("The source hash differs from the audit; run audit_data.py again.")
    for key in ["year", "country_order", "sector_order", "wide_records", "long_records"]:
        if prepared[key] != selection[key]:
            raise ValueError(f"The prepared selection is stale or altered: {key}.")
    selection["source_sha256"] = source_hash
    return config, selection


def create_figure(selection: dict, options: dict):
    """Map categories to colors and raw percentage values to bar heights."""
    sectors = selection["sector_order"]
    countries = selection["country_order"]
    colors = options["sector_colors"]
    if set(colors) != set(sectors) or len(set(colors.values())) != len(sectors):
        raise ValueError("Each sector must have one distinct categorical color.")
    if options["axis_min_pct"] != 0 or options["axis_max_pct"] != 100:
        raise ValueError("Employment percentage bars must use the 0-100 baseline and range.")
    if options["label_decimal_places"] not in [0, 1, 2]:
        raise ValueError("Use zero, one or two decimals for readable value labels.")
    style = {
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": "#253047", "axes.labelcolor": "#253047",
        "xtick.color": "#253047", "ytick.color": "#596579",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(11.5, 6.2))
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.19, top=0.77)
        fig.text(0.09, 0.94, f"Employment by sector in five countries, {selection['year']}",
                 fontsize=18, fontweight="bold", ha="left", va="top")
        centers = np.arange(len(countries), dtype=float)
        width = 0.23
        containers = []
        for index, sector in enumerate(sectors):
            values = [record[sector] for record in selection["wide_records"]]
            bars = ax.bar(centers + (index - 1) * width, values, width=width,
                          color=colors[sector], label=sector, edgecolor="white",
                          linewidth=0.65, zorder=3)
            ax.bar_label(bars, labels=[f"{value:.{options['label_decimal_places']}f}" for value in values],
                         padding=4, fontsize=10, color="#253047")
            containers.append(bars)
        ax.set_xticks(centers, countries)
        ax.set_xlim(-0.6, len(countries) - 0.4)
        ax.set_ylim(options["axis_min_pct"], options["axis_max_pct"])
        ax.set_yticks(np.arange(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_ylabel("Share of total employment (%)", labelpad=12)
        ax.set_xlabel("Country", labelpad=13)
        ax.grid(axis="y", color="#E2E7ED", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#9DA7B4")
        ax.tick_params(axis="both", length=0, pad=9)
        fig.legend(handles=containers, labels=sectors, loc="upper left",
                   bbox_to_anchor=(0.085, 0.87), ncols=3, frameon=False,
                   handlelength=1.4, columnspacing=2.2, fontsize=11)
        fig.text(0.09, 0.072,
                 "Source: Kaggle, Global Jobs, GDP and Unemployment Data (1991-2022).",
                 fontsize=9, color="#626D7E", ha="left")
        decimals = options["label_decimal_places"]
        precision_label = f"{decimals} decimal place" + ("s" if decimals != 1 else "")
        fig.text(0.09, 0.037,
                 f"Bars use original employment shares; labels are rounded to {precision_label}.",
                 fontsize=9, color="#626D7E", ha="left")
        return fig, ax, containers


def export_figure(fig, directory: Path, year: int, dpi: int) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(EXPORT_STYLE):
        for extension in ["png", "svg", "pdf"]:
            path = directory / f"employment_grouped_{year}.{extension}"
            fig.savefig(path, dpi=dpi, facecolor="white")
            paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root.resolve()
    config, selection = load_selection(root)
    fig, ax, containers = create_figure(selection, config["employment_chart"])
    try:
        fig.canvas.draw()
        assert len(ax.patches) == 15
        for sector, bars in zip(selection["sector_order"], containers, strict=True):
            assert all(bar.get_y() == 0 for bar in bars)
            assert [bar.get_height() for bar in bars] == [row[sector] for row in selection["wide_records"]]
        outputs = export_figure(fig, root / "outputs", selection["year"], config["employment_chart"]["png_dpi"])
    finally:
        plt.close(fig)
    manifest = {
        "task": "Employment by sector", "chart_type": "grouped bar chart",
        "year": selection["year"], "country_order": selection["country_order"],
        "sector_order": selection["sector_order"],
        "bar_count": 15, "unit": selection["unit"],
        "axis_range_pct": [0, 100],
        "value_label_decimal_places": config["employment_chart"]["label_decimal_places"],
        "colors": config["employment_chart"]["sector_colors"],
        "palette_source_url": config["employment_chart"]["palette_source_url"],
        "source_sha256": selection["source_sha256"],
        "renormalized": False, "imputed": False,
        "python_version": platform.python_version(), "matplotlib_version": matplotlib.__version__,
        "outputs": [str(path.relative_to(root)) for path in outputs],
    }
    (root / "outputs" / "employment_chart_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {selection['year']}: five countries, three sectors, 15 grouped bars.")
    for path in outputs:
        print(f"Exported: {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
