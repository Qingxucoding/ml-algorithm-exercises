"""Audit the source CSV and record the selected employment values."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COUNTRY, YEAR, GDP = "Country Name", "Year", "GDP (in USD)"
SECTORS = [f"Employment Sector: {sector}" for sector in ["Agriculture", "Industry", "Services"]]
REQUIRED_COLUMNS = [COUNTRY, YEAR, *SECTORS, "Unemployment Rate", GDP]


def validate_schema(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame.empty:
        raise ValueError("The dataset is empty.")
    if frame[COUNTRY].isna().any() or frame[COUNTRY].astype(str).str.strip().eq("").any():
        raise ValueError("Country names must be present and nonblank.")
    for column in REQUIRED_COLUMNS[1:]:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"Column is not numeric: {column}")
        if not np.isfinite(frame[column].dropna().to_numpy()).all():
            raise ValueError(f"Column contains a nonfinite value: {column}")
    if frame[YEAR].isna().any() or not frame[YEAR].mod(1).eq(0).all():
        raise ValueError("Years must be nonmissing integers.")


def audit_frame(frame: pd.DataFrame, map_year: int, tolerance: float) -> dict:
    """Distinguish missing cells from entirely absent country-year records."""
    validate_schema(frame)
    years = sorted(int(value) for value in frame[YEAR].unique())
    countries = sorted(frame[COUNTRY].unique().tolist())
    coverage = frame.groupby(YEAR)[COUNTRY].nunique()
    totals = frame[SECTORS].sum(axis=1, min_count=len(SECTORS))
    deviations = (totals - 100).abs()
    gdp_year = frame.loc[frame[YEAR].eq(map_year)]
    positive_gdp = gdp_year.loc[gdp_year[GDP].gt(0), GDP].dropna()
    observed_pairs = len(frame[[COUNTRY, YEAR]].drop_duplicates())
    return {
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "columns": frame.columns.tolist(),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "country_or_territory_count": len(countries),
        "year_min": min(years),
        "year_max": max(years),
        "observed_year_count": len(years),
        "missing_calendar_years": sorted(set(range(min(years), max(years) + 1)) - set(years)),
        "missing_cells_by_column": {column: int(value) for column, value in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_country_year_rows": int(frame.duplicated([COUNTRY, YEAR]).sum()),
        "country_names_with_outer_whitespace": sorted(frame.loc[frame[COUNTRY].ne(frame[COUNTRY].str.strip()), COUNTRY].unique().tolist()),
        "country_or_territory_counts_by_year": {str(year): int(count) for year, count in coverage.items()},
        "absent_country_year_pairs_relative_to_full_observed_grid": len(countries) * len(years) - observed_pairs,
        "employment": {
            "source_columns": SECTORS,
            "unit_interpretation": "percent of total employment, on a 0-100 scale",
            "unit_evidence": "Observed shares are in 0-100; three-sector totals are approximately 100.",
            "interpretation_status": "inferred from values, not verified against indicator metadata",
            "range_by_sector": {column: {"min": float(frame[column].min()), "max": float(frame[column].max())} for column in SECTORS},
            "rows_with_out_of_range_sector_values": int(((frame[SECTORS] < 0) | (frame[SECTORS] > 100)).any(axis=1).sum()),
            "incomplete_sector_rows": int(frame[SECTORS].isna().any(axis=1).sum()),
            "sector_sum_min": float(totals.min()) if totals.notna().any() else None,
            "sector_sum_max": float(totals.max()) if totals.notna().any() else None,
            "max_sector_sum_error_percentage_points": float(deviations.max()) if deviations.notna().any() else None,
            "sum_tolerance_percentage_points": tolerance,
            "complete_rows_outside_sum_tolerance": int(deviations.gt(tolerance).sum()),
            "renormalized": False,
        },
        "gdp": {
            "source_column": GDP,
            "confirmed_unit_from_header": "USD",
            "metric_interpretation": "GDP total, not GDP per capita",
            "price_basis_and_indicator_code": "not supplied by the CSV; not independently confirmed",
            "map_year": map_year,
            "observed_country_or_territory_count": int(gdp_year[COUNTRY].nunique()),
            "missing_gdp_cells_in_observed_year_rows": int(gdp_year[GDP].isna().sum()),
            "nonpositive_gdp_values_in_observed_year_rows": int(gdp_year[GDP].le(0).sum()),
            "countries_or_territories_absent_in_map_year_relative_to_dataset": sorted(set(countries) - set(gdp_year[COUNTRY])),
            "positive_gdp_min_usd": float(positive_gdp.min()) if not positive_gdp.empty else None,
            "positive_gdp_max_usd": float(positive_gdp.max()) if not positive_gdp.empty else None,
            "positive_gdp_max_min_ratio": float(positive_gdp.max() / positive_gdp.min()) if not positive_gdp.empty else None,
            "world_boundary_join_completed": False,
        },
    }


def select_employment(frame: pd.DataFrame, config: dict) -> dict:
    """Validate five countries and preserve unrounded source percentages."""
    validate_schema(frame)
    countries = [country["name"] for country in config["countries"]]
    if len(countries) != 5 or len(set(countries)) != 5:
        raise ValueError("Select exactly five distinct countries.")
    if [sector["source_column"] for sector in config["sectors"]] != SECTORS:
        raise ValueError("Use Agriculture, Industry and Services in the configured order.")
    year = config["employment_year"]
    tolerance = config["sector_sum_tolerance_percentage_points"]
    if not isinstance(year, int) or isinstance(year, bool):
        raise ValueError("The selected year must be an integer.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Sector-sum tolerance must be finite and nonnegative.")
    selected = frame.loc[frame[YEAR].eq(year) & frame[COUNTRY].isin(countries)]
    counts = selected[COUNTRY].value_counts()
    invalid = {country: int(counts.get(country, 0)) for country in countries if counts.get(country, 0) != 1}
    if invalid:
        raise ValueError(f"Each selected country needs exactly one row in {year}: {invalid}")
    if selected[SECTORS].isna().any().any():
        raise ValueError("The selected sector values contain missing data.")
    if ((selected[SECTORS] < 0) | (selected[SECTORS] > 100)).any().any():
        raise ValueError("The selected sector percentages are outside 0-100.")
    if (selected[SECTORS].sum(axis=1) - 100).abs().gt(tolerance).any():
        raise ValueError("The selected sector totals exceed the configured tolerance.")
    wide, long = [], []
    for country in config["countries"]:
        row = selected.loc[selected[COUNTRY].eq(country["name"])].iloc[0]
        record_number = int(row.name) + 1
        record = {
            "country": country["name"], "country_zh": country["label_zh"],
            "iso3": country["iso3"], "year": year,
            "source_data_record_number": record_number,
        }
        for sector in config["sectors"]:
            value = float(row[sector["source_column"]])
            record[sector["name"]] = value
            long.append({
                "country": country["name"], "iso3": country["iso3"], "year": year,
                "sector": sector["name"], "employment_pct": value,
                "source_column": sector["source_column"],
                "source_data_record_number": record_number,
            })
        record["total_pct"] = sum(record[sector["name"]] for sector in config["sectors"])
        wide.append(record)
    return {
        "year": year, "country_order": countries,
        "sector_order": [sector["name"] for sector in config["sectors"]],
        "unit": "percent of total employment, stored on a 0-100 scale",
        "source_csv": config["source_csv"],
        "missing_value_imputation": False, "renormalized": False,
        "wide_records": wide, "long_records": long,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().root.resolve()
    config = json.loads((root / "analysis_config.json").read_text(encoding="utf-8"))
    source = (root / config["source_csv"]).resolve()
    if not source.is_relative_to(root):
        raise ValueError("The input CSV must be inside the project directory.")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    frame = pd.read_csv(source)
    audit = audit_frame(frame, config["gdp_map_year"], config["sector_sum_tolerance_percentage_points"])
    selection = select_employment(frame, config)
    if hashlib.sha256(source.read_bytes()).hexdigest() != before:
        raise RuntimeError("The source changed during analysis.")
    audit["source"] = {"filename": config["source_csv"], "url": config["source_url"], "sha256": before}
    audit["analysis_environment"] = {"pandas": pd.__version__, "numpy": np.__version__}
    selection["source_sha256"] = before
    output_dir = (root / "outputs").resolve()
    if not output_dir.is_relative_to(root):
        raise ValueError("The output directory must stay inside the project directory.")
    output_dir.mkdir(exist_ok=True)
    selection_filename = f"selected_employment_{selection['year']}.json"
    for filename, data in [("data_audit.json", audit), (selection_filename, selection)]:
        (output_dir / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Audited {len(frame)} rows, {frame[COUNTRY].nunique()} countries/territories.")
    print(f"Selected {selection['year']}: {', '.join(selection['country_order'])}.")
    print(f"Validated {len(selection['wide_records'])} country rows and {len(selection['long_records'])} sector values.")
    print(f"Source SHA-256 unchanged: {before}")
    print(f"Outputs: outputs/data_audit.json; outputs/{selection_filename}")


if __name__ == "__main__":
    main()
