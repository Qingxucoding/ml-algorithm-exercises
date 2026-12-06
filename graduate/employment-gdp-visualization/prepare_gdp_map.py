"""Join 1991 GDP to a recorded Natural Earth boundary archive without imputation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pycountry
from shapely import make_valid
from shapely.validation import explain_validity

from audit_data import COUNTRY, GDP, YEAR, validate_schema

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_country(name: str, aliases: dict) -> tuple[str, str]:
    if name in aliases:
        code = aliases[name]
        if pycountry.countries.get(alpha_3=code) is None:
            raise ValueError(f"Invalid ISO3 alias: {name} -> {code}")
        return code, "explicit_alias"
    try:
        return pycountry.countries.lookup(name).alpha_3, "exact_pycountry_lookup"
    except LookupError as error:
        raise ValueError(f"Unknown country name; add a reviewed alias: {name}") from error


def prepare_gdp(frame: pd.DataFrame, year: int, aliases: dict) -> pd.DataFrame:
    validate_schema(frame)
    selected = frame.loc[frame[YEAR].eq(year), [COUNTRY, YEAR, GDP]].copy()
    if selected.empty:
        raise ValueError(f"No source observations exist for {year}.")
    if selected[COUNTRY].duplicated().any():
        raise ValueError("Duplicate country-year observations cannot be silently aggregated.")
    resolved = [resolve_country(name, aliases) for name in selected[COUNTRY]]
    selected["iso3"] = [result[0] for result in resolved]
    selected["mapping_method"] = [result[1] for result in resolved]
    if selected["iso3"].duplicated().any():
        raise ValueError("Different source names map to the same ISO3 code.")
    selected["source_data_record_number"] = selected.index + 1
    selected = selected.rename(columns={COUNTRY: "source_country", YEAR: "year", GDP: "gdp_usd"})
    selected["gdp_available"] = selected["gdp_usd"].notna() & selected["gdp_usd"].gt(0)
    return selected.reset_index(drop=True)


def load_boundaries(path: Path) -> tuple[gpd.GeoDataFrame, dict]:
    with zipfile.ZipFile(path) as archive:
        version_paths = [name for name in archive.namelist() if name.endswith(".VERSION.txt")]
        if len(version_paths) != 1:
            raise ValueError("The archive must provide one Natural Earth version file.")
        version = archive.read(version_paths[0]).decode("utf-8").strip()
    world = gpd.read_file(path)
    required = {"ADMIN", "NAME_EN", "ISO_A3_EH", "ISO_A3", "WB_A3", "ADM0_A3", "geometry"}
    if not required.issubset(world.columns) or world.crs is None:
        raise ValueError("Required boundary fields or coordinate system are missing.")
    if world.geometry.isna().any() or world.geometry.is_empty.any():
        raise ValueError("Boundary geometries must be present and nonempty.")
    repairs = []
    for index in world.index[~world.geometry.is_valid]:
        original = world.at[index, "geometry"]
        repaired = make_valid(original)
        if repaired.is_empty or not repaired.is_valid or repaired.geom_type not in ["Polygon", "MultiPolygon"]:
            raise ValueError("Geometry repair needs manual inspection before plotting.")
        repairs.append({
            "boundary_admin": world.at[index, "ADMIN"], "reason": explain_validity(original),
            "method": "shapely.make_valid", "before_type": original.geom_type,
            "after_type": repaired.geom_type,
            "absolute_area_change_degree_squared": abs(repaired.area - original.area),
            "original_archive_modified": False,
        })
        world.at[index, "geometry"] = repaired
    valid_iso = {country.alpha_3 for country in pycountry.countries}
    codes, methods = [], []
    for _, row in world.iterrows():
        choice = next(((row[field], field) for field in ["ISO_A3_EH", "ISO_A3", "WB_A3", "ADM0_A3"]
                       if row[field] in valid_iso), (None, "no_recognized_iso3"))
        codes.append(choice[0])
        methods.append(choice[1])
    world["iso3"] = codes
    world["boundary_code_field"] = methods
    world["boundary_feature_id"] = np.arange(len(world))
    world = world.rename(columns={"ADMIN": "boundary_admin", "NAME_EN": "boundary_name"})
    world = world[["boundary_feature_id", "boundary_admin", "boundary_name", "iso3", "boundary_code_field", "geometry"]]
    return world, {"version": version, "sha256": sha256(path), "feature_count": len(world),
                   "crs": str(world.crs), "geometry_repairs": repairs}


def join_gdp(world: gpd.GeoDataFrame, selected: pd.DataFrame) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    joined = world.merge(selected, on="iso3", how="left", validate="many_to_one")
    joined["gdp_available"] = joined["gdp_available"].eq(True)
    joined["has_source_record"] = joined["source_country"].notna()
    joined["display_status"] = np.select(
        [joined["gdp_available"], joined["has_source_record"]],
        ["observed_positive_gdp", "missing_or_nonpositive_source_gdp"],
        default="no_source_record",
    )
    counts = world.groupby("iso3").size()
    names = world.groupby("iso3")["boundary_name"].agg(lambda values: "; ".join(values))
    match_report = selected.copy()
    match_report["matched_boundary_features"] = match_report["iso3"].map(counts).fillna(0).astype(int)
    match_report["matched_boundary_names"] = match_report["iso3"].map(names)
    match_report["matched"] = match_report["matched_boundary_features"].gt(0)
    return joined, match_report


def main() -> None:
    root = ROOT
    config = json.loads((root / "analysis_config.json").read_text(encoding="utf-8"))
    source = root / config["source_csv"]
    options = config["gdp_map"]
    archive_path = root / options["boundary_archive"]
    metadata_path = root / options["boundary_metadata"]
    aliases = json.loads((root / options["country_aliases"]).read_text(encoding="utf-8"))
    source_hash = sha256(source)
    audited = json.loads((root / "outputs/data_audit.json").read_text(encoding="utf-8"))
    if source_hash != audited["source"]["sha256"]:
        raise ValueError("Source changed since the audit; rerun audit_data.py.")
    frame = pd.read_csv(source)
    selected = prepare_gdp(frame, config["gdp_map_year"], aliases)
    world, boundary_info = load_boundaries(archive_path)
    recorded_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if any(recorded_metadata[key] != boundary_info[key] for key in ["version", "sha256"]):
        raise ValueError("Boundary archive does not match the recorded version and hash.")
    joined, matches = join_gdp(world, selected)
    positive = selected.loc[selected["gdp_available"], "gdp_usd"]
    if positive.empty:
        raise ValueError("No positive GDP values exist for logarithmic normalization.")
    minimum = selected.loc[selected["gdp_available"]].sort_values("gdp_usd").iloc[0]
    maximum = selected.loc[selected["gdp_available"]].sort_values("gdp_usd").iloc[-1]
    missing_shapes = joined.loc[~joined["gdp_available"]]
    report = {
        "year": config["gdp_map_year"], "source_sha256": source_hash,
        "boundary": {**recorded_metadata, **boundary_info},
        "source_observation_count": len(selected),
        "explicit_alias_count": int(selected["mapping_method"].eq("explicit_alias").sum()),
        "exact_lookup_count": int(selected["mapping_method"].eq("exact_pycountry_lookup").sum()),
        "matched_source_count": int(matches["matched"].sum()),
        "unmatched_source_names": matches.loc[~matches["matched"], "source_country"].tolist(),
        "colored_boundary_feature_count": int(joined["gdp_available"].sum()),
        "no_data_boundary_feature_count": len(missing_shapes),
        "no_data_boundary_names": missing_shapes["boundary_name"].tolist(),
        "boundaries_without_source_record": int((~joined["has_source_record"]).sum()),
        "source_missing_gdp_count": int(selected["gdp_usd"].isna().sum()),
        "source_nonpositive_gdp_count": int(selected["gdp_usd"].le(0).sum()),
        "aggregate_rows_removed": 0,
        "aggregate_check": "All source names resolve to reviewed country/territory ISO3 codes; no aggregate labels detected.",
        "minimum_gdp": {"country": minimum["source_country"], "usd": float(minimum["gdp_usd"])},
        "maximum_gdp": {"country": maximum["source_country"], "usd": float(maximum["gdp_usd"])},
        "gdp_quantiles_usd": {str(q): float(positive.quantile(q)) for q in [0, 0.25, 0.5, 0.75, 0.9, 1]},
        "max_min_ratio": float(positive.max() / positive.min()),
        "filled_missing_values": False, "historical_boundaries_reconstructed": False,
        "multiple_boundary_features_per_source": matches.loc[matches["matched_boundary_features"].gt(1),
                                                              ["source_country", "iso3", "matched_boundary_features"]].to_dict("records"),
    }
    outputs = root / "outputs"
    outputs.mkdir(exist_ok=True)
    for name, data in [("gdp_join_audit.json", report),
                       ("gdp_1991_country_matches.json", json.loads(matches.to_json(orient="records", force_ascii=False, double_precision=15))),
                       ("gdp_1991_unmatched.json", json.loads(matches.loc[~matches["matched"]].to_json(orient="records", force_ascii=False, double_precision=15))),
                       ("gdp_1991_no_data_boundaries.json", json.loads(missing_shapes.drop(columns="geometry").to_json(orient="records", force_ascii=False, double_precision=15)))]:
        (outputs / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not matches["matched"].all():
        raise ValueError("Unmatched GDP observations found; inspect outputs/gdp_1991_unmatched.json.")
    if sha256(source) != source_hash:
        raise ValueError("The source changed during preparation.")
    joined.to_file(outputs / "gdp_1991_joined.geojson", driver="GeoJSON")
    report["joined_geojson_sha256"] = sha256(outputs / "gdp_1991_joined.geojson")
    report["mapping_aliases_sha256"] = sha256(root / options["country_aliases"])
    (outputs / "gdp_join_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Matched {int(matches['matched'].sum())}/{len(selected)} source records.")
    print(f"Boundary features: {len(world)}; colored: {int(joined['gdp_available'].sum())}; no data: {len(missing_shapes)}.")
    print(f"Natural Earth version {boundary_info['version']}; source unchanged.")


if __name__ == "__main__":
    main()
