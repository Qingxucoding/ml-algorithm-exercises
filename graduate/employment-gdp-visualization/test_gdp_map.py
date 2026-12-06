"""Verify country mapping, GDP joins, geometry repair and color normalization."""

import hashlib
import json
import unittest

from plot_gdp_map import ROOT, create_map, load_prepared, make_normalization
from prepare_gdp_map import join_gdp, load_boundaries, prepare_gdp, resolve_country

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


class GDPMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.audit, cls.joined = load_prepared(ROOT)
        cls.options = cls.config["gdp_map"]
        cls.aliases = json.loads((ROOT / cls.options["country_aliases"]).read_text(encoding="utf-8"))
        cls.frame = pd.read_csv(ROOT / cls.config["source_csv"])
        cls.selected = prepare_gdp(cls.frame, 1991, cls.aliases)
        cls.world, cls.boundary_info = load_boundaries(ROOT / cls.options["boundary_archive"])

    def test_all_172_source_records_match_without_loss(self):
        joined, matches = join_gdp(self.world, self.selected)
        self.assertEqual(len(self.selected), 172)
        self.assertTrue(matches["matched"].all())
        self.assertEqual(matches["matched"].sum(), 172)
        self.assertEqual(len(joined), 258)
        self.assertEqual(joined["gdp_available"].sum(), 178)
        self.assertEqual((~joined["gdp_available"]).sum(), 80)
        self.assertEqual(self.audit["unmatched_source_names"], [])

    def test_source_values_and_year_are_unchanged(self):
        for _, record in self.selected.iterrows():
            row = self.frame.iloc[record["source_data_record_number"] - 1]
            self.assertEqual(row["Country Name"], record["source_country"])
            self.assertEqual(row["Year"], 1991)
            self.assertEqual(row["GDP (in USD)"], record["gdp_usd"])
        indexed = self.selected.set_index("iso3")["gdp_usd"]
        observed = self.joined.loc[self.joined["gdp_available"]]
        for _, record in observed.iterrows():
            self.assertEqual(record["gdp_usd"], indexed.loc[record["iso3"]])

    def test_aliases_do_not_confuse_related_geographical_entities(self):
        expected = {"Congo, Dem. Rep.": "COD", "Congo, Rep.": "COG", "Korea, Rep.": "KOR",
                    "Hong Kong SAR, China": "HKG", "Macao SAR, China": "MAC", "Turkiye": "TUR"}
        for name, code in expected.items():
            self.assertEqual(resolve_country(name, self.aliases)[0], code)
        self.assertEqual(resolve_country("China", self.aliases)[0], "CHN")
        self.assertEqual(self.audit["explicit_alias_count"], 16)

    def test_aggregate_or_unknown_names_are_not_guessed(self):
        for name in ["World", "European Union", "Unknown Republic"]:
            with self.assertRaisesRegex(ValueError, "Unknown country name"):
                resolve_country(name, self.aliases)

    def test_duplicate_observations_and_alias_collisions_are_rejected(self):
        duplicated = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate country-year"):
            prepare_gdp(duplicated, 1991, self.aliases)
        aliases = dict(self.aliases, China="USA")
        with self.assertRaisesRegex(ValueError, "same ISO3"):
            prepare_gdp(self.frame, 1991, aliases)

    def test_missing_values_and_zero_are_preserved_not_colored(self):
        data = self.frame.copy()
        data.loc[data["Country Name"].eq("China") & data["Year"].eq(1991), "GDP (in USD)"] = 0
        data.loc[data["Country Name"].eq("India") & data["Year"].eq(1991), "GDP (in USD)"] = np.nan
        selected = prepare_gdp(data, 1991, self.aliases).set_index("iso3")
        self.assertEqual(selected.loc["CHN", "gdp_usd"], 0)
        self.assertTrue(pd.isna(selected.loc["IND", "gdp_usd"]))
        self.assertFalse(selected.loc["CHN", "gdp_available"])
        self.assertFalse(selected.loc["IND", "gdp_available"])
        joined, _ = join_gdp(self.world, selected.reset_index())
        self.assertTrue(joined.loc[joined["iso3"].isin(["CHN", "IND"]),
                                   "display_status"].eq("missing_or_nonpositive_source_gdp").all())

    def test_geometry_repair_and_projected_geometries_are_valid(self):
        self.assertTrue(self.world.geometry.is_valid.all())
        self.assertTrue(self.world.to_crs(self.options["projection"]).geometry.is_valid.all())
        repairs = self.boundary_info["geometry_repairs"]
        self.assertEqual(len(repairs), 1)
        self.assertEqual(repairs[0]["boundary_admin"], "Egypt")
        self.assertFalse(repairs[0]["original_archive_modified"])
        archive = ROOT / self.options["boundary_archive"]
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), self.audit["boundary"]["sha256"])

    def test_logarithmic_scale_preserves_order_and_equal_ratios(self):
        norm = make_normalization(self.selected["gdp_usd"], self.options)
        samples = np.array([1e8, 1e9, 1e10, 1e11, 1e12, 1e13])
        np.testing.assert_allclose(norm(samples), np.arange(6) / 5)
        self.assertTrue(np.all(np.diff(norm(samples)) > 0))
        self.assertFalse(norm.clip)

    def test_logarithmic_scale_rejects_invalid_bounds_and_clipping(self):
        with self.assertRaisesRegex(ValueError, "at least one positive"):
            make_normalization([0, -1, np.nan], self.options)
        options = dict(self.options, vmin_usd=0)
        with self.assertRaisesRegex(ValueError, "0 < vmin < vmax"):
            make_normalization([1e9], options)
        with self.assertRaisesRegex(ValueError, "silently clip"):
            make_normalization([1e14], self.options)

    def test_no_record_boundaries_stay_distinct_from_low_gdp(self):
        missing = self.joined.loc[~self.joined["has_source_record"]]
        self.assertTrue(missing["gdp_usd"].isna().all())
        self.assertFalse(missing["gdp_available"].any())
        self.assertFalse(self.joined.loc[self.joined["iso3"].eq("GRL"), "gdp_available"].any())
        self.assertFalse(self.joined.loc[self.joined["iso3"].eq("SSD"), "gdp_available"].any())

    def test_figure_colorbar_gray_legend_and_text_bounds(self):
        fig, ax, norm, colorbar = create_map(self.joined, self.audit, self.options)
        try:
            fig.canvas.draw()
            self.assertEqual(colorbar.cmap.name, "cividis")
            self.assertEqual((norm.vmin, norm.vmax), (1e8, 1e13))
            self.assertEqual([text.get_text() for text in colorbar.ax.get_xticklabels()],
                             ["100M", "1B", "10B", "100B", "1T", "10T"])
            self.assertEqual(fig.legends[0].get_texts()[0].get_text(), "No 1991 GDP data")
            np.testing.assert_allclose(ax.collections[0].get_facecolors()[0],
                                       mcolors.to_rgba(self.options["missing_color"]))
            renderer = fig.canvas.get_renderer()
            texts = [*fig.texts, *colorbar.ax.get_xticklabels(), colorbar.ax.xaxis.label]
            for text in texts:
                box = text.get_window_extent(renderer)
                self.assertGreaterEqual(box.x0, -1)
                self.assertGreaterEqual(box.y0, -1)
                self.assertLessEqual(box.x1, fig.bbox.width + 1)
                self.assertLessEqual(box.y1, fig.bbox.height + 1)
        finally:
            plt.close(fig)

    def test_png_svg_and_no_new_map_pdf(self):
        with Image.open(ROOT / "outputs/gdp_world_1991.png") as image:
            self.assertEqual(image.size, (3600, 2280))
            self.assertAlmostEqual(image.info["dpi"][0], 300, places=1)
        svg = (ROOT / "outputs/gdp_world_1991.svg").read_text(encoding="utf-8")
        self.assertIn("<text", svg)
        self.assertIn("1991", svg)
        self.assertFalse((ROOT / "outputs/gdp_world_1991.pdf").exists())


if __name__ == "__main__":
    unittest.main()
