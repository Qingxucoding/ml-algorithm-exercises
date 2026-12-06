"""Verify employment data, grouped geometry, categorical colors and exports."""

import copy
import tempfile
import unittest
from pathlib import Path

from plot_employment import ROOT, create_figure, export_figure, load_selection

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.selection = load_selection(ROOT)
        cls.options = cls.config["employment_chart"]

    def setUp(self):
        self.fig, self.ax, self.containers = create_figure(self.selection, self.options)

    def tearDown(self):
        plt.close(self.fig)

    def test_fifteen_bars_match_full_precision_source(self):
        self.assertEqual(len(self.ax.patches), 15)
        for sector, bars in zip(self.selection["sector_order"], self.containers, strict=True):
            self.assertEqual(len(bars), 5)
            self.assertEqual([bar.get_height() for bar in bars],
                             [row[sector] for row in self.selection["wide_records"]])

    def test_grouped_bars_have_common_zero_baseline(self):
        self.assertTrue(all(bar.get_y() == 0 for bar in self.ax.patches))
        for index in range(5):
            bars = [group[index] for group in self.containers]
            centers = [bar.get_x() + bar.get_width() / 2 for bar in bars]
            self.assertAlmostEqual(sum(centers) / 3, index)
            self.assertEqual(len(set(centers)), 3)
            for left, right in zip(bars, bars[1:]):
                self.assertLessEqual(left.get_x() + left.get_width(), right.get_x() + 1e-12)

    def test_sector_colors_and_legend_are_consistent(self):
        for sector, bars in zip(self.selection["sector_order"], self.containers, strict=True):
            expected = mcolors.to_rgba(self.options["sector_colors"][sector])
            self.assertTrue(all(bar.get_facecolor() == expected for bar in bars))
        self.assertEqual([text.get_text() for text in self.fig.legends[0].get_texts()],
                         self.selection["sector_order"])

    def test_country_order_and_percentage_scale(self):
        self.assertEqual([text.get_text() for text in self.ax.get_xticklabels()],
                         self.selection["country_order"])
        self.assertEqual(tuple(self.ax.get_ylim()), (0.0, 100.0))
        self.fig.canvas.draw()
        self.assertEqual([text.get_text() for text in self.ax.get_yticklabels()],
                         [f"{value}%" for value in range(0, 101, 20)])

    def test_fifteen_rounded_labels_are_complete(self):
        expected = [f"{row[sector]:.1f}" for sector in self.selection["sector_order"]
                    for row in self.selection["wide_records"]]
        self.assertEqual([text.get_text() for text in self.ax.texts], expected)

    def test_text_is_inside_canvas_and_value_labels_do_not_overlap(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        bounds = self.fig.bbox
        all_texts = [*self.fig.texts, *self.ax.texts, *self.ax.get_xticklabels(),
                     *self.ax.get_yticklabels(), self.ax.xaxis.label, self.ax.yaxis.label]
        for text in all_texts:
            box = text.get_window_extent(renderer)
            self.assertGreaterEqual(box.x0, bounds.x0 - 1)
            self.assertGreaterEqual(box.y0, bounds.y0 - 1)
            self.assertLessEqual(box.x1, bounds.x1 + 1)
            self.assertLessEqual(box.y1, bounds.y1 + 1)
        labels = [text.get_window_extent(renderer) for text in self.ax.texts]
        for index, first in enumerate(labels):
            for second in labels[index + 1:]:
                self.assertFalse(first.overlaps(second))

    def test_invalid_palette_and_truncated_baseline_are_rejected(self):
        options = copy.deepcopy(self.options)
        options["sector_colors"]["Agriculture"] = options["sector_colors"]["Industry"]
        with self.assertRaisesRegex(ValueError, "distinct categorical color"):
            create_figure(self.selection, options)
        options = copy.deepcopy(self.options)
        options["axis_min_pct"] = 10
        with self.assertRaisesRegex(ValueError, "0-100"):
            create_figure(self.selection, options)

    def test_png_svg_and_pdf_exports(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="chart-check-", dir=ROOT / "tmp") as directory:
            paths = export_figure(self.fig, Path(directory), 2020, 300)
            self.assertEqual([path.suffix for path in paths], [".png", ".svg", ".pdf"])
            with Image.open(paths[0]) as image:
                self.assertEqual(image.size, (3450, 1860))
                self.assertAlmostEqual(image.info["dpi"][0], 300, places=1)
                self.assertGreater(np.asarray(image).std(), 10)
            svg = paths[1].read_text(encoding="utf-8")
            self.assertIn("<svg", svg)
            self.assertIn("<text", svg)
            for color in self.options["sector_colors"].values():
                self.assertIn(color.lower(), svg.lower())
            self.assertTrue(paths[2].read_bytes().startswith(b"%PDF-"))


if __name__ == "__main__":
    (ROOT / "tmp").mkdir(exist_ok=True)
    unittest.main()
