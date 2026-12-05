"""Regression checks for old-stylesheet reuse after a site update."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from version_assets import asset_version, version_asset_urls


class AssetVersionsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.index = self.directory / "index.html"
        self.index.write_text('<link href="styles.css"><script src="site.js" defer></script>', encoding="utf-8")
        (self.directory / "styles.css").write_text(".code-credit{color:teal}", encoding="utf-8")
        (self.directory / "site.js").write_text('"use strict";', encoding="utf-8")

    def test_versions_match_content_and_repeat_without_changes(self):
        self.assertTrue(version_asset_urls(self.directory))
        html = self.index.read_text(encoding="utf-8")
        for asset in ("styles.css", "site.js"):
            self.assertIn(f'{asset}?v={asset_version(self.directory / asset)}"', html)
        self.assertFalse(version_asset_urls(self.directory))

    def test_css_change_updates_its_url_without_changing_script_url(self):
        version_asset_urls(self.directory)
        original = self.index.read_text(encoding="utf-8")
        (self.directory / "styles.css").write_text(".code-credit{color:navy}", encoding="utf-8")
        self.assertTrue(version_asset_urls(self.directory))
        updated = self.index.read_text(encoding="utf-8")
        self.assertNotEqual(original, updated)
        self.assertEqual(original.split('<script')[1], updated.split('<script')[1])

    def test_check_does_not_modify_the_page(self):
        original = self.index.read_bytes()
        self.assertTrue(version_asset_urls(self.directory, write=False))
        self.assertEqual(self.index.read_bytes(), original)

    def test_missing_asset_reference_fails_without_writing(self):
        self.index.write_text('<link href="styles.css">', encoding="utf-8")
        original = self.index.read_bytes()
        with self.assertRaises(ValueError):
            version_asset_urls(self.directory)
        self.assertEqual(self.index.read_bytes(), original)

    def test_nested_figure_pages_get_the_same_current_versions(self):
        folder = self.directory / "figures"
        folder.mkdir()
        page = folder / "figure-1-1.html"
        page.write_text('<link href="../styles.css"><script src="../site.js" defer></script>', encoding="utf-8")
        self.assertTrue(version_asset_urls(self.directory))
        for asset in ("styles.css", "site.js"):
            self.assertIn(f'../{asset}?v={asset_version(self.directory / asset)}"', page.read_text(encoding="utf-8"))
        self.assertFalse(version_asset_urls(self.directory))

    def test_invalid_nested_page_does_not_partially_update_the_homepage(self):
        folder = self.directory / "figures"
        folder.mkdir()
        (folder / "broken.html").write_text('<link href="../styles.css">', encoding="utf-8")
        original = self.index.read_bytes()
        with self.assertRaises(ValueError):
            version_asset_urls(self.directory)
        self.assertEqual(self.index.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
