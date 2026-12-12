import json
from pathlib import Path
import unittest

from remote import ROOT


class CatalogTest(unittest.TestCase):
    def test_catalog(self):
        rows = json.loads((ROOT/"library/catalog.json").read_text(encoding="utf8"))
        sources = json.loads((ROOT/"library/sources.json").read_text(encoding="utf8"))
        self.assertEqual({row[0] for row in rows}, {s["key"] for s in sources})
        self.assertEqual(len(set((row[0], row[3]) for row in rows)), len(rows))
        self.assertEqual(sum(row[3].endswith(".ipynb") for row in rows), 24)
        for kind in ("正文", "解答", "习题", "测验", "参考"):
            self.assertEqual(sum(row[1] == kind for row in rows), 39)
        self.assertEqual({i for row in rows for i in row[4]}, set(range(70)))
        self.assertEqual(len(rows), 1144)
        for key in ("flakda", "nvkda"):
            self.assertTrue(any(row[0] == key and 66 in row[4] for row in rows))
        for _, _, _, path, _ in rows:
            self.assertNotIn("..", Path(path).parts)
            self.assertFalse(Path(path).is_absolute())

    def test_transcript(self):
        log = (ROOT/"docs/gpu-run.txt").read_text(encoding="utf8")
        names = sorted(p.name for p in (ROOT/"lessons").rglob("*.py"))
        parts = log.split(">>> ")[1:]
        self.assertEqual(names, [part.splitlines()[0] for part in parts])
        for part in parts:
            self.assertNotIn("Traceback (most recent call last)", part)
            self.assertIn("\nPASS  ", part)
