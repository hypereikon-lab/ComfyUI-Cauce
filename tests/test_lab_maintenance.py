import tempfile
import unittest
from pathlib import Path

from lab_maintenance.store import inventory, purge


class TestProjectRetention(unittest.TestCase):
    def test_scope_and_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            project = output / "inside-valdivia"
            project.mkdir(parents=True)
            media = project / "frame.mp4"
            media.write_bytes(b"first")
            adjacent = output / "unrelated.mp4"
            adjacent.write_bytes(b"keep")
            recipe = project / "recipe.json"
            recipe.write_text("{}")
            digest = inventory(output)[2]["snapshot"]
            with self.assertRaises(ValueError):
                purge(output, digest, "")
            media.write_bytes(b"replacement")
            with self.assertRaises(ValueError):
                purge(output, digest, digest)
            report = inventory(output)[2]
            self.assertEqual(report["files"], 1)
            self.assertEqual(report["other_types"], {".json": 1})
            result = purge(output, report["snapshot"], report["snapshot"])
            self.assertIsNone(result["error"])
            self.assertEqual(result["removed"], 1)
            self.assertEqual(inventory(output)[2]["files"], 0)
            self.assertTrue(adjacent.exists() and recipe.exists())
