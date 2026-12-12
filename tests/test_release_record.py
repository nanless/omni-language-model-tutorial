"""Validate a temporary staged bundle and a rollback without changing published files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from scripts.release_record import record, verify


class ReleaseRecordTests(unittest.TestCase):
    def test_missing_changed_extra_and_recovered(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "candidate"
            dest = root.parent / "verified.json"
            paths = ["site/index.html", "site_en/index.html", "dist/a.pdf", "dist/b.pdf"]
            for name in paths:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(name.encode())
            (root / "scripts").mkdir()
            (root / "scripts/book_manifest.json").write_text(json.dumps({
                "pdf_filename_zh": "a.pdf", "pdf_filename_en": "b.pdf"
            }), encoding="utf-8")
            # A source ZIP has no Git metadata. Exercise the real file inventory
            # with a fixed revision and a simulated tracked change.
            revision = "a" * 40
            git_outputs = [revision + "\n", " M site/index.html\n"]
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs * 2):
                record(root, dest)
                with self.assertRaises(FileExistsError):
                    record(root, dest)
            metadata = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(metadata["revision"], revision)
            self.assertIs(metadata["tracked_changes"], True)
            verify(root, dest)
            with self.assertRaises(ValueError):
                record(root, root / "recursive.json")
            pdf = root / "dist/b.pdf"
            backup = pdf.read_bytes()
            pdf.unlink()
            with self.assertRaisesRegex(ValueError, "dist/b.pdf"):
                verify(root, dest)
            pdf.write_bytes(b"wrong edition")
            with self.assertRaisesRegex(ValueError, "dist/b.pdf"):
                verify(root, dest)
            pdf.write_bytes(backup)
            unexpected = root / "private.tmp"
            unexpected.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "private.tmp"):
                verify(root, dest)
            unexpected.unlink()
            verify(root, dest)
