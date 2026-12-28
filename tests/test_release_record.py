"""Validate a temporary staged bundle and a rollback without changing published files."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.release_record import record, verify


def _sha256_hex(seed: bytes) -> str:
    return hashlib.sha256(seed).hexdigest()


def _build_release_manifest_bundle(
    root: Path,
    *,
    pdf_delivery_mode: str = "release-manifest",
    v3_active: bool = False,
) -> dict:
    """Populate a minimal _pages-like staged directory with dist/PDF_MANIFEST.json and no local PDFs."""
    for rel in ("site/index.html", "site_en/index.html"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"<!doctype html><title>{rel}</title>\n".encode("utf-8"))

    volume_keys = ("vol0_foundations", "vol1_core") if v3_active else ("vol1_core", "vol2_frontiers")
    manifest_data: dict = {
        "pdf_filename_zh": "omni-lm-tutorial.pdf",
        "pdf_filename_en": "omni-lm-tutorial-en.pdf",
        "pdf_delivery_mode": pdf_delivery_mode,
        "v2_architecture": {
            "edition": "2.1",
            "pdf_volumes": {k: {"title_zh": k, "title_en": k} for k in ("vol1_core", "vol2_frontiers")},
        },
        "v3_architecture": {
            "active": v3_active,
            "edition": "3.0",
            "pdf_volumes": {k: {"title_zh": k, "title_en": k} for k in ("vol0_foundations", "vol1_core")},
        },
    }
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "scripts/book_manifest.json").write_text(
        json.dumps(manifest_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    volumes = []
    for lang in ("zh", "en"):
        for idx, vkey in enumerate(volume_keys, start=1):
            suffix = "" if lang == "zh" else "-en"
            fname = f"omni-lm-tutorial{suffix}-vol{idx}.pdf"
            volumes.append({
                "id": f"{lang}-vol{idx}",
                "file": fname,
                "path": f"dist/{fname}",
                "lang": lang,
                "volume": vkey,
                "role": "volume",
                "bytes": 1024 * idx,
                "sha256": _sha256_hex(f"{lang}:{vkey}:{fname}".encode("utf-8")),
                "pages": 120 + idx,
            })

    pdf_manifest = {
        "schema_version": "3.0",
        "mode": pdf_delivery_mode,
        "edition": "3.0.0" if v3_active else "2.1.0-baseline",
        "count": len(volumes),
        "volumes": volumes,
    }
    pdf_manifest_path = root / "dist/PDF_MANIFEST.json"
    pdf_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_manifest_path.write_text(
        json.dumps(pdf_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return pdf_manifest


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

    def test_release_manifest_mode_end_to_end_and_tamper_detection(self):
        """End-to-end create, verify, tamper-detect and recover for pdf_mode='release-manifest' without local PDFs."""
        with TemporaryDirectory() as tmp:
            pages_dir = Path(tmp) / "_pages"
            rec_explicit = Path(tmp) / "record_explicit.json"
            rec_auto = Path(tmp) / "record_auto.json"
            pdf_manifest = _build_release_manifest_bundle(
                pages_dir,
                pdf_delivery_mode="release-manifest",
                v3_active=True,
            )

            # Confirm zero local PDF binaries exist in the staged _pages bundle.
            self.assertEqual(list(pages_dir.rglob("*.pdf")), [])

            revision = "b" * 40
            git_outputs = [revision + "\n", ""]
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs * 2):
                record(pages_dir, rec_explicit, pdf_mode="release-manifest")
                record(pages_dir, rec_auto)  # auto-detected from scripts/book_manifest.json

            manifest_path = pages_dir / "dist/PDF_MANIFEST.json"
            original_manifest_bytes = manifest_path.read_bytes()
            expected_manifest_sha = hashlib.sha256(original_manifest_bytes).hexdigest()

            for rec_path in (rec_explicit, rec_auto):
                meta = json.loads(rec_path.read_text(encoding="utf-8"))
                self.assertEqual(meta["schema"], 1)
                self.assertEqual(meta["revision"], revision)
                self.assertIs(meta["tracked_changes"], False)
                self.assertEqual(meta["pdf_delivery_mode"], "release-manifest")
                self.assertEqual(meta["pdf_manifest_sha256"], expected_manifest_sha)
                self.assertEqual(meta["pdf_manifest"]["count"], len(pdf_manifest["volumes"]))
                self.assertEqual(meta["pdf_manifest"]["sha256"], expected_manifest_sha)
                self.assertEqual(
                    meta["pdf_manifest"]["volumes"],
                    {v["file"]: v["sha256"] for v in pdf_manifest["volumes"]},
                )
                self.assertFalse(any(k.endswith(".pdf") for k in meta["sha256"]))
                verify(pages_dir, rec_path)

            # Tamper 1: mutate one volume sha256 inside _pages/dist/PDF_MANIFEST.json (same byte length).
            tampered = json.loads(original_manifest_bytes.decode("utf-8"))
            orig_sha = tampered["volumes"][0]["sha256"]
            flipped = ("0" if orig_sha[0] != "0" else "1") + orig_sha[1:]
            tampered["volumes"][0]["sha256"] = flipped
            manifest_path.write_text(
                json.dumps(tampered, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, r"dist/PDF_MANIFEST\.json"):
                verify(pages_dir, rec_explicit)

            # Tamper 2: delete _pages/dist/PDF_MANIFEST.json.
            manifest_path.unlink()
            with self.assertRaisesRegex(ValueError, r"dist/PDF_MANIFEST\.json"):
                verify(pages_dir, rec_explicit)

            # Tamper 3: restore manifest file, but forge record's sha256 map while leaving pdf_manifest_sha256 stale.
            manifest_path.write_bytes(original_manifest_bytes)
            verify(pages_dir, rec_explicit)
            forged_rec = Path(tmp) / "record_forged_manifest_sha.json"
            forged_data = json.loads(rec_explicit.read_text(encoding="utf-8"))
            forged_data["pdf_manifest_sha256"] = "0" * 64
            forged_rec.write_text(json.dumps(forged_data, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"dist/PDF_MANIFEST\.json"):
                verify(pages_dir, forged_rec)

            # Tamper 4: inject an unexpected local PDF into _pages/dist/.
            rogue_pdf = pages_dir / "dist/rogue.pdf"
            rogue_pdf.write_bytes(b"%PDF-1.4 rogue")
            with self.assertRaisesRegex(ValueError, r"dist/rogue\.pdf"):
                verify(pages_dir, rec_explicit)
            rogue_pdf.unlink()

            # Recovery: verify passes once bundle matches original immutable state.
            verify(pages_dir, rec_explicit)

    def test_release_manifest_validation_rejects_missing_or_malformed_manifest(self):
        revision = "c" * 40
        git_outputs = [revision + "\n", ""]

        # 1. Missing dist/PDF_MANIFEST.json.
        with TemporaryDirectory() as tmp:
            pages_dir = Path(tmp) / "_pages"
            _build_release_manifest_bundle(pages_dir, pdf_delivery_mode="release-manifest")
            (pages_dir / "dist/PDF_MANIFEST.json").unlink()
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs):
                with self.assertRaisesRegex(ValueError, r"Missing course asset: dist/PDF_MANIFEST\.json"):
                    record(pages_dir, Path(tmp) / "rec.json", pdf_mode="release-manifest")

        # 2. Malformed sha256 inside PDF_MANIFEST.json.
        with TemporaryDirectory() as tmp:
            pages_dir = Path(tmp) / "_pages"
            data = _build_release_manifest_bundle(pages_dir, pdf_delivery_mode="release-manifest")
            data["volumes"][0]["sha256"] = "not-a-valid-sha256"
            (pages_dir / "dist/PDF_MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs):
                with self.assertRaisesRegex(ValueError, "invalid sha256"):
                    record(pages_dir, Path(tmp) / "rec.json", pdf_mode="release-manifest")

        # 3. Declared count mismatch.
        with TemporaryDirectory() as tmp:
            pages_dir = Path(tmp) / "_pages"
            data = _build_release_manifest_bundle(pages_dir, pdf_delivery_mode="release-manifest")
            data["count"] = len(data["volumes"]) + 1
            (pages_dir / "dist/PDF_MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs):
                with self.assertRaisesRegex(ValueError, "count mismatch"):
                    record(pages_dir, Path(tmp) / "rec.json", pdf_mode="release-manifest")

        # 4. Missing expected volume entry required by active architecture.
        with TemporaryDirectory() as tmp:
            pages_dir = Path(tmp) / "_pages"
            data = _build_release_manifest_bundle(pages_dir, pdf_delivery_mode="release-manifest")
            data["volumes"] = data["volumes"][:-1]
            data["count"] = len(data["volumes"])
            (pages_dir / "dist/PDF_MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs):
                with self.assertRaisesRegex(ValueError, "missing expected volume entries"):
                    record(pages_dir, Path(tmp) / "rec.json", pdf_mode="release-manifest")

        # 5. Invalid explicit pdf_mode argument.
        with TemporaryDirectory() as tmp:
            pages_dir = Path(tmp) / "_pages"
            _build_release_manifest_bundle(pages_dir, pdf_delivery_mode="release-manifest")
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs):
                with self.assertRaisesRegex(ValueError, "Invalid pdf_mode"):
                    record(pages_dir, Path(tmp) / "rec.json", pdf_mode="cdn-only")

    def test_local_mode_validates_pdf_manifest_sha256_against_local_pdfs(self):
        with TemporaryDirectory() as tmp:
            pages_dir = Path(tmp) / "_pages"
            pdf_manifest = _build_release_manifest_bundle(pages_dir, pdf_delivery_mode="local")
            # Write matching default compat PDFs and matching volume PDFs.
            for fname in ("omni-lm-tutorial.pdf", "omni-lm-tutorial-en.pdf"):
                (pages_dir / "dist" / fname).write_bytes(fname.encode("utf-8"))
            for vol in pdf_manifest["volumes"]:
                payload = f"pdf-bytes:{vol['file']}".encode("utf-8")
                (pages_dir / "dist" / vol["file"]).write_bytes(payload)
                vol["sha256"] = hashlib.sha256(payload).hexdigest()
            manifest_path = pages_dir / "dist/PDF_MANIFEST.json"
            manifest_path.write_text(json.dumps(pdf_manifest, indent=2) + "\n", encoding="utf-8")

            revision = "d" * 40
            git_outputs = [revision + "\n", ""]
            rec_ok = Path(tmp) / "local_ok.json"
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs):
                record(pages_dir, rec_ok, pdf_mode="local")
            verify(pages_dir, rec_ok)

            # Corrupt one local volume PDF so it disagrees with PDF_MANIFEST.json.
            first_pdf = pages_dir / "dist" / pdf_manifest["volumes"][0]["file"]
            first_pdf.write_bytes(b"corrupted pdf bytes")
            with patch("scripts.release_record.subprocess.check_output", side_effect=git_outputs):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    record(pages_dir, Path(tmp) / "local_bad.json", pdf_mode="local")
