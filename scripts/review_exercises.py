"""Build a bilingual reading list. Run answers only when explicitly requested.

The source prompt pins the paper input. A CLI command is a companion and may
include additional inputs. --verify checks named companion fields against
independent expectations. --transfer runs independent changes of conditions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_exercise_catalog import suites, to_jsonable
from scripts.manifest_utils import (
    authored_chapters,
    authored_exercise_docs,
    exercise_doc_path,
    is_v3_active,
    is_v4_active,
    load_manifest,
    workflow_stage,
)


def _uses_v3_registry(manifest=None) -> bool:
    """Return True when the v3+ dual-namespace exercise registry (v3 or v4) is active."""
    return is_v3_active(manifest) or is_v4_active(manifest)

# Canonical Layer-3 solution anchor (isolated from Layer-1 chapter-end prompt `id="q-eXX-YY"`).
ANCHOR = re.compile(r'<a\s+id="(e\d+[a-z]?-\d+)"></a>')
LABELS = {"paper": "纸笔复算", "run": "可执行复现", "transfer": "参数迁移", "proof": "条件证明"}


def prompts(directory, *, manifest=None, root=ROOT):
    directory = Path(directory)
    m = load_manifest(root) if manifest is None else manifest
    is_en = directory.name == "chapters_en"
    stage = workflow_stage(m)

    paths: list[Path] = []
    for item in authored_chapters(m):
        ch_path = directory / item["file"]
        if is_en and stage == "zh_rewrite" and not ch_path.is_file():
            continue
        paths.append(ch_path)
    for ex_doc in authored_exercise_docs(m):
        ex_path = exercise_doc_path(ex_doc, english=is_en, root=root)
        if is_en and stage == "zh_rewrite" and not ex_path.is_file():
            continue
        paths.append(ex_path)

    result = {}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for match in ANCHOR.finditer(text):
            start = match.end()
            tail = text[start:]
            lead_ws = len(tail) - len(tail.lstrip("\r\n"))
            body_start = start + lead_ws
            first_nl = text.find("\n", body_start)
            first_line = text[body_start:first_nl] if first_nl != -1 else text[body_start:]
            scan_from = (first_nl + 1) if (first_nl != -1 and re.match(r"^#{3,4}\s+", first_line)) else body_start
            end = re.search(r"(?m)^<details|^<a\s+id=|^#{1,3} ", text[scan_from:])
            block = text[body_start:scan_from + end.start()] if end else text[body_start:]
            key = match[1].upper()
            if key in result or not block.strip():
                raise ValueError(f"Duplicate or empty {key} in {path}")
            result[key] = {
                "source": f"{path.relative_to(root)}:{text.count(chr(10), 0, start) + 1}",
                "prompt": block.strip(),
            }
    return result


def mode_for(prompt, tier):
    """Use explicit exercise instructions first, then the registry's teaching tier."""
    if prompt is None:
        return "transfer", "CLI"
    title = prompt.splitlines()[0]
    if re.search(r"定理证明|条件证明|反证|证明下列|请证明", prompt):
        return "proof", "proof"
    if re.search(r"参数迁移|换参|迁移题|变式|系统设计", title):
        return "transfer", "title"
    if re.search(r"纸笔|手算|手推|推导", title):
        return "paper", "title"
    if re.search(r"实验|零 GPU|仿真", title):
        return "run", "title"
    if re.search(r"纸笔|手算|手推|推导", prompt):
        return "paper", "prompt"
    if re.search(r"实验|零 GPU|仿真", prompt):
        return "run", "prompt"
    return {1: "paper", 2: "paper", 3: "run", 4: "transfer"}[tier], "tier"


def _load_exercise_registry_v3(root: Path = ROOT) -> dict:
    reg_path = Path(root) / "schema" / "exercise_registry_v3.json"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing v3 exercise registry: {reg_path}")
    return json.loads(reg_path.read_text(encoding="utf-8"))


def exercises():
    manifest = load_manifest()
    stage = workflow_stage(manifest)
    v3_active = _uses_v3_registry(manifest)
    zh = prompts(ROOT / "chapters", manifest=manifest)
    en = prompts(ROOT / "chapters_en", manifest=manifest)

    if v3_active:
        reg = _load_exercise_registry_v3(ROOT)
        spec_index: dict[str, tuple[str, object, object]] = {}
        for module, cli in suites(include_v3=True):
            for spec in cli.specs:
                if spec.id in spec_index:
                    raise ValueError(f"Duplicate CLI spec {spec.id}")
                spec_index[spec.id] = (module, cli, spec)

        for entry in reg.get("active_exercises") or []:
            key = str(entry["book_id"]).strip().upper()
            cli_id = str(entry["cli_spec_id"]).strip()
            if cli_id not in spec_index:
                raise ValueError(f"Registry active exercise {key} references unknown CLI spec {cli_id}")
            module, _, spec = spec_index[cli_id]
            command = f".venv/bin/python -m {module} --exercise {spec.id} --trace"
            if key not in zh:
                raise ValueError(f"Registry active exercise {key} missing ZH prompt in book")
            left = zh.pop(key)
            right = en.pop(key, None) if stage == "zh_rewrite" else en.pop(key)
            mode, basis = mode_for(left["prompt"], spec.tier)
            case_key = str(entry.get("case_key") or cli_id).strip()
            legacy_keys = [str(k).strip() for k in (entry.get("legacy_case_keys") or []) if str(k).strip()]
            yield {
                "book": key, "cli": spec.id, "mode": mode, "label": LABELS[mode],
                "basis": basis, "tier": spec.tier, "epistemic": spec.epistemic,
                "zh": left, "en": right, "shared_cli": len(legacy_keys) > 1,
                "primary_command": command,
                "extension_command": None,
                "try_zh": spec.try_it_zh, "try_en": spec.try_it_en,
                "case_key": case_key,
                "check_registry": str(entry.get("check_registry") or "legacy").strip(),
                "legacy_case_keys": legacy_keys,
            }

        for entry in reg.get("archived_cli_extensions") or []:
            cli_id = str(entry["cli_spec_id"]).strip()
            if cli_id not in spec_index:
                raise ValueError(f"Registry archived extension references unknown CLI spec {cli_id}")
            module, _, spec = spec_index[cli_id]
            command = f".venv/bin/python -m {module} --exercise {spec.id} --trace"
            mode, basis = mode_for(None, spec.tier)
            case_key = str(entry.get("case_key") or cli_id).strip()
            legacy_keys = [str(k).strip() for k in (entry.get("legacy_case_keys") or []) if str(k).strip()]
            yield {
                "book": None, "cli": spec.id, "mode": mode, "label": LABELS[mode],
                "basis": basis, "tier": spec.tier, "epistemic": spec.epistemic,
                "zh": None, "en": None, "shared_cli": len(legacy_keys) > 1,
                "primary_command": None,
                "extension_command": command,
                "try_zh": spec.try_it_zh, "try_en": spec.try_it_en,
                "case_key": case_key,
                "check_registry": str(entry.get("check_registry") or "legacy").strip(),
                "legacy_case_keys": legacy_keys,
                "archived": True,
            }

        unmapped = set(zh) if stage == "zh_rewrite" else (set(zh) | set(en))
        if unmapped:
            raise ValueError(f"Unmapped prompts: {sorted(unmapped)}")
        return

    for module, cli in suites(include_v3=False):
        for spec in cli.specs:
            command = f".venv/bin/python -m {module} --exercise {spec.id} --trace"
            for key in spec.textbook_ids or (None,):
                left = zh.pop(key) if key else None
                if not key:
                    right = None
                elif stage == "zh_rewrite":
                    right = en.pop(key, None)
                else:
                    right = en.pop(key)
                mode, basis = mode_for(left["prompt"] if left else None, spec.tier)
                yield {
                    "book": key, "cli": spec.id, "mode": mode, "label": LABELS[mode],
                    "basis": basis, "tier": spec.tier, "epistemic": spec.epistemic,
                    "zh": left, "en": right, "shared_cli": len(spec.textbook_ids) > 1,
                    "primary_command": command if key else None,
                    "extension_command": command if not key else None,
                    "try_zh": spec.try_it_zh, "try_en": spec.try_it_en,
                }
    unmapped = set(zh) if stage == "zh_rewrite" else (set(zh) | set(en))
    if unmapped:
        raise ValueError(f"Unmapped prompts: {sorted(unmapped)}")


def verified_exercises(selected=None):
    """Run each selected callback once, including merged Appendix B and v3 registry cases."""
    from scripts.exercise_numeric_checks import CASES, verify_result

    manifest = load_manifest()
    v3_active = _uses_v3_registry(manifest)
    cards = list(exercises())

    if v3_active:
        from scripts.exercise_numeric_checks_v3 import V3_CASES, verify_v3_result

        by_key: dict[str, dict] = {}
        alias_to_key: dict[str, str] = {}
        covered_legacy_cases: set[str] = set()
        covered_v3_cases: set[str] = set()

        active_book_ids = {card["book"] for card in cards if card["book"]}
        for card in cards:
            if card["book"]:
                key = card["book"]
            else:
                key = f"CLI:{card['cli']}" if card["cli"] in active_book_ids else card["cli"]
            if key in by_key:
                raise ValueError(f"Duplicate exercise key in v3 review cards: {key}")
            by_key[key] = card
            alias_to_key[key] = key
            alias_to_key.setdefault(card["cli"], key)
            case_key = str(card.get("case_key") or card["cli"])
            alias_to_key.setdefault(case_key, key)
            reg_kind = card.get("check_registry", "legacy")
            if reg_kind == "v3":
                if case_key not in V3_CASES:
                    raise ValueError(f"Missing v3 numeric check case {case_key} for {key}")
                covered_v3_cases.add(case_key)
            else:
                keys_to_check = list(dict.fromkeys([case_key, *(card.get("legacy_case_keys") or [])]))
                for lk in keys_to_check:
                    if lk not in CASES:
                        raise ValueError(f"Missing legacy numeric check case {lk} for {key}")
                    covered_legacy_cases.add(lk)
                    alias_to_key.setdefault(lk, key)

        missing_legacy = sorted(set(CASES) - covered_legacy_cases)
        missing_v3 = sorted(set(V3_CASES) - covered_v3_cases)
        if missing_legacy or missing_v3:
            raise ValueError(
                f"v3 numeric checkpoint coverage mismatch: missing_legacy={missing_legacy[:10]}, "
                f"missing_v3={missing_v3[:10]}"
            )

        if selected is not None:
            resolved_sel = alias_to_key.get(selected)
            if resolved_sel is None:
                raise ValueError(f"No checkpoint for {selected}")
            needed = {resolved_sel}
        else:
            needed = set(by_key)

        cards_by_cli: dict[str, list[str]] = {}
        for key in needed:
            cards_by_cli.setdefault(by_key[key]["cli"], []).append(key)

        for _, cli in suites(include_v3=True):
            for spec in cli.specs:
                target_keys = cards_by_cli.get(spec.id)
                if not target_keys:
                    continue
                result, _ = cli.run_spec(spec)
                result = to_jsonable(result)
                for key in target_keys:
                    card = by_key[key]
                    reg_kind = card.get("check_registry", "legacy")
                    case_key = str(card.get("case_key") or spec.id)
                    if reg_kind == "v3":
                        ev = verify_v3_result(case_key, result)
                        check_payload = {"basis": ev["basis"], "atol": ev["atol"], "checks": ev["checks"]}
                    else:
                        keys_to_check = list(dict.fromkeys([case_key, *(card.get("legacy_case_keys") or [])]))
                        primary_ev = verify_result(keys_to_check[0], result)
                        merged_checks = list(primary_ev["checks"])
                        for extra_lk in keys_to_check[1:]:
                            extra_ev = verify_result(extra_lk, result)
                            merged_checks.extend(extra_ev["checks"])
                        check_payload = {
                            "basis": primary_ev["basis"],
                            "atol": primary_ev["atol"],
                            "checks": merged_checks,
                        }
                    yield {
                        "id": key, "book": card["book"], "cli": card["cli"],
                        "case_key": case_key, "check_registry": reg_kind,
                        "mode": card["mode"], "shared_cli": card["shared_cli"],
                        "source": (
                            {lang: card[lang]["source"] for lang in ("zh", "en") if card[lang] is not None}
                            if card["book"]
                            else None
                        ),
                        "command": card["primary_command"] or card["extension_command"],
                        **check_payload,
                    }
                    needed.remove(key)
        if needed:
            raise ValueError(f"Unverified exercises: {sorted(needed)}")
        return

    by_key = {card["book"] or card["cli"]: card for card in cards}
    mismatch = set(by_key) ^ set(CASES)
    if mismatch or len(by_key) != len(cards):
        raise ValueError(f"Duplicate exercise or checkpoint set mismatch: {sorted(mismatch)}")
    if selected is not None and selected not in by_key:
        raise ValueError(f"No checkpoint for {selected}")
    needed = {selected} if selected is not None else set(by_key)
    for _, cli in suites(include_v3=False):
        for spec in cli.specs:
            keys = [key for key in spec.textbook_ids or (spec.id,) if key in needed]
            if not keys:
                continue
            result, _ = cli.run_spec(spec)
            result = to_jsonable(result)
            for key in keys:
                card = by_key[key]
                if card["cli"] != spec.id:
                    raise ValueError(f"Exercise {key} mapped to the wrong CLI")
                yield {
                    "id": key, "book": card["book"], "cli": card["cli"],
                    "mode": card["mode"], "shared_cli": card["shared_cli"],
                    "source": (
                        {lang: card[lang]["source"] for lang in ("zh", "en") if card[lang] is not None}
                        if card["book"]
                        else None
                    ),
                    "command": card["primary_command"] or card["extension_command"],
                    **verify_result(key, result),
                }
                needed.remove(key)
    if needed:
        raise ValueError(f"Unverified exercises: {sorted(needed)}")


def transfer_cases(selected=None):
    """Analytic controls. Each row gives inputs, observation and external expectation."""
    from codes.chapters.ch01.core.rate_mismatch import dpi_prosody_bottleneck_loss
    from codes.chapters.ch03.core.vq_rvq_fsq import codec_bitrate_bps
    from codes.chapters.ch00.first_omni_lab import run_first_omni_lab
    from scripts.exercise_transfer_checks import alternate_inputs

    if selected in (None, "00a"):
        for pool in (1, 3, 8):
            actual = run_first_omni_lab(pool=pool, quiet=True)
            yield ("00a", f"pool={pool}", "first_group_ms", actual["first_group_ms"], 25 + 10 * (pool - 1))
            yield ("00a", f"pool={pool}", "frame_buf_ms", actual["frame_buf_ms"], 10 * pool)

    if selected in (None, "E01-11"):
        for p in (.25, .5, .75):
            actual = dpi_prosody_bottleneck_loss(p_irony=p, acoustic_error=0, asr_error=0)
            # The Bayes text-only decoder flips its decision when sarcasm becomes more likely.
            expected_bits = 1 + p * math.log2(p) + (1 - p) * math.log2(1 - p)
            yield ("E01-11", f"p={p}", "bayes_acc_text", actual["bayes_acc_text"], max(p, 1 - p))
            yield ("E01-11", f"p={p}", "I_Y_text_bits", actual["I_Y_text_bits"], expected_bits)

    if selected in (None, "E03-11"):
        for vocabulary, bits in ((4096, 12), (4097, math.log2(4097)), (8192, 13)):
            actual = codec_bitrate_bps(25, [vocabulary])
            yield ("E03-11", f"V={vocabulary}", "ideal_bps", actual, 25 * bits)
            yield ("E03-11", f"V={vocabulary}", "fixed_bps", 25 * math.ceil(actual / 25),
                   25 * (vocabulary - 1).bit_length())

    yield from alternate_inputs(selected)

    if _uses_v3_registry(load_manifest()) or (isinstance(selected, str) and re.fullmatch(r"G\d{2}", selected)):
        from scripts.exercise_transfer_checks_v3 import alternate_inputs_v3
        yield from alternate_inputs_v3(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include bilingual inputs and review provenance.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--transfer", action="store_true", help="Run independent transfer probes only.")
    action.add_argument("--verify", action="store_true", help="Execute named field checks for every book and CLI-only key.")
    parser.add_argument("--id", help="Select a book ID, or a CLI-only key for an extension.")
    args = parser.parse_args()
    if args.verify:
        try:
            rows = list(verified_exercises(args.id))
        except ValueError as error:
            parser.error(str(error))
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(f"{len(rows)} rows, {len({r['cli'] for r in rows})} CLI keys, "
                  f"{sum(len(r['checks']) for r in rows)} field checks")
            print(dict(Counter(row["basis"] for row in rows)))
            if args.id:
                print(json.dumps(rows[0], ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.transfer:
        from scripts.exercise_numeric_checks import matches
        cases = list(transfer_cases(args.id))
        if not cases:
            parser.error("No dedicated transfer probe for this ID")
        failures = [
            case for case in cases
            if not matches(case[3], case[4], case[5] if len(case) >= 6 else 1e-10)
        ]
        print(json.dumps({"cases": cases, "failures": failures}, ensure_ascii=False, indent=2))
        return int(bool(failures))
    cards = [card for card in exercises() if not args.id or args.id == (card["book"] or card["cli"])]
    if not cards:
        parser.error("No matching exercise")
    if args.json:
        print(json.dumps(cards, ensure_ascii=False))
    else:
        print(dict(Counter(c["label"] for c in cards)))
        for card in cards:
            key = card["book"] or "CLI only"
            print(key, card["label"], card["primary_command"] or card["extension_command"], sep="\t")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
