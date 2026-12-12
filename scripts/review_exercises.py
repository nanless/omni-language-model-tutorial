"""Build a bilingual reading list for exercise review, without running answers.

The source prompt pins the paper input. A CLI command is a companion and may
include additional inputs. --transfer runs independent changes of conditions.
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

from scripts.check_exercise_catalog import suites
from scripts.manifest_utils import authored_chapters

ANCHOR = re.compile(r'<a id="(e\d+-\d+)"></a>')
LABELS = {"paper": "纸笔复算", "run": "可执行复现", "transfer": "参数迁移", "proof": "条件证明"}


def prompts(directory):
    result = {}
    for item in authored_chapters():
        path = directory / item["file"]
        text = path.read_text(encoding="utf-8")
        for match in ANCHOR.finditer(text):
            start = match.end()
            end = re.search(r"(?m)^<details|^<a id=|^#{1,3} ", text[start:])
            block = text[start:start + end.start()] if end else text[start:]
            key = match[1].upper()
            if key in result or not block.strip():
                raise ValueError(f"Duplicate or empty {key} in {path}")
            result[key] = {
                "source": f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, start) + 1}",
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


def exercises():
    zh, en = (prompts(ROOT / directory) for directory in ("chapters", "chapters_en"))
    for module, cli in suites():
        for spec in cli.specs:
            command = f".venv/bin/python -m {module} --exercise {spec.id} --trace"
            for key in spec.textbook_ids or (None,):
                left = zh.pop(key) if key else None
                right = en.pop(key) if key else None
                mode, basis = mode_for(left["prompt"] if left else None, spec.tier)
                yield {
                    "book": key, "cli": spec.id, "mode": mode, "label": LABELS[mode],
                    "basis": basis, "tier": spec.tier, "epistemic": spec.epistemic,
                    "zh": left, "en": right, "shared_cli": len(spec.textbook_ids) > 1,
                    "primary_command": command if key else None,
                    "extension_command": command if not key else None,
                    "try_zh": spec.try_it_zh, "try_en": spec.try_it_en,
                }
    if zh or en:
        raise ValueError(f"Unmapped prompts: {sorted(set(zh) | set(en))}")


def transfer_cases():
    """Analytic controls. Each row gives inputs, observation and external expectation."""
    from codes.chapters.ch01.core.rate_mismatch import dpi_prosody_bottleneck_loss
    from codes.chapters.ch03.core.vq_rvq_fsq import codec_bitrate_bps
    from codes.chapters.ch00.first_omni_lab import run_first_omni_lab

    baseline = run_first_omni_lab(pool=2, quiet=True)
    for pool in (1, 3, 8):
        actual = run_first_omni_lab(pool=pool, quiet=True)
        yield ("00a", f"pool={pool}", "first_group_ms", actual["first_group_ms"], 25 + 10 * (pool - 1))
        yield ("00a", f"pool={pool}", "frame_buf_ms", actual["frame_buf_ms"], baseline["frame_buf_ms"] * pool / 2)
    for p in (.25, .5, .75):
        actual = dpi_prosody_bottleneck_loss(p_irony=p, acoustic_error=0, asr_error=0)
        # The Bayes text-only decoder flips its decision when sarcasm becomes more likely.
        expected_bits = 1 + p * math.log2(p) + (1 - p) * math.log2(1 - p)
        yield ("E01-11", f"p={p}", "bayes_acc_text", actual["bayes_acc_text"], max(p, 1 - p))
        yield ("E01-11", f"p={p}", "I_Y_text_bits", actual["I_Y_text_bits"], expected_bits)
    for vocabulary, bits in ((4096, 12), (4097, math.log2(4097)), (8192, 13)):
        actual = codec_bitrate_bps(25, [vocabulary])
        yield ("E03-11", f"V={vocabulary}", "ideal_bps", actual, 25 * bits)
        yield ("E03-11", f"V={vocabulary}", "fixed_bps", 25 * math.ceil(actual / 25),
               25 * (vocabulary - 1).bit_length())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include bilingual inputs and review provenance.")
    parser.add_argument("--transfer", action="store_true", help="Run independent transfer probes only.")
    parser.add_argument("--id", help="Select a book ID, or a CLI-only key for an extension.")
    args = parser.parse_args()
    if args.transfer:
        cases = [case for case in transfer_cases() if not args.id or case[0] == args.id]
        if not cases:
            parser.error("No dedicated transfer probe for this ID")
        failures = [case for case in cases if not math.isclose(case[3], case[4], abs_tol=1e-10)]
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
