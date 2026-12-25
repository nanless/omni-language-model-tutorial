"""Prepare offline blinded folders or analyse one fixed deterministic contrast comparison.

Each listener receives two opposite presentations plus an unscored identical
control. Only listeners with both scored presentations enter the estimate.
There is no playback, recording, upload or automatic collection of ratings.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import secrets
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads, validate_parent_chain
from scripts.audit_audio_inventory import verify

# Author-selected, same-source interventions. Sharing a gain alone would not
# make arbitrary tracks comparable. The recorded excerpts are never pooled.
PAIRS = {
    "rvq": ("ch03_rvq_q1_50bps.wav", "ch03_rvq_q4_200bps.wav"),
    "plc": ("ch12_loss5_zerofill.wav", "ch12_loss5_linear_plc.wav"),
    "tone": ("ch19_mandarin_4tones_collapsed.wav", "ch19_mandarin_4tones_clean.wav"),
}
CONTROL = ("ch02_vowel_clean.wav", "ch02_stft_cola_recon.wav")
FIELDS = ("ticket", "trial", "status", "second_minus_first")
MISSING = ("skipped", "unclear", "device_error", "withdrawn")
BOOTSTRAPS = 10_000


def _stimuli(contrast):
    selected = {}
    for pair in (PAIRS[contrast], CONTROL):
        directory = ROOT / "codes/chapters" / pair[0][:4] / "audio"
        manifest = strict_json_loads((directory / "MANIFEST.json").read_bytes())
        entries = {item["filename"]: item for item in manifest["files"]}
        a, b = (verify((directory / name).read_bytes(), entries[name], manifest, False) for name in pair)
        if (a["kind"] != "synthetic" or b["kind"] != "synthetic"
                or any(a[k] != b[k] for k in ("group", "export_gain", "rate", "channels", "frames"))
                or (a["pcm_sha256"] == b["pcm_sha256"]) != (pair == CONTROL)):
            raise ValueError("Pair condition or identity-control mismatch")
        for name, row in zip(pair, (a, b)):
            selected[name] = {"path": (directory / name).relative_to(ROOT).as_posix(),
                              "sha256": row["sha256"], "group": row["group"], "export_gain": row["export_gain"]}
    return selected


def _schedule(contrast, listeners, seed, mode, panel):
    if (contrast not in PAIRS or mode not in ("rehearsal", "panel")
            or type(listeners) is not int or listeners < 1 or type(seed) is not int or seed < 0):
        raise ValueError("Invalid panel settings")
    rng = random.Random(seed)
    orders = []
    # First exposure is balanced across listeners, even if the control comes first.
    first = rng.randrange(2)
    signs = [(first+i) % 2 for i in range(listeners)]
    rng.shuffle(signs)
    for i, swap in enumerate(signs):
        ticket = sha256(f"{panel}/{mode}/{contrast}/{seed}/{i}".encode()).hexdigest()[:24]
        pair = list(PAIRS[contrast])
        if swap:
            pair.reverse()
        trials = [pair, pair[::-1]]
        trials.insert(rng.randrange(3), list(CONTROL))
        orders.append({"ticket": ticket, "trials": trials})
    return {"version": 1, "panel": panel, "mode": mode, "contrast": contrast, "seed": seed,
            "listeners": listeners, "stimuli": _stimuli(contrast), "assignments": orders}


def prepare(folder: Path, contrast: str, listeners: int, seed: int, mode: str) -> dict:
    """Create a new private directory. Give each participant only their own folder."""
    folder = validate_parent_chain(folder)
    plan = _schedule(contrast, listeners, seed, mode, secrets.token_hex(16))
    folder.mkdir(mode=0o700)
    for assignment in plan["assignments"]:
        ticket = assignment["ticket"]
        private = folder / ticket
        private.mkdir()
        with (private / "ratings.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for trial, pair in enumerate(assignment["trials"], 1):
                writer.writerow([ticket, trial, "", ""])
                for side, name in enumerate(pair, 1):
                    info = plan["stimuli"][name]
                    data = (ROOT / info["path"]).read_bytes()
                    if sha256(data).hexdigest() != info["sha256"]:
                        raise ValueError(f"Source changed: {name}")
                    (private / f"{trial}-{side}.wav").write_bytes(data)
    (folder / "key.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def _ratings(folder, assignment):
    private = folder / assignment["ticket"]
    with validate_parent_chain(private / "ratings.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows or rows[0] != list(FIELDS) or len(rows) != 4:
        raise ValueError("Expected one form with three rows")
    for trial, row in enumerate(rows[1:], 1):
        if len(row) != 4 or row[:2] != [assignment["ticket"], str(trial)]:
            raise ValueError("Check participant, order and duplicate rows")
        status, score = row[2:]
        if status == "rated" and score in {str(i) for i in range(-3, 4)}:
            yield status, int(score)
        elif status in MISSING and not score:
            yield status, None
        else:
            raise ValueError("Set rated with an integer -3..3 or an explicit missing status without a score")


def _interval(values, seed):
    """Percentile bootstrap over *listeners*, retaining both orders as a unit."""
    n = len(values)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAPS)
    for start in range(0, BOOTSTRAPS, 100):
        means[start:start+100] = rng.choice(values, size=(100, n)).mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def analyze(folder: Path, *, consent_confirmed=False) -> dict:
    """Report one prespecified panel. Staff confirmation is not proof of consent."""
    folder = validate_parent_chain(folder)
    plan = strict_json_loads(validate_parent_chain(folder / "key.json").read_bytes())
    if plan["mode"] == "panel" and consent_confirmed is not True:
        raise ValueError("Confirm prior consent and removal of withdrawn scores before analysis")
    if plan["listeners"] != len(plan["assignments"]):
        raise ValueError("Panel size mismatch")
    expected = _schedule(plan["contrast"], plan["listeners"], plan["seed"], plan["mode"], plan["panel"])
    if plan != expected:
        raise ValueError("Plan changed or audio inventory stale")
    tickets = {a["ticket"] for a in plan["assignments"]}
    if {p.name for p in folder.iterdir()} != tickets | {"key.json"}:
        raise ValueError("Panel membership mismatch")
    target, controls, completed = Counter(), Counter(), []
    for assignment in plan["assignments"]:
        scores = []
        ratings = list(_ratings(folder, assignment))
        if sum(status == "withdrawn" for status, _ in ratings) not in (0, len(ratings)):
            raise ValueError("Remove every rating for a withdrawn participant")
        private = folder / assignment["ticket"]
        for trial, ((status, score), pair) in enumerate(zip(
                ratings, assignment["trials"], strict=True), 1):
            for side, name in enumerate(pair, 1):
                data = validate_parent_chain(private / f"{trial}-{side}.wav").read_bytes()
                if sha256(data).hexdigest() != plan["stimuli"][name]["sha256"]:
                    raise ValueError(f"Stimulus mismatch in trial {trial}")
            if pair == list(CONTROL):
                controls[status if score is None else ("tie" if score == 0 else "non_tie")] += 1
                continue
            target[status] += 1
            if score is not None:
                scores.append(score if pair[1] == PAIRS[plan["contrast"]][1] else -score)
        if len(scores) == 2:
            completed.append(sum(scores) / 2)
    n = len(completed)
    return {"panel": plan["panel"], "mode": plan["mode"], "contrast": plan["contrast"],
            "baseline_candidate": PAIRS[plan["contrast"]], "seed": plan["seed"],
            "planned_listeners": plan["listeners"], "complete_listeners": n,
            "coverage": n / plan["listeners"], "withdrawn": controls["withdrawn"],
            "comparison_trials": dict(target),
            "identical_control": dict(controls),
            "candidate_minus_baseline": sum(completed) / n if n else None,
            "bootstrap_draws": BOOTSTRAPS if n >= 2 else 0, "ci95": _interval(completed, plan["seed"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("prepare", help="Create private key and anonymous participant folders")
    make.add_argument("folder", type=Path)
    make.add_argument("--mode", choices=("panel", "rehearsal"), required=True)
    make.add_argument("--contrast", choices=PAIRS, required=True)
    make.add_argument("--listeners", type=int, required=True)
    make.add_argument("--seed", type=int, required=True)
    read = commands.add_parser("analyze", help="Read only completed sheets with explicit missing reasons")
    read.add_argument("folder", type=Path)
    read.add_argument("--consent-confirmed", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            plan = prepare(args.folder, args.contrast, args.listeners, args.seed, args.mode)
            result = {"mode": plan["mode"], "prepared_folders": plan["listeners"], "ratings": "uncollected"}
        else:
            result = analyze(args.folder, consent_confirmed=args.consent_confirmed)
    except (ValueError, TypeError, KeyError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
