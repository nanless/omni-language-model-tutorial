"""Check each registered CLI against the two editions, including merged cards."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from importlib import import_module
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import (
    authored_chapters,
    authored_exercise_docs,
    exercise_doc_path,
    is_v3_or_v4_active,
    is_v4_active,
    load_manifest,
    workflow_stage,
)
from scripts.build_markdown_helpers import INLINE_CODE_RE
from codes.chapters.ch00.cli_runner import to_jsonable

_SINGLE_EQ_TAG_RE = re.compile(r"^(?:(?:\d+[a-z]?|[ABC]|S\d+|H\d+)-\d+[a-z]?)$")
# Layer-3 solution anchor (canonical exercise ID; never matches Layer-1 prompt `id="q-eXX-YY"`).
_SOLUTION_ANCHOR_RE = re.compile(r'<a\s+id="(e\d+[a-z]?-\d+)"')
# Layer-1 chapter-end prompt anchor isolated from Layer-3 solution IDs.
_PROMPT_ANCHOR_RE = re.compile(r'<a\s+id="q-(e\d+[a-z]?-\d+)"')


def suites(include_v3=None):
    root = ROOT / "codes/chapters"
    paths = sorted(root.glob("ch*/chapter*.py")) + sorted(root.glob("appendix_*/verify_*.py"))
    if include_v3 is None:
        include_v3 = is_v3_or_v4_active(load_manifest())
    if include_v3:
        kernels_root = ROOT / "codes/kernels"
        if kernels_root.is_dir():
            paths.extend(sorted(kernels_root.glob("**/chapter*.py")))
            paths.extend(sorted(kernels_root.glob("**/*_exercises.py")))
    for path in paths:
        module_name = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        module = import_module(module_name)
        builder = getattr(module, "build_cli", None) or getattr(module, "_build_cli", None)
        if hasattr(module, "CLI"):
            cli = module.CLI
        elif builder is not None:
            cli = builder()
        else:
            continue
        yield module_name, cli


def _extract_tags_from_text(text: str) -> set[str]:
    """Extract all equation tags (including comma-grouped tags and <details> folded blocks)."""
    found: set[str] = set()
    for raw in re.findall(r"\\tag\{([^}]+)\}", text):
        for part in raw.split(","):
            item = part.strip()
            if _SINGLE_EQ_TAG_RE.fullmatch(item):
                found.add(item)
    return found


def book_records(directory, *, manifest=None, english=None, root=ROOT):
    directory = Path(directory)
    m = load_manifest(root) if manifest is None else manifest
    is_en = (directory.name == "chapters_en") if english is None else bool(english)
    stage = workflow_stage(m)

    chapter_paths: list[Path] = []
    for chapter in authored_chapters(m):
        ch_path = directory / chapter["file"]
        if is_en and stage == "zh_rewrite" and not ch_path.is_file():
            continue
        chapter_paths.append(ch_path)

    exercise_paths: list[Path] = []
    for ex_doc in authored_exercise_docs(m):
        ex_path = exercise_doc_path(ex_doc, english=is_en, root=root)
        if is_en and stage == "zh_rewrite" and not ex_path.is_file():
            continue
        exercise_paths.append(ex_path)

    ids, equations = [], set()
    prompt_ids: list[str] = []
    chapter_solution_ids: set[str] = set()
    exercise_solution_ids: set[str] = set()

    for is_exercise_file, path in [
        *((False, p) for p in chapter_paths),
        *((True, p) for p in exercise_paths),
    ]:
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"(?ms)^~~~.*?^~~~|^\x60\x60\x60.*?^\x60\x60\x60", "", text)
        found_sol = [x.upper() for x in _SOLUTION_ANCHOR_RE.findall(text)]
        ids.extend(found_sol)
        if is_exercise_file:
            exercise_solution_ids.update(found_sol)
        else:
            chapter_solution_ids.update(found_sol)
            prompt_ids.extend(x.upper() for x in _PROMPT_ANCHOR_RE.findall(text))
        text = INLINE_CODE_RE.sub("", text)
        equations.update(_extract_tags_from_text(text))

    # Enforce Layer-1 (`q-eXX-YY`) vs Layer-3 (`eXX-YY`) isolation contract when prompts are present.
    overlap = sorted(chapter_solution_ids & exercise_solution_ids)
    if overlap:
        raise ValueError(
            "Layer-1/Layer-3 anchor collision: chapter files must use id='q-eXX-YY' instead of "
            f"reusing Layer-3 solution anchor id='eXX-YY': {overlap}"
        )
    if prompt_ids:
        prompt_counts = Counter(prompt_ids)
        dup_prompts = sorted(k for k, v in prompt_counts.items() if v > 1)
        if dup_prompts:
            raise ValueError(f"Duplicate Layer-1 prompt anchors (q-eXX-YY): {dup_prompts}")
        id_set = set(ids)
        dangling = sorted(k for k in prompt_counts if k not in id_set)
        if dangling and not (is_en and stage == "zh_rewrite"):
            raise ValueError(
                f"Layer-1 prompt anchors q-eXX-YY missing corresponding Layer-3 eXX-YY solutions: {dangling}"
            )
    return Counter(ids), equations


def expand_reference(ref):
    match = re.fullmatch(
        r"Eq\. ((?:\d+[a-z]?|[ABC]|S\d+|H\d+))-(\d+)([a-z]?)(?:\.\.((?:\d+[a-z]?|[ABC]|S\d+|H\d+))-(\d+))?",
        ref,
    )
    if not match:
        raise ValueError(f"Malformed equation reference {ref}")
    ch, start, sub, ch_end, end = match.groups()
    if sub:
        if ch_end:
            raise ValueError(f"Range expansion not supported for sub-tag reference {ref}")
        return {f"{ch}-{start}{sub}"}
    if ch_end and (ch != ch_end or int(start) > int(end)):
        raise ValueError(f"Inconsistent equation range {ref}")
    return {f"{ch}-{i}" for i in range(int(start), int(end or start) + 1)}


def _load_exercise_registry_v3(root: Path = ROOT) -> dict:
    reg_path = Path(root) / "schema" / "exercise_registry_v3.json"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing v3 exercise registry: {reg_path}")
    return json.loads(reg_path.read_text(encoding="utf-8"))


def check(execute=False, *, strict_equations=False):
    manifest = load_manifest()
    stage = workflow_stage(manifest)
    v3_active = is_v3_or_v4_active(manifest)
    zh, tags = book_records(ROOT / "chapters", manifest=manifest, english=False)
    en, en_tags = book_records(ROOT / "chapters_en", manifest=manifest, english=True)
    if stage != "zh_rewrite":
        if zh != en:
            raise ValueError(
                f"Bilingual exercise inventory differs: zh_only={sorted(zh - en)[:10]}, en_only={sorted(en - zh)[:10]}"
            )
        if tags != en_tags:
            raise ValueError(
                f"Bilingual exercise or equation inventory differs: zh_only={sorted(tags - en_tags)[:10]}, "
                f"en_only={sorted(en_tags - tags)[:10]}"
            )
    mapped, cli_keys, failures, equation_warnings = Counter(), set(), [], []
    specs_by_id: dict[str, tuple[str, object, object]] = {}

    if v3_active:
        reg = _load_exercise_registry_v3(ROOT)
        active_entries = reg.get("active_exercises") or []
        archived_entries = reg.get("archived_cli_extensions") or []
        active_cli_ids: set[str] = set()
        expected_active_books: Counter[str] = Counter()
        registered_cli_modules: dict[str, str] = {}

        for entry in active_entries:
            bid = str(entry.get("book_id") or "").strip().upper()
            cid = str(entry.get("cli_spec_id") or "").strip()
            rmod = str(entry.get("runner_module") or "").strip()
            if not bid or not cid:
                failures.append(f"Malformed active_exercises entry in exercise_registry_v3.json: {entry!r}")
                continue
            expected_active_books[bid] += 1
            active_cli_ids.add(cid)
            if cid in registered_cli_modules:
                failures.append(f"Duplicate cli_spec_id in exercise_registry_v3.json: {cid}")
            registered_cli_modules[cid] = rmod

        for entry in archived_entries:
            cid = str(entry.get("cli_spec_id") or "").strip()
            rmod = str(entry.get("runner_module") or "").strip()
            if not cid:
                failures.append(f"Malformed archived_cli_extensions entry in exercise_registry_v3.json: {entry!r}")
                continue
            if cid in registered_cli_modules:
                failures.append(f"Duplicate cli_spec_id in exercise_registry_v3.json: {cid}")
            registered_cli_modules[cid] = rmod

        for module, cli in suites(include_v3=True):
            for spec in cli.specs:
                if spec.id in cli_keys:
                    raise ValueError(f"Duplicate exercise {spec.id}")
                cli_keys.add(spec.id)
                specs_by_id[spec.id] = (module, cli, spec)
                if spec.id in active_cli_ids:
                    for ref in spec.equations:
                        if ref.startswith("Eq."):
                            try:
                                missing = expand_reference(ref) - tags
                                if missing:
                                    if strict_equations:
                                        failures.append(f"{spec.id}: absent {missing}")
                                    else:
                                        equation_warnings.append(f"{spec.id}: untagged/folded {sorted(missing)}")
                            except ValueError as exc:
                                failures.append(f"{spec.id}: {exc}")
                for alias in spec.aliases:
                    if cli._lookup_lower.get(alias.lower()) is not spec:
                        failures.append(f"{module} {spec.id}: unresolved alias {alias}")
                if execute:
                    for lang in ("zh", "en"):
                        try:
                            result, trace = cli.run_spec(spec, trace=True, lang=lang)
                            json.dumps(to_jsonable(result), allow_nan=False)
                            if not cli.format_card(spec, result, trace=True, lang=lang, captured_trace=trace).strip():
                                raise ValueError("empty card")
                        except Exception as exc:
                            failures.append(f"{module} {spec.id} {lang}: {exc}")
            if execute:
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    cli.run(["--json", "--lang", "en"])
                if list(json.loads(buffer.getvalue())) != [s.id for s in cli.specs]:
                    failures.append(f"{module}: JSON keys differ from registered order")

        for cid, expected_mod in registered_cli_modules.items():
            if cid not in specs_by_id:
                failures.append(f"Registry cli_spec_id {cid} missing from loaded suites (expected {expected_mod})")
            elif expected_mod and specs_by_id[cid][0] != expected_mod:
                failures.append(
                    f"Registry cli_spec_id {cid} module mismatch: loaded {specs_by_id[cid][0]} != {expected_mod}"
                )
        unregistered_specs = sorted(cli_keys - set(registered_cli_modules))
        if unregistered_specs:
            failures.append(f"Unregistered CLI specs missing from exercise_registry_v3.json: {unregistered_specs[:10]}")

        if expected_active_books != zh or any(n != 1 for n in expected_active_books.values()):
            failures.append(
                f"v3 book coverage mismatch vs exercise_registry_v3.json: "
                f"missing_in_registry={sorted((zh - expected_active_books).keys())[:10]}, "
                f"missing_in_book={sorted((expected_active_books - zh).keys())[:10]}"
            )
        if failures:
            raise ValueError("\n".join(failures))
        warn_suffix = f", {len(equation_warnings)} untagged/folded eq refs" if equation_warnings else ""
        arch_tag = "v4 active" if is_v4_active(manifest) else "v3 active"
        print(
            f"{len(zh)} textbook IDs ({arch_tag}), {len(cli_keys)} CLI keys "
            f"({len(active_entries)} active + {len(archived_entries)} archived), {len(tags)} equations"
            + (f", {len(cli_keys) * 2} trace callbacks" if execute else "")
            + warn_suffix
        )
        return

    for module, cli in suites(include_v3=False):
        for spec in cli.specs:
            if spec.id in cli_keys:
                raise ValueError(f"Duplicate exercise {spec.id}")
            cli_keys.add(spec.id)
            mapped.update(spec.textbook_ids)
            for ref in spec.equations:
                if ref.startswith("Eq."):
                    try:
                        missing = expand_reference(ref) - tags
                        if missing:
                            if strict_equations:
                                failures.append(f"{spec.id}: absent {missing}")
                            else:
                                equation_warnings.append(f"{spec.id}: untagged/folded {sorted(missing)}")
                    except ValueError as exc:
                        failures.append(f"{spec.id}: {exc}")
            for alias in spec.aliases:
                if cli._lookup_lower.get(alias.lower()) is not spec:
                    failures.append(f"{module} {spec.id}: unresolved alias {alias}")
            if execute:
                for lang in ("zh", "en"):
                    try:
                        result, trace = cli.run_spec(spec, trace=True, lang=lang)
                        json.dumps(to_jsonable(result), allow_nan=False)
                        if not cli.format_card(spec, result, trace=True, lang=lang, captured_trace=trace).strip():
                            raise ValueError("empty card")
                    except Exception as exc:
                        failures.append(f"{module} {spec.id} {lang}: {exc}")
        if execute:
            # Exercise parser, ordering and strict JSON serialization in one process.
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                cli.run(["--json", "--lang", "en"])
            if list(json.loads(buffer.getvalue())) != [s.id for s in cli.specs]:
                failures.append(f"{module}: JSON keys differ from registered order")
    if mapped != zh or any(n != 1 for n in mapped.values()):
        failures.append(f"Book coverage mismatch: missing={zh - mapped}, extra={mapped - zh}")
    if failures:
        raise ValueError("\n".join(failures))
    warn_suffix = f", {len(equation_warnings)} untagged/folded eq refs" if equation_warnings else ""
    print(f"{len(zh)} textbook IDs, {len(cli_keys)} CLI keys, {len(tags)} equations"
          + (f", {len(cli_keys) * 2} trace callbacks" if execute else "")
          + warn_suffix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run catalog inventory validation (default mode).")
    parser.add_argument("--run", action="store_true", help="Execute both languages and check whole-suite JSON.")
    parser.add_argument(
        "--strict-equations",
        action="store_true",
        help="Fail if any CLI spec.equations reference lacks a bare \\tag in chapters/ or exercises/.",
    )
    args = parser.parse_args()
    check(args.run, strict_equations=args.strict_equations)
