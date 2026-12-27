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
    load_manifest,
    workflow_stage,
)
from scripts.build_markdown_helpers import INLINE_CODE_RE
from codes.chapters.ch00.cli_runner import to_jsonable

_SINGLE_EQ_TAG_RE = re.compile(r"^(\d+[a-z]?-\d+[a-z]?)$")


def suites():
    root = ROOT / "codes/chapters"
    paths = sorted(root.glob("ch*/chapter*.py")) + sorted(root.glob("appendix_*/verify_*.py"))
    for path in paths:
        module_name = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        module = import_module(module_name)
        cli = module.CLI if hasattr(module, "CLI") else (getattr(module, "build_cli", None) or module._build_cli)()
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

    paths: list[Path] = [directory / chapter["file"] for chapter in authored_chapters(m)]
    for ex_doc in authored_exercise_docs(m):
        ex_path = exercise_doc_path(ex_doc, english=is_en, root=root)
        if is_en and stage == "zh_rewrite" and not ex_path.is_file():
            continue
        paths.append(ex_path)

    ids, equations = [], set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"(?ms)^~~~.*?^~~~|^\x60\x60\x60.*?^\x60\x60\x60", "", text)
        ids.extend(x.upper() for x in re.findall(r'<a id="(e\d+-\d+)">', text))
        text = INLINE_CODE_RE.sub("", text)
        equations.update(_extract_tags_from_text(text))
    return Counter(ids), equations


def expand_reference(ref):
    match = re.fullmatch(r"Eq\. (\d+[a-z]?)-(\d+)([a-z]?)(?:\.\.(\d+[a-z]?)-(\d+))?", ref)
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


def check(execute=False, *, strict_equations=False):
    manifest = load_manifest()
    zh, tags = book_records(ROOT / "chapters", manifest=manifest, english=False)
    en, en_tags = book_records(ROOT / "chapters_en", manifest=manifest, english=True)
    stage = workflow_stage(manifest)
    if zh != en:
        raise ValueError("Bilingual exercise inventory differs")
    if tags != en_tags and stage != "zh_rewrite":
        raise ValueError("Bilingual exercise or equation inventory differs")
    mapped, cli_keys, failures, equation_warnings = Counter(), set(), [], []
    for module, cli in suites():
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
    parser.add_argument("--run", action="store_true", help="Execute both languages and check whole-suite JSON.")
    parser.add_argument(
        "--strict-equations",
        action="store_true",
        help="Fail if any CLI spec.equations reference lacks a bare \\tag in chapters/ or exercises/.",
    )
    args = parser.parse_args()
    check(args.run, strict_equations=args.strict_equations)
