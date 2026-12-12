"""List observed exercise callbacks, implementation files and registered labels.

Run this script as a standalone process. It monitors only local Python calls in
the current interpreter. Observed calls are evidence for the chosen parameters,
not coverage of other branches, hardware or external frameworks.
"""
import argparse
import csv
from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_exercise_catalog import suites


def observe(cli, spec):
    """Collect distinct non-library call sites without replacing student functions."""
    monitoring = sys.monitoring
    slot = next((i for i in range(5, -1, -1) if monitoring.get_tool(i) is None), None)
    if slot is None:
        raise RuntimeError("Run in a clean Python process with a free monitoring slot")
    seen = set()

    def record(code, offset):
        seen.add(code)
        return monitoring.DISABLE

    event = monitoring.events.PY_START
    monitoring.use_tool_id(slot, "exercise-sources")
    try:
        monitoring.register_callback(slot, event, record)
        monitoring.set_events(slot, event)
        monitoring.restart_events()
        cli.run_spec(spec)
    finally:
        monitoring.set_events(slot, 0)
        monitoring.register_callback(slot, event, None)
        monitoring.free_tool_id(slot)
    sites = set()
    for code in seen:
        if code.co_name.startswith("<"):
            continue
        path = Path(code.co_filename)
        if not path.is_relative_to(ROOT / "codes/chapters") or path.name in ("cli_runner.py", "io_contracts.py"):
            continue
        sites.add(f"{path.relative_to(ROOT).as_posix()}:{code.co_firstlineno} {code.co_qualname}")
    return sorted(sites)


def records():
    for name, cli in suites():
        module = import_module(name)
        caches = [fn for key, fn in vars(module).items()
                  if key.startswith("_cached_") and callable(getattr(fn, "cache_clear", None))]
        for spec in cli.specs:
            for cache in caches:
                cache.cache_clear()
            cold = observe(cli, spec)
            if not cold:
                raise ValueError(f"No local definition found: {name} {spec.id}")
            warm = observe(cli, spec) if caches else cold
            yield [name, spec.id, ", ".join(spec.textbook_ids), spec.kernel, spec.section,
                   ", ".join(spec.equations), " | ".join(cold), " | ".join(warm)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(records())
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["module", "CLI key", "book IDs", "registered kernel", "section",
                         "equation references", "cold calls", "warm calls"])
        writer.writerows(rows)
    print(f"Mapped {len(rows)} callbacks, {sum(r[-2] != r[-1] for r in rows)} different after warming")
