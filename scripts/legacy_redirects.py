"""Authoritative legacy HTML + cross-file fragment redirect table, transitive flattener, and verifier."""
from __future__ import annotations

from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts.manifest_utils import authored_chapters, authored_exercise_docs, load_manifest

LEGACY_REDIRECTS_PATH = ROOT / "scripts" / "legacy_redirects.json"

SAFE_HTML_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.html$")
SAFE_ANCHOR_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


class _AnchorIdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        props = dict(attrs)
        keys = ("id", "name") if tag == "a" else ("id",)
        for k in keys:
            val = props.get(k)
            if val:
                self.ids.add(val)


def collect_html_anchor_ids(html_text: str) -> set[str]:
    parser = _AnchorIdCollector()
    parser.feed(html_text)
    parser.close()
    return parser.ids


def validate_safe_html_filename(name: Any, *, context: str = "filename") -> str:
    if not isinstance(name, str) or not SAFE_HTML_FILENAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"Invalid or unsafe HTML {context}: {name!r}")
    return name


RESERVED_JS_PROTO_KEYS = frozenset({
    "__proto__",
    "constructor",
    "prototype",
    "toString",
    "valueOf",
    "hasOwnProperty",
    "isPrototypeOf",
    "propertyIsEnumerable",
    "toLocaleString",
})


def validate_safe_anchor_id(anchor: Any, *, context: str = "anchor") -> str:
    if (
        not isinstance(anchor, str)
        or not SAFE_ANCHOR_ID_RE.fullmatch(anchor)
        or anchor in RESERVED_JS_PROTO_KEYS
    ):
        raise ValueError(f"Invalid or unsafe {context}: {anchor!r}")
    return anchor


def parse_fragment_destination(raw_dest: Any, default_html: str) -> tuple[str, str | None]:
    """Parse a fragment destination into `(target_html, target_anchor_or_none)` fail-closed.

    Accepted forms:
      - `"sec-11-1"` or `"#sec-11-1"` -> `(default_html, "sec-11-1")`
      - `"13_audio-reinforcement-learning.html#sec-13-2-1"` -> `("13_audio-reinforcement-learning.html", "sec-13-2-1")`
      - `"13_audio-reinforcement-learning.html"` -> `("13_audio-reinforcement-learning.html", None)`
    """
    validate_safe_html_filename(default_html, context="default target")
    if not isinstance(raw_dest, str) or not raw_dest:
        raise ValueError(f"Invalid empty or non-string fragment destination: {raw_dest!r}")
    if "#" in raw_dest:
        parts = raw_dest.split("#")
        if len(parts) != 2:
            raise ValueError(f"Fragment destination contains multiple '#': {raw_dest!r}")
        file_part, anchor_part = parts
        target_html = default_html if file_part == "" else validate_safe_html_filename(
            file_part, context="cross-file fragment target"
        )
        target_anchor = validate_safe_anchor_id(anchor_part, context="fragment target anchor")
        return target_html, target_anchor
    if raw_dest.endswith(".html"):
        return validate_safe_html_filename(raw_dest, context="page-level fragment target"), None
    return default_html, validate_safe_anchor_id(raw_dest, context="fragment target anchor")


def format_fragment_destination(target_html: str, target_anchor: str | None, *, default_html: str) -> str:
    """Serialize normalized fragment destination compactly for JS `ids` map."""
    validate_safe_html_filename(target_html, context="target_html")
    validate_safe_html_filename(default_html, context="default_html")
    if target_anchor is not None:
        validate_safe_anchor_id(target_anchor, context="target_anchor")
    if target_html == default_html:
        if target_anchor is None:
            return default_html
        return target_anchor
    if target_anchor is None:
        return target_html
    return f"{target_html}#{target_anchor}"


def json_for_html_script(obj: Any) -> str:
    """Serialize JSON safely for inline `<script>` context (prevents `</script>`, `<!--`, U+2028/2029)."""
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def normalize_raw_route_entry(old_html: str, raw_entry: Any) -> dict[str, Any]:
    validate_safe_html_filename(old_html, context="redirect source")
    if isinstance(raw_entry, str):
        default_html = validate_safe_html_filename(raw_entry, context=f"{old_html} default")
        raw_frags: dict[str, Any] = {}
    elif isinstance(raw_entry, dict):
        if "default" not in raw_entry:
            raise ValueError(f"Redirect entry {old_html!r} missing required 'default' key")
        extra_keys = set(raw_entry) - {"default", "fragments", "note"}
        if extra_keys:
            raise ValueError(f"Redirect entry {old_html!r} has unknown keys: {sorted(extra_keys)}")
        default_html = validate_safe_html_filename(raw_entry["default"], context=f"{old_html} default")
        raw_frags = raw_entry.get("fragments", {})
        if not isinstance(raw_frags, dict):
            raise ValueError(f"Redirect entry {old_html!r} 'fragments' must be an object")
    else:
        raise ValueError(f"Redirect entry {old_html!r} must be a string or object")

    if default_html == old_html:
        raise ValueError(f"Self-loop redirect detected on {old_html!r}")

    parsed_frags: dict[str, tuple[str, str | None]] = {}
    for src_anchor, raw_dest in raw_frags.items():
        validate_safe_anchor_id(src_anchor, context=f"{old_html} source anchor")
        dest_html, dest_anchor = parse_fragment_destination(raw_dest, default_html)
        if dest_html == old_html and dest_anchor == src_anchor:
            raise ValueError(f"Self-loop fragment redirect detected on {old_html}#{src_anchor}")
        parsed_frags[src_anchor] = (dest_html, dest_anchor)
    return {
        "default": default_html,
        "parsed_fragments": parsed_frags,
    }


def flatten_redirect_map(
    raw_redirects: dict[str, Any],
    *,
    canonical_htmls: set[str] | frozenset[str] | None = None,
    evict_canonical_keys: set[str] | frozenset[str] | None = None,
    require_already_flat: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compute transitive closure (`A -> B -> C` => `A -> C`) across page defaults and fragments.

    Fail-closed on:
      - Any self-loop (`A -> A`) or cycle (`A -> B -> A`),
      - Any active redirect key colliding with `canonical_htmls` (after applying explicit `evict_canonical_keys`),
      - Any destination pointing outside `canonical_htmls` when `canonical_htmls` is supplied,
      - Any multi-hop chain when `require_already_flat=True`,
      - Any transitive fragment `A#frag -> B#anchor` where `B` is itself a redirect key without a mapping for `anchor`.
    """
    if not isinstance(raw_redirects, dict):
        raise ValueError("Redirects mapping must be a JSON object")
    evict = set(evict_canonical_keys or ())
    for k in evict:
        validate_safe_html_filename(k, context="evict_canonical_keys")

    canon: set[str] | None = None
    if canonical_htmls is not None:
        canon = {validate_safe_html_filename(c, context="canonical_html") for c in canonical_htmls}

    working: dict[str, dict[str, Any]] = {}
    for old_html, raw_entry in raw_redirects.items():
        validate_safe_html_filename(old_html, context="redirect key")
        if old_html in evict:
            continue
        if canon is not None and old_html in canon:
            raise ValueError(
                f"Active redirect key {old_html!r} collides with canonical chapter HTML; "
                "evict resurrected canonical filenames before publishing"
            )
        working[old_html] = normalize_raw_route_entry(old_html, raw_entry)

    def _resolve_page(start_html: str) -> str:
        visited = [start_html]
        seen = {start_html}
        cur = working[start_html]["default"]
        hops = 1
        while cur in working:
            if require_already_flat:
                raise ValueError(
                    f"Unflattened multi-hop redirect chain forbidden in active table: {start_html} -> {cur} -> {working[cur]['default']}"
                )
            if cur in seen:
                chain = " -> ".join([*visited, cur])
                raise ValueError(f"Redirect cycle detected: {chain}")
            visited.append(cur)
            seen.add(cur)
            cur = working[cur]["default"]
            hops += 1
            if hops > len(working) + 2:
                raise ValueError(f"Redirect resolution exceeded hop bound from {start_html}")
        if canon is not None and cur not in canon:
            raise ValueError(
                f"Redirect {start_html!r} resolves to non-canonical missing target {cur!r}"
            )
        return cur

    def _resolve_fragment(start_html: str, start_anchor: str, dest: tuple[str, str | None]) -> tuple[str, str | None]:
        cur_html, cur_anchor = dest
        visited_states = {(start_html, start_anchor)}
        hops = 1
        while cur_html in working:
            if require_already_flat:
                raise ValueError(
                    f"Unflattened multi-hop fragment redirect forbidden in active table: "
                    f"{start_html}#{start_anchor} -> {cur_html}#{cur_anchor or ''}"
                )
            state = (cur_html, cur_anchor)
            if state in visited_states:
                raise ValueError(
                    f"Fragment redirect cycle detected starting from {start_html}#{start_anchor}"
                )
            visited_states.add(state)
            next_entry = working[cur_html]
            if cur_anchor is None:
                cur_html = next_entry["default"]
            else:
                if cur_anchor not in next_entry["parsed_fragments"]:
                    raise ValueError(
                        f"Transitive fragment {start_html}#{start_anchor} -> {cur_html}#{cur_anchor} "
                        f"has no downstream anchor mapping in {cur_html!r}"
                    )
                cur_html, cur_anchor = next_entry["parsed_fragments"][cur_anchor]
            hops += 1
            if hops > len(working) + 2:
                raise ValueError(f"Fragment redirect resolution exceeded hop bound from {start_html}#{start_anchor}")
        if canon is not None and cur_html not in canon:
            raise ValueError(
                f"Fragment redirect {start_html}#{start_anchor} resolves to non-canonical target {cur_html!r}"
            )
        return cur_html, cur_anchor

    flattened: dict[str, dict[str, Any]] = {}
    for old_html in sorted(working):
        final_default = _resolve_page(old_html)
        final_frags: dict[str, str] = {}
        final_parsed_frags: dict[str, tuple[str, str | None]] = {}
        for src_anchor, dest in sorted(working[old_html]["parsed_fragments"].items()):
            t_html, t_anchor = _resolve_fragment(old_html, src_anchor, dest)
            final_parsed_frags[src_anchor] = (t_html, t_anchor)
            final_frags[src_anchor] = format_fragment_destination(
                t_html, t_anchor, default_html=final_default
            )
        flattened[old_html] = {
            "default": final_default,
            "fragments": final_frags,
            "parsed_fragments": final_parsed_frags,
        }
    return flattened


def compose_and_flatten_layers(
    layers: list[dict[str, Any]],
    *,
    canonical_htmls: set[str] | frozenset[str] | None = None,
    evict_canonical_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Merge historical redirect epochs in chronological order (later layer overrides same source key) and flatten."""
    merged: dict[str, Any] = {}
    for layer in layers:
        if not isinstance(layer, dict):
            raise ValueError("Each redirect layer must be a dict")
        for k, v in layer.items():
            validate_safe_html_filename(k, context="layer redirect key")
            merged[k] = v
    return flatten_redirect_map(
        merged,
        canonical_htmls=canonical_htmls,
        evict_canonical_keys=evict_canonical_keys,
        require_already_flat=False,
    )


def normalize_in_page_fragment_redirects(
    raw_in_page: Any,
    *,
    active_redirects: dict[str, dict[str, Any]],
    canonical_htmls: set[str] | frozenset[str] | None = None,
) -> dict[str, dict[str, tuple[str, str | None]]]:
    if raw_in_page is None:
        return {}
    if not isinstance(raw_in_page, dict):
        raise ValueError("in_page_fragment_redirects must be a JSON object")
    canon = {validate_safe_html_filename(c) for c in canonical_htmls} if canonical_htmls is not None else None
    out: dict[str, dict[str, tuple[str, str | None]]] = {}
    for page_html, raw_map in sorted(raw_in_page.items()):
        validate_safe_html_filename(page_html, context="in_page_fragment_redirects page")
        if page_html in active_redirects:
            raise ValueError(
                f"in_page_fragment_redirects page {page_html!r} cannot also be a full-page redirect stub"
            )
        if canon is not None and page_html not in canon:
            raise ValueError(
                f"in_page_fragment_redirects page {page_html!r} is not an authored canonical HTML page"
            )
        if not isinstance(raw_map, dict):
            raise ValueError(f"in_page_fragment_redirects[{page_html!r}] must be an object")
        parsed_map: dict[str, tuple[str, str | None]] = {}
        for old_anchor, raw_dest in sorted(raw_map.items()):
            validate_safe_anchor_id(old_anchor, context=f"{page_html} relocated anchor")
            t_html, t_anchor = parse_fragment_destination(raw_dest, page_html)
            if t_html in active_redirects:
                raise ValueError(
                    f"in_page_fragment_redirects {page_html}#{old_anchor} points to redirect stub {t_html!r} instead of canonical target"
                )
            if canon is not None and t_html not in canon:
                raise ValueError(
                    f"in_page_fragment_redirects {page_html}#{old_anchor} points to missing canonical target {t_html!r}"
                )
            if t_html == page_html and t_anchor == old_anchor:
                raise ValueError(f"Self-loop in_page_fragment_redirects on {page_html}#{old_anchor}")
            parsed_map[old_anchor] = (t_html, t_anchor)
        if parsed_map:
            out[page_html] = parsed_map
    for page_html, parsed_map in out.items():
        for old_anchor, (t_html, t_anchor) in parsed_map.items():
            if t_anchor is not None and t_anchor in out.get(t_html, {}):
                raise ValueError(
                    f"Unflattened multi-hop or cyclic in_page_fragment_redirects forbidden: "
                    f"{page_html}#{old_anchor} -> {t_html}#{t_anchor}"
                )
    return out


def load_redirect_spec(
    path: Path | None = None,
    *,
    manifest: dict | None = None,
) -> dict[str, Any]:
    """Load and validate `scripts/legacy_redirects.json` (both active table and staged Option C closure)."""
    cfg_path = path or LEGACY_REDIRECTS_PATH
    raw = strict_json_loads(cfg_path.read_bytes())
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported legacy_redirects.json schema in {cfg_path}")

    if manifest is not None or path is None:
        m = manifest or load_manifest()
        canon: set[str] | None = {str(ch["html"]) for ch in authored_chapters(m)}
        for ex_doc in authored_exercise_docs(m):
            if ex_doc.get("html"):
                canon.add(str(ex_doc["html"]))
    else:
        canon = None

    active = flatten_redirect_map(
        raw.get("redirects", {}),
        canonical_htmls=canon,
        require_already_flat=True,
    )
    in_page = normalize_in_page_fragment_redirects(
        raw.get("in_page_fragment_redirects", {}),
        active_redirects=active,
        canonical_htmls=canon,
    )

    staged = raw.get("staged_option_c")
    staged_flattened: dict[str, dict[str, Any]] | None = None
    staged_in_page: dict[str, dict[str, tuple[str, str | None]]] | None = None
    if staged is not None:
        if not isinstance(staged, dict):
            raise ValueError("staged_option_c must be an object")
        opt_c_canon = {
            validate_safe_html_filename(x, context="staged_option_c.canonical_htmls")
            for x in staged.get("canonical_htmls", [])
        }
        restored = {
            validate_safe_html_filename(x, context="staged_option_c.restored_canonical_htmls")
            for x in staged.get("restored_canonical_htmls", [])
        }
        if not restored.issubset(opt_c_canon):
            raise ValueError(
                f"restored_canonical_htmls must all belong to staged_option_c.canonical_htmls: {sorted(restored - opt_c_canon)}"
            )
        staged_flattened = compose_and_flatten_layers(
            [raw.get("redirects", {}), staged.get("delta_redirects", {})],
            canonical_htmls=opt_c_canon,
            evict_canonical_keys=restored,
        )
        expected_count = staged.get("expected_flattened_count")
        if expected_count is not None and len(staged_flattened) != expected_count:
            raise ValueError(
                f"staged_option_c flattened count mismatch: got {len(staged_flattened)}, expected {expected_count}"
            )
        for restored_key in restored:
            if restored_key in staged_flattened:
                raise ValueError(f"Restored canonical {restored_key!r} leaked into staged_option_c redirects")
        staged_in_page = normalize_in_page_fragment_redirects(
            staged.get("in_page_fragment_redirects", {}),
            active_redirects=staged_flattened,
            canonical_htmls=opt_c_canon,
        )

    return {
        "raw": raw,
        "active_redirects": active,
        "in_page_fragment_redirects": in_page,
        "staged_option_c_flattened": staged_flattened,
        "staged_option_c_in_page": staged_in_page,
    }


def active_legacy_html_redirects(
    *,
    path: Path | None = None,
    manifest: dict | None = None,
) -> dict[str, str]:
    spec = load_redirect_spec(path, manifest=manifest)
    return {old_html: entry["default"] for old_html, entry in spec["active_redirects"].items()}


def resolve_route_entry(
    old_or_target_html: str,
    *,
    active_redirects: dict[str, dict[str, Any]] | None = None,
    path: Path | None = None,
    manifest: dict | None = None,
) -> tuple[str, dict[str, Any]]:
    table = active_redirects if active_redirects is not None else load_redirect_spec(path, manifest=manifest)["active_redirects"]
    validate_safe_html_filename(old_or_target_html, context="redirect lookup")
    if old_or_target_html in table:
        return old_or_target_html, table[old_or_target_html]
    matches = [(k, v) for k, v in table.items() if v["default"] == old_or_target_html]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous target_html lookup {old_or_target_html!r}; multiple legacy URLs redirect to it "
            f"({[k for k, _ in matches]}). Pass old_html explicitly."
        )
    raise KeyError(f"Unknown legacy redirect HTML: {old_or_target_html!r}")


def legacy_fragments_for(
    old_or_target_html: str,
    *,
    active_redirects: dict[str, dict[str, Any]] | None = None,
    path: Path | None = None,
    manifest: dict | None = None,
) -> dict[str, str]:
    _, entry = resolve_route_entry(
        old_or_target_html,
        active_redirects=active_redirects,
        path=path,
        manifest=manifest,
    )
    return dict(entry["fragments"])


def render_legacy_redirect_html_from_entry(
    default_html: str,
    fragments: dict[str, str],
    *,
    english: bool = False,
) -> str:
    validate_safe_html_filename(default_html, context="default_html")
    normalized_frags: dict[str, str] = {}
    for src_anchor, raw_dest in sorted(fragments.items()):
        validate_safe_anchor_id(src_anchor, context="fragment source anchor")
        t_html, t_anchor = parse_fragment_destination(raw_dest, default_html)
        normalized_frags[src_anchor] = format_fragment_destination(
            t_html, t_anchor, default_html=default_html
        )

    title = "Redirecting..." if english else "页面已迁移，正在跳转……"
    lang = "en" if english else "zh-CN"
    esc_target = escape(default_html, quote=True)
    msg = (
        f'This chapter has moved to <a href="{esc_target}">{esc_target}</a>.'
        if english
        else f'本章节已归位至 <a href="{esc_target}">{esc_target}</a>。'
    )
    mapping_js = json_for_html_script(normalized_frags)
    script_js = (
        f"const ids={mapping_js},raw=location.hash.slice(1);"
        "let key=raw;try{key=decodeURIComponent(raw);}catch(_){}"
        'const base=document.querySelector("link[rel=canonical]").href,'
        "hit=Object.prototype.hasOwnProperty.call(ids,key)?ids[key]:null,"
        'dest=hit?(hit.includes("#")||hit.endsWith(".html")?new URL(hit,base).href:base+"#"+hit):base;'
        "location.replace(dest);"
    )
    return (
        f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
        f'<link rel="canonical" href="{esc_target}">'
        f"<script>{script_js}</script>"
        f'<noscript><meta http-equiv="refresh" content="0; url={esc_target}"></noscript>'
        f"<title>{title}</title></head><body><p>{msg}</p></body></html>\n"
    )


def render_legacy_redirect_html(
    old_or_target_html: str,
    *,
    english: bool = False,
    active_redirects: dict[str, dict[str, Any]] | None = None,
    path: Path | None = None,
    manifest: dict | None = None,
) -> str:
    _, entry = resolve_route_entry(
        old_or_target_html,
        active_redirects=active_redirects,
        path=path,
        manifest=manifest,
    )
    return render_legacy_redirect_html_from_entry(
        entry["default"],
        entry["fragments"],
        english=english,
    )


def render_in_page_fragment_redirect_script(
    page_html: str,
    in_page_map: dict[str, dict[str, tuple[str, str | None]]],
) -> str:
    """Return optional `<script>` snippet for canonical pages with relocated cross-file `#sec-*`/`#eXX-YY` anchors."""
    routes = in_page_map.get(page_html)
    if not routes:
        return ""
    serialized = {
        anchor: format_fragment_destination(t_html, t_anchor, default_html=page_html)
        for anchor, (t_html, t_anchor) in sorted(routes.items())
    }
    mapping_js = json_for_html_script(serialized)
    return (
        f"\n<script>(function(){{const ids={mapping_js};"
        "function check(){const raw=location.hash.slice(1);if(!raw)return;"
        "let key=raw;try{key=decodeURIComponent(raw);}catch(_){}"
        "if(!Object.prototype.hasOwnProperty.call(ids,key))return;"
        "const hit=ids[key],dest=hit.includes('#')||hit.endsWith('.html')?new URL(hit,location.href).href:'#'+hit;"
        "location.replace(dest);}check();window.addEventListener('hashchange',check);})();</script>"
    )


def verify_site_legacy_redirects(
    site_dir: Path,
    errors: list[str],
    *,
    english: bool,
    spec: dict[str, Any] | None = None,
    manifest: dict | None = None,
) -> None:
    """Verify all legacy redirect stubs, targets, and DOM fragment anchors in `site_dir`."""
    try:
        loaded = spec if spec is not None else load_redirect_spec(manifest=manifest)
    except Exception as exc:
        errors.append(f"Invalid legacy_redirects.json specification: {exc}")
        return

    active = loaded["active_redirects"]
    in_page = loaded["in_page_fragment_redirects"]
    dom_id_cache: dict[str, set[str]] = {}

    def _dom_ids_for(html_name: str) -> set[str] | None:
        if html_name in dom_id_cache:
            return dom_id_cache[html_name]
        p = site_dir / html_name
        if not p.is_file():
            return None
        ids = collect_html_anchor_ids(p.read_text(encoding="utf-8"))
        dom_id_cache[html_name] = ids
        return ids

    for old_html, entry in active.items():
        stub_path = site_dir / old_html
        default_html = entry["default"]
        if not stub_path.is_file():
            errors.append(f"Missing legacy redirect: {site_dir.name}/{old_html}")
            continue
        expected = render_legacy_redirect_html_from_entry(
            default_html, entry["fragments"], english=english
        )
        if stub_path.read_text(encoding="utf-8") != expected:
            errors.append(
                f"Incorrect legacy redirect: {site_dir.name}/{old_html} (expected {default_html})"
            )
        if not (site_dir / default_html).is_file():
            errors.append(
                f"Missing redirect target: {site_dir.name}/{default_html} (from {old_html})"
            )
        for src_anchor, (target_html, target_anchor) in entry["parsed_fragments"].items():
            target_ids = _dom_ids_for(target_html)
            if target_ids is None:
                errors.append(
                    f"Missing redirect fragment target file: {site_dir.name}/{target_html} "
                    f"(from {old_html}#{src_anchor})"
                )
            elif target_anchor is not None and target_anchor not in target_ids:
                errors.append(
                    f"Missing redirect fragment target anchor: {site_dir.name}/{target_html}#{target_anchor} "
                    f"(from {old_html}#{src_anchor})"
                )

    for page_html, anchor_map in in_page.items():
        page_ids = _dom_ids_for(page_html)
        if page_ids is None:
            errors.append(
                f"Missing canonical page for in-page fragment redirect: {site_dir.name}/{page_html}"
            )
            continue
        page_text = (site_dir / page_html).read_text(encoding="utf-8")
        expected_snippet = render_in_page_fragment_redirect_script(page_html, in_page).strip()
        if expected_snippet and expected_snippet not in page_text:
            errors.append(
                f"Missing in-page fragment redirect script in {site_dir.name}/{page_html}"
            )
        for old_anchor, (target_html, target_anchor) in anchor_map.items():
            if old_anchor in page_ids:
                errors.append(
                    f"In-page relocated anchor still present in DOM of {site_dir.name}/{page_html}#{old_anchor}"
                )
            target_ids = _dom_ids_for(target_html)
            if target_ids is None:
                errors.append(
                    f"Missing in-page redirect target file: {site_dir.name}/{target_html} "
                    f"(from {page_html}#{old_anchor})"
                )
            elif target_anchor is not None and target_anchor not in target_ids:
                errors.append(
                    f"Missing in-page redirect target anchor: {site_dir.name}/{target_html}#{target_anchor} "
                    f"(from {page_html}#{old_anchor})"
                )
