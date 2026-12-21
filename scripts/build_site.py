#!/usr/bin/env python3
"""Manifest-driven static course website builder for omni-language-model-tutorial.

Usage (from repository root):
    .venv/bin/python scripts/build_site.py
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import hashlib
import json
from html import escape, unescape
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_markdown_helpers import (
    HTML_TAG_RE,
    INLINE_CODE_RE,
    _inside_sorted_ranges,
    _math_ranges,
    _merge_ranges,
    code_block_ranges,
    render_markdown as _base_render_markdown,
    validate_url_schemes,
)
from scripts.publication_inputs import publication_assets
from scripts.manifest_utils import (
    authored_chapters,
    authored_research,
    load_manifest,
)

SRC = ROOT / "chapters"
RESEARCH_SRC = ROOT / "codes" / "chapters" / "ch00" / "research"
OUT = ROOT / "site"
INLINE_LAYOUT_PATH = ROOT / "scripts" / "inline_layout.js"
COURSE_HOME_ROOT = ROOT / "scripts" / "course_home"
COURSE_HOME_FILES = ("index.html", "home.css", "home.js")

SITE_CSS = """
:root {
  color-scheme: light;
  --bg: #F6F4EF;
  --panel: #FFFFFF;
  --panel-soft: #FAF8F3;
  --ink: #1C1E21;
  --muted: #5A554D;
  --accent: #1F5A92;
  --accent-warm: #B84A2E;
  --ok: #237263;
  --line: #DDD7CB;
  --code-bg: #F3EFE6;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
html:has(:target) { scroll-behavior: auto; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 16px/1.72 system-ui, -apple-system, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
}
.skip-link {
  position: absolute; left: -9999px; top: auto; width: 1px; height: 1px; overflow: hidden;
}
.skip-link:focus {
  position: fixed; left: 12px; top: 10px; width: auto; height: auto; overflow: visible;
  z-index: 1000; padding: .48rem .9rem; border-radius: 999px;
  background: var(--accent); color: #fff; font-weight: 700; font-size: .88rem;
  text-decoration: none; box-shadow: 0 4px 14px rgba(0,0,0,.18);
  outline: 2.5px solid var(--accent-warm); outline-offset: 2px;
}
.layout { display: grid; grid-template-columns: 270px minmax(0, 1fr); min-height: 100vh; }
.sidebar, .main { min-width: 0; max-width: 100%; }
.sidebar {
  position: sticky; top: 0; height: 100vh; overflow-y: auto;
  background: var(--panel-soft); border-right: 1px solid var(--line);
  padding: 1.2rem 1rem 2rem; font-size: .9rem;
}
.sidebar-drawer { display: block; }
.sidebar-toggle { display: none; }
.sidebar-toggle:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
.content { min-width: 0; max-width: 100%; }
.brand { display: block; font-weight: 780; font-size: 1.02rem; color: var(--ink); text-decoration: none; margin-bottom: .35rem; }
.brand-sub { color: var(--muted); font-size: .8rem; margin: 0 0 .9rem; }
.nav-part { font-size: .76rem; font-weight: 700; letter-spacing: .05em; color: var(--accent-warm); margin: 1rem 0 .35rem; text-transform: uppercase; }
.nav-list { list-style: none; padding: 0; margin: 0; }
.nav-list li { margin: .18rem 0; }
.nav-list a {
  display: block; padding: .28rem .48rem; border-radius: .34rem;
  color: var(--ink); text-decoration: none; line-height: 1.38;
}
.nav-list a:hover { background: #EDE8DD; color: var(--accent); }
.nav-list a.active { background: var(--accent); color: #fff; font-weight: 650; }
.brand:focus-visible,
.nav-list a:focus-visible,
.lang-pill a:focus-visible,
.breadcrumb a:focus-visible,
.main a:focus-visible { outline: 2.5px solid #B24C2A; outline-offset: 2px; border-radius: 3px; }
.nav-planned { display: block; padding: .22rem .48rem; color: #8A8378; font-size: .84rem; }
.toc-sub { list-style: none; padding-left: .8rem; margin: .2rem 0 .45rem; border-left: 2px solid var(--line); }
.toc-sub a { font-size: .82rem; color: var(--muted); padding: .16rem .4rem; }
.main { max-width: 900px; width: 100%; margin: 0 auto; padding: 1.8rem clamp(1.2rem, 3.2vw, 2.8rem) 3.6rem; background: var(--panel); border-left: 1px solid var(--line); border-right: 1px solid var(--line); }
body.course-page .main { max-width: none; padding: 0; background: var(--bg); border-left: none; border-right: none; }
body.course-page #main-content {
  max-width: 900px; width: min(100% - 32px, 900px); margin: 2rem auto 0;
  padding: 1.8rem clamp(1.2rem, 3.2vw, 2.8rem) 2.4rem;
  background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
}
body.course-page .footer-meta {
  max-width: 900px; width: min(100% - 32px, 900px); margin: 1.4rem auto 2.6rem;
  padding: .85rem .25rem 0;
}
.breadcrumb { font-size: .86rem; color: var(--muted); padding-bottom: .8rem; margin-bottom: 1.2rem; border-bottom: 1px solid var(--line); display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem; }
.breadcrumb a { color: var(--accent); text-decoration: none; }
.lang-pill { display: inline-flex; gap: .38rem; align-items: center; }
.lang-pill a { padding: .12rem .48rem; border: 1px solid var(--line); border-radius: 999px; background: var(--panel-soft); font-size: .82rem; }
.lang-pill a:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
h1, h2, h3, h4, .equation-anchor, .book-figure, #main-content, a[id^="e"] { scroll-margin-top: 72px; }
#main-content:focus { outline: none; }
h1 { font-size: clamp(1.65rem, 3vw, 2.15rem); line-height: 1.22; margin: 0 0 1rem; color: #121518; }
h2 { font-size: 1.38rem; margin: 2.1rem 0 .75rem; padding-bottom: .32rem; border-bottom: 1.5px solid var(--line); color: #16191D; }
h3 { font-size: 1.14rem; margin: 1.55rem 0 .55rem; color: #1E2329; }
h4 { font-size: 1.02rem; margin: 1.2rem 0 .4rem; color: #2D333B; }
p { margin: .78rem 0; }
p, li, blockquote { overflow-wrap: break-word; min-width: 0; }
a { color: var(--accent); text-underline-offset: .2em; }
a.eq-ref, a.fig-ref { text-decoration: none; border-bottom: 1px dashed rgba(31, 90, 146, .48); white-space: nowrap; }
a.eq-ref:hover, a.fig-ref:hover { border-bottom-style: solid; color: var(--accent-warm); }
a[href^="#e"], a[href*="-eq-"], a[href^="#eq-"] { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
span.equation-anchor { display: block; }
.equation-anchor { max-width: 100%; min-width: 0; }
.equation-anchor:target, .book-figure:target { background: #FDF7EC; border-radius: 6px; outline: 2px solid #D9B78E; outline-offset: 4px; }
blockquote { margin: 1rem 0; padding: .75rem 1rem; background: #F5F7F5; border-left: 3.5px solid var(--ok); border-radius: .32rem; color: #262A30; }
blockquote p { margin: .35rem 0; }
pre { background: var(--code-bg); border: 1px solid var(--line); border-radius: .42rem; padding: .85rem 1rem; overflow-x: auto; max-width: 100%; min-width: 0; font-size: .88rem; line-height: 1.5; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .9em; background: var(--code-bg); padding: .1rem .32rem; border-radius: .24rem; overflow-wrap: anywhere; }
code.tutorial-ex-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; }
.table-wrap td code, .table-wrap th code { overflow-wrap: normal; word-break: keep-all; }
pre code { background: none; padding: 0; overflow-wrap: normal; }
.table-wrap { overflow-x: auto; max-width: 100%; margin: 1rem 0 1.2rem; -webkit-overflow-scrolling: touch; }
.table-wrap:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
table { width: 100%; border-collapse: collapse; margin: 1rem 0 1.2rem; font-size: .92rem; border-top: 1.5px solid #2A2E34; border-bottom: 1.5px solid #2A2E34; }
.table-wrap > table { margin: 0; }
th, td { padding: .48rem .6rem; border-bottom: 1px solid #E4DFD4; text-align: left; vertical-align: top; }
thead th { background: #F5F2EB; border-bottom: 1px solid #8A8275; font-weight: 700; white-space: normal; word-break: keep-all; overflow-wrap: normal; }
img { max-width: 100%; height: auto; display: block; margin: 1rem auto; border: 1px solid var(--line); border-radius: .35rem; background: #fff; }
.book-figure {
  margin: 1.25rem 0 1.4rem; padding: .65rem .75rem .75rem;
  background: var(--panel-soft); border: 1px solid var(--line); border-radius: .45rem;
  text-align: center;
}
.book-figure .figure-original { display: block; text-decoration: none; }
.book-figure img { margin: 0 auto; border: none; border-radius: .28rem; }
.book-figure figcaption { margin-top: .55rem; font-size: .88rem; line-height: 1.5; color: var(--muted); text-align: left; }
audio { max-width: 100%; display: block; }
.audio-sample {
  display: block; width: min(100%, 480px); max-width: 480px; height: 36px;
  margin: .42rem 0 .65rem; border-radius: 8px;
}
.audio-sample:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
td .audio-sample { width: 260px; min-width: 240px; max-width: 100%; height: 34px; margin: .35rem 0 .12rem; }
.pager { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 1rem; margin-top: 2.5rem; padding-top: 1.1rem; border-top: 1px solid var(--line); font-size: .94rem; }
.pager a { text-decoration: none; font-weight: 600; }
.footer-meta { margin-top: 1.8rem; font-size: .82rem; color: var(--muted); border-top: 1px dashed var(--line); padding-top: .8rem; }
mjx-container[jax="SVG"][display="true"],
mjx-container[display="true"] {
  display: flex !important;
  justify-content: safe center;
  overflow-x: auto;
  overflow-y: hidden;
  max-width: 100%;
  min-width: 0 !important;
  padding: 4px 2px;
  -webkit-overflow-scrolling: touch;
}
mjx-container[display="true"] > svg {
  flex: 0 0 auto;
  max-width: none;
}
@media screen {
  .equation-anchor[data-stacked-tag] mjx-container[display="true"] > svg {
    min-width: 0 !important;
  }
  .equation-anchor[data-stacked-tag] svg[data-labels="true"] { visibility: hidden; }
  .equation-anchor[data-stacked-tag]::after {
    display: block;
    text-align: right;
    content: attr(data-stacked-tag);
    margin-top: -.5em;
    font-variant-numeric: tabular-nums;
  }
}
mjx-container[display="true"].math-scrollable {
  justify-content: flex-start;
  padding: 4px 2px 9px;
  border-radius: 4px;
  box-shadow: inset -12px 0 10px -10px rgba(31, 90, 146, .30);
}
@supports (-moz-appearance: none) {
  mjx-container[display="true"].math-scrollable {
    scrollbar-width: thin;
    scrollbar-color: rgba(31, 90, 146, .48) rgba(221, 215, 203, .55);
  }
}
mjx-container[display="true"].math-scrollable.math-scrolled-end {
  box-shadow: inset 12px 0 10px -10px rgba(31, 90, 146, .24);
}
mjx-container[display="true"].math-scrollable:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar {
  height: 6px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar-track {
  background: rgba(221, 215, 203, .55);
  border-radius: 999px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar-thumb {
  background: rgba(31, 90, 146, .48);
  border-radius: 999px;
}
mjx-container[display="true"].math-scrollable::-webkit-scrollbar-thumb:hover {
  background: rgba(31, 90, 146, .72);
}
mjx-container:not([display="true"]) {
  max-width: 100%;
}
mjx-container:not([display="true"]) > svg {
  max-width: 100%;
  height: auto;
}
mjx-assistive-mml {
  width: 1px !important;
  height: 1px !important;
  overflow: hidden !important;
  max-width: 1px !important;
}
.tutorial-math-tail { display: inline-block; white-space: nowrap; overflow-wrap: normal; vertical-align: baseline; overflow: visible; }
.tutorial-math-tail mjx-assistive-mml { max-width: 1px !important; min-width: 0 !important; white-space: normal; }
.tutorial-exercise-id { white-space: nowrap; overflow-wrap: normal; word-break: keep-all; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .92em; color: var(--accent-warm); }
a .tutorial-exercise-id { color: inherit; }
h3.tutorial-worked-heading { background: var(--panel-soft); border-top: 1.5px solid var(--ok); border-bottom: 1px solid #E2DDD2; border-left: 3.5px solid var(--ok); color: #1A574B; padding: .38rem .75rem; border-radius: 3px; }
h3.tutorial-exercise-heading, h4.tutorial-exercise-heading { background: #F5F2EB; border-top: 1.5px solid var(--accent); border-bottom: 1px solid var(--line); border-left: 4px solid var(--accent); color: #14171A; padding: .42rem .8rem; border-radius: 3px; margin-top: 1.55rem; }
p.tutorial-exercise-lead { background: #F5F2EB; border-top: 1.5px solid var(--accent); border-bottom: 1px solid var(--line); border-left: 4px solid var(--accent); padding: .5rem .8rem; border-radius: 3px; }
.tutorial-exercise-card { background: var(--panel-soft); border: 1px solid #E0DBD0; border-left: 3.5px solid var(--accent); border-radius: 4px; padding: .6rem .85rem; }
.tutorial-exercise-card > :first-child { margin-top: 0; }
.tutorial-exercise-card > :last-child { margin-bottom: 0; }
.tutorial-problem-box { margin: .55rem 0 .75rem; padding: .55rem .9rem; border-left: 3px solid var(--accent); background: #F7FAFC; border-radius: 0 4px 4px 0; }
.tutorial-problem-box > :first-child { margin-top: 0; }
.tutorial-problem-box > :last-child { margin-bottom: 0; }
p.tutorial-problem-lead { border-left: 2.5px solid var(--accent); padding-left: .65rem; }
p.tutorial-problem-lead > strong:first-child { color: var(--accent); }
.tutorial-problem-box > p.tutorial-problem-lead { border-left: none; padding-left: 0; background: none; }
.tutorial-solution-box { margin: .55rem 0 1.05rem; padding: .65rem .95rem; border-left: 3.5px solid var(--ok); background: #F3F7F5; border-radius: 0 4px 4px 0; }
.tutorial-solution-box > :first-child { margin-top: 0; }
.tutorial-solution-box > :last-child { margin-bottom: 0; }
p.tutorial-solution-lead { background: #F3F6F4; border-left: 3.5px solid var(--ok); padding: .45rem .75rem; border-radius: 0 4px 4px 0; }
p.tutorial-solution-lead > strong:first-child { color: #1D5E51; }
.tutorial-solution-box > p.tutorial-solution-lead { border-left: none; padding: 0; background: none; }
details.tutorial-disclosure,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) {
  margin: .62rem 0 .92rem;
  padding: .62rem .95rem;
  border: 1px solid var(--line);
  border-left: 3.5px solid var(--accent);
  border-radius: 0 5px 5px 0;
  background: var(--panel-soft);
  min-width: 0;
  max-width: 100%;
}
details.tutorial-disclosure > summary,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary {
  position: relative;
  display: block;
  margin: -.62rem -.95rem;
  padding: .54rem 2.3rem .54rem .95rem;
  list-style: none;
  cursor: pointer;
  font-weight: 650;
  line-height: 1.45;
  color: #184775;
  border-radius: 0 4px 4px 0;
  user-select: none;
  transition: background-color .14s ease, color .14s ease;
}
details.tutorial-disclosure > summary::-webkit-details-marker,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::-webkit-details-marker { display: none; }
details.tutorial-disclosure > summary::marker,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::marker { content: ""; }
details.tutorial-disclosure > summary::after,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::after {
  content: "▸";
  position: absolute;
  right: .85rem;
  top: 50%;
  transform: translateY(-50%);
  font-size: .92em;
  color: currentColor;
  opacity: .78;
  transition: transform .16s ease;
}
details.tutorial-disclosure[open] > summary,
.main details:not(.sidebar-drawer):not(.topnav-dropdown)[open] > summary {
  margin-bottom: .65rem;
  border-bottom: 1px solid rgba(28, 30, 33, .10);
  border-radius: 0 4px 0 0;
}
details.tutorial-disclosure[open] > summary::after,
.main details:not(.sidebar-drawer):not(.topnav-dropdown)[open] > summary::after {
  transform: translateY(-50%) rotate(90deg);
}
details.tutorial-disclosure > summary:hover,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary:hover { background: rgba(31, 90, 146, .06); }
details.tutorial-disclosure > summary:focus-visible,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary:focus-visible {
  outline: 2.5px solid var(--accent-warm);
  outline-offset: 2px;
}
details.tutorial-disclosure > summary + *,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary + * { margin-top: 0; }
details.tutorial-disclosure > :last-child,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > :last-child { margin-bottom: 0; }
details.tutorial-disclosure > p.tutorial-solution-lead,
details.tutorial-disclosure > p.tutorial-problem-lead,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > p.tutorial-solution-lead,
.main details:not(.sidebar-drawer):not(.topnav-dropdown) > p.tutorial-problem-lead { border-left: none; padding: 0; background: none; }
details.tutorial-hint,
.tutorial-hint-box {
  border-color: #E7D7B9;
  border-left-color: #B87324;
  background: #FDF8EE;
}
details.tutorial-hint > summary,
.tutorial-hint-box > summary { color: #7A4B0C; }
details.tutorial-hint > summary:hover,
.tutorial-hint-box > summary:hover { background: rgba(184, 115, 36, .09); }
details.tutorial-hint[open] > summary,
.tutorial-hint-box[open] > summary { border-bottom-color: rgba(184, 115, 36, .22); }
details.tutorial-solution,
details.tutorial-solution-box {
  border-color: #CFE0DA;
  border-left-color: var(--ok);
  background: #F3F7F5;
}
details.tutorial-solution > summary,
details.tutorial-solution-box > summary { color: #1D5E51; }
details.tutorial-solution > summary:hover,
details.tutorial-solution-box > summary:hover { background: rgba(35, 114, 99, .08); }
details.tutorial-solution[open] > summary,
details.tutorial-solution-box[open] > summary { border-bottom-color: rgba(35, 114, 99, .22); }
.tutorial-disclosure-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .5rem;
  margin: .85rem 0 1rem;
  padding: .48rem .72rem;
  background: var(--panel-soft);
  border: 1px solid var(--line);
  border-radius: 6px;
}
.tutorial-disclosure-btn {
  appearance: none;
  font: inherit;
  font-size: .84rem;
  font-weight: 600;
  line-height: 1.3;
  padding: .32rem .72rem;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--panel);
  color: var(--ink);
  cursor: pointer;
  transition: background-color .14s ease, border-color .14s ease, color .14s ease;
}
.tutorial-disclosure-btn:hover { background: #EDE8DD; border-color: #C9C1B2; }
.tutorial-disclosure-btn[data-kind="hint"] { border-color: #E3CFA8; color: #7A4B0C; background: #FDF8EE; }
.tutorial-disclosure-btn[data-kind="hint"]:hover,
.tutorial-disclosure-btn[data-kind="hint"][aria-pressed="true"] { background: #F6E9CE; border-color: #B87324; }
.tutorial-disclosure-btn[data-kind="solution"] { border-color: #C3D9D1; color: #1D5E51; background: #F3F7F5; }
.tutorial-disclosure-btn[data-kind="solution"]:hover,
.tutorial-disclosure-btn[data-kind="solution"][aria-pressed="true"] { background: #E1EFEA; border-color: var(--ok); }
.tutorial-disclosure-btn:focus-visible { outline: 2.5px solid var(--accent-warm); outline-offset: 2px; }
@media print {
  .tutorial-disclosure-toolbar { display: none !important; }
  details.tutorial-disclosure,
  .main details:not(.sidebar-drawer):not(.topnav-dropdown) { break-inside: auto; page-break-inside: auto; orphans: 3; widows: 3; }
  details.tutorial-disclosure > summary,
  .main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary { break-after: avoid; page-break-after: avoid; }
  details.tutorial-disclosure > summary::after,
  .main details:not(.sidebar-drawer):not(.topnav-dropdown) > summary::after { display: none; }
}
@media (max-width: 920px) {
  .layout { grid-template-columns: minmax(0, 1fr); }
  .sidebar { position: static; height: auto; padding: .75rem 1rem; border-right: none; border-bottom: 1px solid var(--line); }
  .brand { margin-bottom: .15rem; font-size: .98rem; }
  .brand-sub { margin: 0 0 .5rem; font-size: .78rem; }
  .sidebar-toggle {
    display: flex; align-items: center; justify-content: space-between; gap: .5rem;
    width: 100%; padding: .52rem .75rem; border: 1px solid var(--line); border-radius: .42rem;
    background: var(--panel); color: var(--ink); font-weight: 650; font-size: .88rem;
    cursor: pointer; list-style: none; user-select: none;
  }
  .sidebar-toggle::-webkit-details-marker { display: none; }
  .sidebar-toggle::after { content: "▾"; font-size: .85em; color: var(--accent); transition: transform .15s ease; }
  .sidebar-drawer[open] > .sidebar-toggle::after { transform: rotate(180deg); }
  .sidebar-drawer[open] > .sidebar-nav { margin-top: .5rem; max-height: 65vh; overflow-y: auto; padding-right: .25rem; }
  .main { border: none; padding: 1.25rem 1rem 2.6rem; }
  .main, .content, #main-content, article, section, pre, .table-wrap, figure, details { min-width: 0; max-width: 100%; box-sizing: border-box; }
}

.page-col { min-width: 0; max-width: 100%; display: flex; flex-direction: column; }
.site-topbar {
  position: sticky; top: 0; z-index: 40;
  background: rgba(255, 255, 255, 0.96); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line, #DDD7CB);
  padding: 0.45rem 1rem; width: 100%; box-sizing: border-box;
}
.site-topnav {
  display: flex; align-items: center; justify-content: space-between;
  gap: 0.45rem 0.7rem; flex-wrap: wrap; max-width: 1200px; margin: 0 auto;
}
.topnav-links, .topnav-actions {
  display: flex; align-items: center; gap: 0.32rem; flex-wrap: wrap; min-width: 0;
}
.topnav-link, .topnav-btn, .topnav-search-btn, .topnav-lang {
  display: inline-flex; align-items: center; gap: 0.3rem;
  padding: 0.3rem 0.58rem; border-radius: 7px; border: 1px solid transparent;
  font-size: 0.85rem; line-height: 1.25; color: var(--ink, #1C1E21);
  background: transparent; text-decoration: none; white-space: nowrap;
  cursor: pointer; font-family: inherit;
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}
.topnav-link:hover, .topnav-btn:hover, .topnav-search-btn:hover, .topnav-lang:hover {
  background: var(--panel-soft, #FAF8F3); border-color: var(--line, #DDD7CB); color: var(--accent, #1F5A92);
}
.topnav-link[aria-current="page"], .topnav-menu-item[aria-current="page"] {
  background: var(--panel-soft, #FAF8F3); border-color: var(--accent, #1F5A92);
  color: var(--accent, #1F5A92); font-weight: 600;
}
.topnav-dropdown {
  position: relative; display: inline-block; margin: 0; padding: 0; border: 0; background: transparent;
}
.topnav-btn { list-style: none; font-weight: 500; }
.topnav-btn::-webkit-details-marker { display: none; }
.topnav-btn::marker { content: ""; }
.topnav-btn::after { content: "▾"; font-size: 0.72em; opacity: 0.72; margin-left: 0.1rem; }
.topnav-dropdown[open] > .topnav-btn {
  background: var(--panel-soft, #FAF8F3); border-color: var(--accent, #1F5A92); color: var(--accent, #1F5A92);
}
.topnav-menu {
  position: absolute; top: calc(100% + 6px); left: 0; z-index: 90;
  min-width: 280px; max-width: min(390px, calc(100vw - 24px));
  max-height: min(68vh, 440px); overflow-y: auto; padding: 0.38rem;
  border-radius: 10px; border: 1px solid var(--line, #DDD7CB);
  background: var(--panel, #FFFFFF); box-shadow: 0 12px 30px rgba(28, 30, 33, 0.12);
  display: flex; flex-direction: column; gap: 0.18rem;
}
.topnav-dropdown[data-topnav-menu="labs"] > .topnav-menu {
  left: auto; right: 0;
}
.topnav-menu-item {
  display: flex; align-items: baseline; gap: 0.5rem;
  padding: 0.42rem 0.55rem; border-radius: 7px; border: 1px solid transparent;
  font-size: 0.84rem; line-height: 1.32; color: var(--ink, #1C1E21); text-decoration: none;
}
.topnav-menu-item:hover { background: var(--panel-soft, #FAF8F3); color: var(--accent, #1F5A92); }
.topnav-badge {
  flex: 0 0 auto; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em;
  padding: 0.1rem 0.38rem; border-radius: 4px;
  background: rgba(31, 90, 146, 0.1); color: var(--accent, #1F5A92);
}
.topnav-badge--lab { background: rgba(184, 74, 46, 0.1); color: var(--accent-warm, #B84A2E); }
.topnav-item-title { min-width: 0; overflow-wrap: anywhere; }
.topnav-search-btn {
  border-color: var(--line, #DDD7CB); background: var(--panel-soft, #FAF8F3); color: var(--ink, #1C1E21);
}
.topnav-search-btn kbd {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.72rem;
  padding: 0.05rem 0.32rem; border-radius: 4px; border: 1px solid var(--line, #DDD7CB);
  background: var(--panel, #FFFFFF); color: var(--ink, #1C1E21);
}
.topnav-lang { border-color: var(--line, #DDD7CB); font-weight: 600; color: var(--accent, #1F5A92); }
.topnav-link:focus-visible, .topnav-btn:focus-visible, .topnav-search-btn:focus-visible,
.topnav-lang:focus-visible, .topnav-menu-item:focus-visible {
  outline: 2.5px solid var(--accent-warm, #B84A2E); outline-offset: 2px;
}
@media (max-width: 920px) {
  h1, h2, h3, h4, .equation-anchor, .book-figure, #main-content, a[id^="e"] { scroll-margin-top: 112px; }
  .site-topbar { flex-wrap: wrap; gap: 0.38rem; padding: 0.48rem 0.75rem; }
  .site-topnav { gap: 0.36rem; }
  .topnav-menu,
  .topnav-dropdown[data-topnav-menu="labs"] > .topnav-menu {
    position: fixed; left: 12px; right: 12px; top: auto; width: auto;
    max-width: calc(100vw - 24px); max-height: min(68vh, 440px); overflow-y: auto; z-index: 90;
  }
}
@media (max-width: 639px) {
  .topnav-search-btn kbd { display: none; }
  .topnav-link, .topnav-btn, .topnav-search-btn, .topnav-lang { padding: 0.28rem 0.46rem; font-size: 0.81rem; }
}
@media print {
  .site-topbar, .omni-search-backdrop { display: none !important; }
}

/* Offline Site Search Modal (zero-CDN, mobile-friendly, matches SITE_CSS tokens) */
html.omni-search-open,
html.omni-search-open body {
  overflow: hidden;
}

.omni-search-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding: max(12px, 5vh) 10px 16px;
  background: rgba(15, 23, 42, 0.56);
  backdrop-filter: blur(4px);
  -webkit-backdrop-filter: blur(4px);
  box-sizing: border-box;
}

.omni-search-backdrop[hidden] {
  display: none !important;
}

.omni-search-dialog {
  width: min(720px, calc(100vw - 20px));
  max-height: min(82vh, 680px);
  display: flex;
  flex-direction: column;
  background: var(--card, var(--surface, #ffffff));
  color: var(--text, #0f172a);
  border: 1px solid var(--border, #dbe3ee);
  border-radius: 14px;
  box-shadow: 0 24px 64px rgba(15, 23, 42, 0.28);
  overflow: hidden;
  box-sizing: border-box;
}

.omni-search-header {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 12px 14px;
  border-bottom: 1px solid var(--border, #dbe3ee);
  flex-shrink: 0;
  background: var(--card, var(--surface, #ffffff));
}

.omni-search-input {
  flex: 1 1 auto;
  min-width: 0;
  font-size: 16px; /* Prevents iOS Safari auto-zoom on focus */
  line-height: 1.4;
  padding: 8px 10px;
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 8px;
  background: var(--bg, #f8fafc);
  color: var(--text, #0f172a);
  outline: none;
  box-sizing: border-box;
}

.omni-search-input:focus {
  border-color: var(--accent, #2563eb);
  box-shadow: 0 0 0 3px var(--accent-soft, rgba(37, 99, 235, 0.16));
}

.omni-search-clear,
.omni-search-close {
  flex: 0 0 auto;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.2;
  color: var(--muted, #475569);
  background: var(--bg, #f1f5f9);
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 7px;
  cursor: pointer;
}

.omni-search-clear:hover,
.omni-search-close:hover {
  color: var(--text, #0f172a);
  border-color: var(--accent, #2563eb);
}

.omni-search-chips {
  display: flex;
  align-items: center;
  flex-wrap: nowrap;
  gap: 6px;
  padding: 8px 14px;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  border-bottom: 1px solid var(--border, #e2e8f0);
  flex-shrink: 0;
  scrollbar-width: thin;
}

.omni-search-chip {
  flex: 0 0 auto;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 500;
  line-height: 1.25;
  color: var(--muted, #475569);
  background: transparent;
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 999px;
  cursor: pointer;
  white-space: nowrap;
}

.omni-search-chip:hover {
  border-color: var(--accent, #2563eb);
  color: var(--text, #0f172a);
}

.omni-search-chip.is-active {
  background: var(--accent, #2563eb);
  border-color: var(--accent, #2563eb);
  color: #ffffff;
}

.omni-search-status {
  padding: 6px 14px;
  font-size: 12px;
  color: var(--muted, #64748b);
  flex-shrink: 0;
  min-height: 18px;
}

.omni-search-results {
  flex: 1 1 auto;
  overflow-y: auto;
  overscroll-behavior: contain;
  padding: 4px 10px 12px;
  box-sizing: border-box;
}

.omni-search-item {
  display: block;
  padding: 10px 12px;
  margin-bottom: 6px;
  border: 1px solid transparent;
  border-radius: 10px;
  text-decoration: none;
  color: inherit;
  background: transparent;
  overflow-wrap: anywhere;
  word-break: break-word;
  transition: background-color 0.12s ease, border-color 0.12s ease;
}

.omni-search-item:hover,
.omni-search-item.is-active {
  background: var(--accent-soft, rgba(37, 99, 235, 0.08));
  border-color: var(--accent, rgba(37, 99, 235, 0.35));
}

.omni-search-meta {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 3px;
}

.omni-search-badge {
  display: inline-block;
  padding: 2px 7px;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.3;
  border-radius: 5px;
  color: var(--accent, #1d4ed8);
  background: var(--accent-soft, rgba(37, 99, 235, 0.12));
}

.omni-search-doc {
  font-size: 11px;
  color: var(--muted, #64748b);
}

.omni-search-title {
  font-size: 14px;
  font-weight: 600;
  line-height: 1.4;
  color: var(--text, #0f172a);
}

.omni-search-snippet {
  margin-top: 3px;
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--muted, #475569);
}

.omni-search-mark {
  background: rgba(250, 204, 21, 0.42);
  color: inherit;
  border-radius: 2px;
  padding: 0 2px;
}

.omni-search-empty {
  padding: 18px 12px;
  text-align: center;
  color: var(--muted, #64748b);
  font-size: 13px;
}

.omni-search-hint {
  margin: 0 0 12px;
}

.omni-search-quick {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
}

.omni-search-quick-btn {
  padding: 6px 12px;
  font-size: 12.5px;
  color: var(--text, #0f172a);
  background: var(--bg, #f1f5f9);
  border: 1px solid var(--border, #cbd5e1);
  border-radius: 999px;
  cursor: pointer;
}

.omni-search-quick-btn:hover {
  border-color: var(--accent, #2563eb);
  color: var(--accent, #2563eb);
}

.omni-search-footer {
  padding: 8px 14px;
  font-size: 11.5px;
  color: var(--muted, #64748b);
  border-top: 1px solid var(--border, #e2e8f0);
  flex-shrink: 0;
  text-align: center;
}

@media (max-width: 640px) {
  .omni-search-backdrop {
    padding: 8px 6px 12px;
  }

  .omni-search-dialog {
    width: calc(100vw - 12px);
    max-height: 88vh;
    border-radius: 12px;
  }

  .omni-search-header {
    padding: 10px;
  }

  .omni-search-chips {
    padding: 6px 10px;
  }

  .omni-search-footer {
    display: none;
  }
}
"""

WEB_MATH_FIT_JS = """(function () {
  "use strict";
  const MIN_SCALE = 0.76;
  const TARGET_TAG_GAP_PX = 16;
  const MIN_TAG_GAP_PX = 14;
  let fitScheduled = false;
  let fitPrinting = false;

  function syncScrollHint(container) {
    const atEnd = container.scrollLeft + container.clientWidth >= container.scrollWidth - 2;
    container.classList.toggle("math-scrolled-end", atEnd && container.scrollLeft > 0);
  }

  function measureLabeledEquation(svg) {
    let worst = null;
    for (const lblSvg of svg.querySelectorAll('svg[data-labels="true"]')) {
      const parentG = lblSvg.parentElement;
      const tblSvg = parentG ? parentG.querySelector(':scope > svg[data-table="true"]') : null;
      if (!tblSvg) continue;
      const bodyRect = tblSvg.getBoundingClientRect();
      const labelRect = lblSvg.getBoundingClientRect();
      if (bodyRect.width <= 0 || labelRect.width <= 0) continue;
      const gap = labelRect.left - bodyRect.right;
      if (!worst || gap < worst.gap) {
        worst = {tblSvg, lblSvg, bodyRect, labelRect, gap};
      }
    }
    if (worst) return worst;
    for (const row of svg.querySelectorAll('g[data-mml-node="mlabeledtr"]')) {
      const cells = Array.from(row.children).filter(el => el.getAttribute("data-mml-node") === "mtd");
      const rects = cells.map(c => c.getBoundingClientRect()).filter(r => r.width > 0);
      if (rects.length < 2) continue;
      rects.sort((a, b) => a.left - b.left);
      const labelRect = rects[rects.length - 1];
      const bodyLeft = Math.min(...rects.slice(0, -1).map(r => r.left));
      const bodyRight = Math.max(...rects.slice(0, -1).map(r => r.right));
      const bodyRect = {left: bodyLeft, right: bodyRight, width: bodyRight - bodyLeft};
      const gap = labelRect.left - bodyRect.right;
      if (!worst || gap < worst.gap) {
        worst = {tblSvg: null, lblSvg: null, bodyRect, labelRect, gap};
      }
    }
    return worst;
  }

  function restoreLabeledViewBoxes(svg) {
    for (const tblSvg of svg.querySelectorAll('svg[data-table="true"]')) {
      if (tblSvg.dataset.origViewBox) {
        tblSvg.setAttribute("viewBox", tblSvg.dataset.origViewBox);
      }
    }
  }

  function nudgeLabeledTableLeft(tblSvg, outerRect, shiftPx) {
    if (!tblSvg || shiftPx <= 0 || outerRect.height <= 0) return false;
    const vbAttr = tblSvg.getAttribute("viewBox");
    if (!vbAttr) return false;
    const parts = vbAttr.trim().split(/[\\s,]+/).map(Number);
    if (parts.length !== 4 || parts.some(v => !Number.isFinite(v)) || parts[3] <= 0) return false;
    if (!tblSvg.dataset.origViewBox) tblSvg.dataset.origViewBox = vbAttr;
    const unitsPerPx = parts[3] / outerRect.height;
    parts[0] = +(parts[0] + shiftPx * unitsPerPx).toFixed(2);
    tblSvg.setAttribute("viewBox", parts.join(" "));
    return true;
  }

  function fitWideDisplayMath() {
    if (fitPrinting) return 0;
    const containers = Array.from(document.querySelectorAll('mjx-container[display="true"]'));
    if (!containers.length) return 0;

    const items = [];
    for (const c of containers) {
      const svg = c.querySelector(":scope > svg");
      if (!svg) continue;
      const anchor = c.closest(".equation-anchor");
      if (anchor) delete anchor.dataset.stackedTag;
      c.style.removeProperty("font-size");
      svg.style.removeProperty("width");
      restoreLabeledViewBoxes(svg);
      c.classList.remove("math-scrollable", "math-scrolled-end");
      items.push({c, svg});
    }
    if (!items.length) return 0;

    const plans = [];
    const labeledItems = [];
    for (const {c, svg} of items) {
      const cs = getComputedStyle(c);
      const padX = parseFloat(cs.paddingLeft || 0) + parseFloat(cs.paddingRight || 0);
      const availW = c.clientWidth - padX;
      if (availW <= 40) continue;
      const labeled = measureLabeledEquation(svg);
      if (labeled) {
        const outerR = svg.getBoundingClientRect();
        const effW = Math.min(availW, outerR.width || availW);
        const leftGap0 = labeled.bodyRect.left - outerR.left;
        if (
          labeled.gap < TARGET_TAG_GAP_PX ||
          leftGap0 < -0.5 ||
          labeled.bodyRect.width > effW ||
          outerR.width > availW + 1 ||
          c.scrollWidth > c.clientWidth + 2
        ) {
          const neededW = Math.max(
            outerR.width,
            c.scrollWidth - padX,
            labeled.bodyRect.width + 2 * (labeled.labelRect.width + TARGET_TAG_GAP_PX)
          );
          const rawScale = (availW - 6) / Math.max(neededW, 1);
          const scale = Math.max(MIN_SCALE, Math.min(1, rawScale));
          plans.push({c, svg, scale, availW, isLabeled: true});
          labeledItems.push({c, svg, scale, availW});
        }
        continue;
      }
      let naturalW = svg.getBoundingClientRect().width;
      for (const child of svg.children) {
        const cw = child.getBoundingClientRect().width;
        if (cw > naturalW) naturalW = cw;
      }
      if (naturalW > availW + 1) {
        const rawScale = (availW - 4) / naturalW;
        const scale = Math.max(MIN_SCALE, Math.min(1, rawScale));
        plans.push({c, svg, scale, availW, isLabeled: false});
      }
    }

    for (const {c, scale} of plans) {
      c.style.setProperty("font-size", (scale * 100).toFixed(2) + "%", "important");
    }

    // Refine labeled equations (up to 2 passes + left-nudge / mobile scroll-width guard) so tag never collides.
    for (const item of labeledItems) {
      const {c, svg, availW} = item;
      let scale = item.scale;
      for (let pass = 0; pass < 2; pass++) {
        const afterOuter = svg.getBoundingClientRect();
        const after = measureLabeledEquation(svg);
        if (!after) break;
        const afterLeft = after.bodyRect.left - afterOuter.left;
        const afterOverflow = afterOuter.width > availW + 1 || c.scrollWidth > c.clientWidth + 2;
        if (after.gap >= MIN_TAG_GAP_PX && afterLeft >= -0.5 && !afterOverflow) break;
        if (scale > MIN_SCALE) {
          const denom = Math.max(
            afterOuter.width,
            after.bodyRect.width + 2 * after.labelRect.width,
            1
          );
          const targetSpan = afterOverflow ? availW - 6 : availW - 2 * TARGET_TAG_GAP_PX;
          const ratio = targetSpan / denom;
          const nextScale = Math.max(MIN_SCALE, Math.min(scale - 0.01, scale * ratio));
          if (nextScale < scale - 0.001) {
            scale = nextScale;
            c.style.setProperty("font-size", (scale * 100).toFixed(2) + "%", "important");
            continue;
          }
        }
        break;
      }
      const floorOuter = svg.getBoundingClientRect();
      const floorPair = measureLabeledEquation(svg);
      if (floorPair && floorPair.gap < MIN_TAG_GAP_PX) {
        const leftSlack = floorPair.bodyRect.left - floorOuter.left;
        const asymNeeded = floorPair.bodyRect.width + floorPair.labelRect.width + TARGET_TAG_GAP_PX + 8;
        if (floorPair.tblSvg && leftSlack > 6 && asymNeeded <= floorOuter.width + 1) {
          const shiftPx = Math.min(TARGET_TAG_GAP_PX - floorPair.gap, leftSlack - 6);
          if (shiftPx > 0.5) nudgeLabeledTableLeft(floorPair.tblSvg, floorOuter, shiftPx);
        } else {
          // Narrow viewport (e.g. mobile): expand SVG width so body and tag never overlap, enabling horizontal scroll.
          const minSvgW = Math.ceil(floorPair.bodyRect.width + 2 * (floorPair.labelRect.width + TARGET_TAG_GAP_PX));
          if (minSvgW > floorOuter.width + 1) {
            svg.style.width = minSvgW + "px";
          }
        }
      }
    }

    // Preserve MathJax's own label (including the assistive tree). If only
    // reserving the side columns causes overflow, show its tag on a second line.
    for (const {c, svg} of items) {
      const anchor = c.closest(".equation-anchor");
      const pair = anchor && measureLabeledEquation(svg);
      if (!pair || !pair.tblSvg || !/^eq-[0-9]+[a-z]?-[0-9]+[a-z]?$/.test(anchor.id)) continue;
      const width = c.clientWidth;
      if (width < 48 || c.scrollWidth <= width + 2 || pair.bodyRect.width > width - 14) continue;
      const oldWidth = svg.style.width;
      const oldBox = pair.tblSvg.getAttribute("viewBox");
      restoreLabeledViewBoxes(svg);
      anchor.dataset.stackedTag = "(" + anchor.id.slice(3) + ")";
      svg.style.width = (width - 6) + "px";
      const box = pair.tblSvg.getBoundingClientRect(), bounds = c.getBoundingClientRect();
      if (box.left < bounds.left || box.right > bounds.right) {
        delete anchor.dataset.stackedTag;
        svg.style.width = oldWidth;
        if (oldBox) pair.tblSvg.setAttribute("viewBox", oldBox);
      }
    }
    for (const {c} of items) {
      if (c.scrollWidth > c.clientWidth + 2) {
        c.classList.add("math-scrollable");
        if (!c.hasAttribute("tabindex")) c.setAttribute("tabindex", "0");
        if (!c.dataset.mathScrollBound) {
          c.dataset.mathScrollBound = "1";
          c.addEventListener("scroll", () => syncScrollHint(c), {passive: true});
        }
        syncScrollHint(c);
      }
    }
    return plans.length;
  }

  function scheduleFit() {
    if (fitScheduled || fitPrinting) return;
    fitScheduled = true;
    requestAnimationFrame(() => {
      fitScheduled = false;
      fitWideDisplayMath();
    });
  }

  window.fitWideDisplayMath = fitWideDisplayMath;
  window.addEventListener("resize", scheduleFit);
  document.addEventListener("toggle", (event) => {
    const target = event.target;
    if (target && target.tagName === "DETAILS" && target.open) scheduleFit();
  }, true);
  if (document.fonts && typeof document.fonts.addEventListener === "function") {
    document.fonts.addEventListener("loadingdone", scheduleFit);
  }
  window.addEventListener("beforeprint", () => {
    fitPrinting = true;
    for (const c of document.querySelectorAll('mjx-container[display="true"]')) {
      c.style.removeProperty("font-size");
      const svg = c.querySelector(":scope > svg");
      if (svg) {
        svg.style.removeProperty("width");
        restoreLabeledViewBoxes(svg);
      }
      c.classList.remove("math-scrollable", "math-scrolled-end");
    }
  });
  window.addEventListener("afterprint", () => {
    fitPrinting = false;
    scheduleFit();
  });

  const bootFit = () => {
    const mjx = window.MathJax;
    if (mjx && mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function") {
      mjx.startup.promise.then(scheduleFit, scheduleFit);
    } else {
      scheduleFit();
    }
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootFit, {once: true});
  } else {
    bootFit();
  }
})();"""

HEADING_HTML_RE = re.compile(r"<h([2-4])(\b[^>]*)>(.*?)</h\1>", re.S)
NUM_PREFIX_RE = re.compile(r"^(\d+[a-z]?(?:\.\d+)*)\b")
EXERCISE_H4_RE = re.compile(r"^(?:(?:练习|Exercise)\s+)?(E\d{2}[a-z]?-\d{2})(?=$|[\s：:（(—–-])", re.I)
ID_ATTR_RE = re.compile(r'\bid=(["\'])([^"\']+)\1')
TAG_NAME_RE = re.compile(r"</?([A-Za-z][A-Za-z0-9:-]*)")
WAV_LINK_RE = re.compile(r'<a\b[^>]*\bhref=(["\'])([^"\']+)\1[^>]*>(.*?)</a>', re.S | re.I)
DISPLAY_EQ_P_RE = re.compile(r"<p>(\s*\$\$(?:(?!\$\$|</?p\b).)*?\$\$\s*)</p>", re.S)
DISPLAY_EQ_ANY_RE = re.compile(r"\$\$(?:(?!\$\$).)*?\$\$", re.S)
EQ_TAG_RE = re.compile(r"\\tag\{(\d+[a-z]?-\d+[a-z]?)\}")
_EQ_TOKEN_PAT = r"(?:<code>(?:\(\d+[a-z]?-\d+[a-z]?\)|（\d+[a-z]?-\d+[a-z]?）)</code>|\(\d+[a-z]?-\d+[a-z]?\)|（\d+[a-z]?-\d+[a-z]?）)"
_EQ_TOKEN_RE = re.compile(
    r"(?P<code><code>)?(?:(?P<open_h>\()(?P<num_h>\d+[a-z]?-\d+[a-z]?)(?P<close_h>\))"
    r"|(?P<open_f>（)(?P<num_f>\d+[a-z]?-\d+[a-z]?)(?P<close_f>）))(?(code)</code>)"
)
_EQ_CONN_ZH_PAT = r"(?:[ \t]*(?:[,、，]|以及|与|和|及|至|到|～|~|–|—|-)[ \t]*|[ \t]+(?:and|or|to|through)\b[ \t]*)"
_EQ_CONN_EN_PAT = r"(?:[ \t]*,[ \t]+(?:and|or)\b[ \t]*|[ \t]+(?:and|or|to|through)\b[ \t]*|[ \t]*(?:,|&|–|—|~|～|-)[ \t]*)"
EQ_REF_ZH_RE = re.compile(rf"(公?式)([ \t]*)({_EQ_TOKEN_PAT}(?:{_EQ_CONN_ZH_PAT}{_EQ_TOKEN_PAT})*)")
EQ_REF_EN_RE = re.compile(rf"\b(Eqs?\.|Equations?)([ \t]*)({_EQ_TOKEN_PAT}(?:{_EQ_CONN_EN_PAT}{_EQ_TOKEN_PAT})*)")
STANDALONE_IMG_P_RE = re.compile(r"<p>\s*(<img\b[^>]*>)\s*</p>", re.S)
IMG_SRC_RE = re.compile(r'\bsrc=(["\'])(.*?)\1', re.I | re.S)
IMG_ALT_RE = re.compile(r'\balt=(["\'])(.*?)\1', re.I | re.S)
FIG_NUM_IN_SRC_RE = re.compile(r"fig(\d+)([a-z]?)_")
ALT_SUBFIG_ZH_RE = re.compile(r"^图[ \t]*(\d+-\d+)\b")
ALT_SUBFIG_EN_RE = re.compile(r"^(?:Fig\.?|Figure)[ \t]*(\d+-\d+)\b")
_FIG_TOKEN_PAT = r"\d+(?:[a-z](?![a-zA-Z])|-\d+)?(?!\d)(?!\.\d)"
_FIG_TOKEN_RE = re.compile(_FIG_TOKEN_PAT)
_FIG_NORM_RE = re.compile(r"^(\d+)([a-z]?)$")
_FIG_CONN_ZH_PAT = r"(?:[ \t]*(?:、|以及|与|和|及|至|到|～|~|–|—)[ \t]*|[ \t]+(?:and|or|to)\b[ \t]*)"
_FIG_CONN_EN_PLURAL_PAT = r"(?:[ \t]*,[ \t]+(?:and|or)\b[ \t]*|[ \t]+(?:and|or|to|through)\b[ \t]*|[ \t]*(?:,|&|–|—|~|～)[ \t]*)"
_FIG_CONN_EN_SING_PAT = r"(?:[ \t]+(?:and|or|to|through)\b[ \t]*|[ \t]*(?:&|–|—|~|～)[ \t]*)"
FIG_REF_ZH_RE = re.compile(rf"(图)([ \t]*)({_FIG_TOKEN_PAT}(?:{_FIG_CONN_ZH_PAT}{_FIG_TOKEN_PAT})*)")
FIG_REF_EN_RE = re.compile(
    rf"\b(?:(Figs\.|Figures)([ \t]*)({_FIG_TOKEN_PAT}(?:{_FIG_CONN_EN_PLURAL_PAT}{_FIG_TOKEN_PAT})*)"
    rf"|(Fig\.|Figure)([ \t]*)({_FIG_TOKEN_PAT}(?:{_FIG_CONN_EN_SING_PAT}{_FIG_TOKEN_PAT})*))"
)
THEAD_RE = re.compile(r"(<thead\b[^>]*>)(.*?)(</thead>)", re.S | re.I)
TH_NO_SCOPE_RE = re.compile(r"<th(?=[\s>])(?![^>]*\bscope=)([^>]*)>", re.S | re.I)
TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.S | re.I)
_LEADING_SUMMARY_RE = re.compile(
    r'^[ \t\r\n]*(<summary(?:\s(?:[^"\'<>]|"[^"]*"|\'[^\']*\')*)?>)(.*?)(</summary>)',
    re.S | re.I,
)
_CLASS_ATTR_RE = re.compile(r'\bclass=(["\'])(.*?)\1', re.S | re.I)
_QUOTED_ATTR_VAL_RE = re.compile(r'"[^"]*"|\'[^\']*\'')
_OPEN_ATTR_RE = re.compile(r'(?<![\w-])open(?=\s|=|/|>|$)', re.I)
_LANG_BAR_IN_DETAILS_RE = re.compile(r"^🌐 ", re.M)
_HINT_SUMMARY_RE = re.compile(
    r"💡|思路提示|常见误区|解题提示|提示(?=[：:（(\s]|与常见误区|$)|"
    r"\b(?:intuition\s+hint|common\s+pitfalls?|hints?)\b",
    re.I,
)
_SOLUTION_SUMMARY_RE = re.compile(
    r"✅|参考答案|参考解答|完整解答|解答(?=[：:（(\s]|$)|答案(?=[：:（(\s]|$)|"
    r"\b(?:reference\s+(?:answer|solution)|worked\s+solution|solutions?|answers?)\b",
    re.I,
)


def _inline_and_block_code_ranges(md_text: str) -> list[tuple[int, int]]:
    """Return merged (start, end) ranges for fenced/<pre>/<code> blocks and inline backticks."""
    blocks = _merge_ranges(code_block_ranges(md_text))
    ranges = list(blocks)
    cursor = 0
    for b_start, b_end in blocks + [(len(md_text), len(md_text))]:
        if cursor < b_start:
            segment = md_text[cursor:b_start]
            for m in INLINE_CODE_RE.finditer(segment):
                if m.group(2):
                    ranges.append((cursor + m.start(), cursor + m.end()))
        cursor = b_end
    return _merge_ranges(ranges)


def _safe_summary_math(raw_summary: str) -> str:
    """Escape '<' inside math spans within <summary> without disturbing HTML tags or code."""
    if "$" not in raw_summary:
        return raw_summary
    code_ranges = _tag_block_ranges(raw_summary, frozenset({"code", "pre"}))
    tag_spans = [(m.start(), m.end()) for m in HTML_TAG_RE.finditer(raw_summary)]
    masked = _mask_ranges(raw_summary, _merge_ranges(code_ranges + tag_spans))
    math_spans = _math_ranges(masked)
    if not math_spans:
        return raw_summary
    pieces: list[str] = []
    cursor = 0
    for start, end in math_spans:
        pieces.append(raw_summary[cursor:start])
        pieces.append(raw_summary[start:end].replace("<", r"\lt "))
        cursor = end
    pieces.append(raw_summary[cursor:])
    return "".join(pieces)


def _dedent_by_prefix(text: str, indent: str) -> str:
    """Strip up to ``indent`` leading whitespace from each line for <details> inside lists."""
    if not indent:
        return text
    width = len(indent)
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.startswith(indent):
            out.append(line[width:])
        else:
            stripped = 0
            while stripped < width and stripped < len(line) and line[stripped] in (" ", "\t"):
                stripped += 1
            out.append(line[stripped:])
    return "".join(out)


def render_markdown(text: str) -> str:
    """Render Markdown with full GitHub-Flavored <details> support (nested MD, MathJax, tables, code).

    Standard Python-Markdown leaves body text inside raw HTML ``<details>`` unparsed.
    This wrapper extracts balanced top-level ``<details>...</details>`` blocks outside
    fenced/raw/inline code, recursively renders their inner Markdown body through the
    shared math-shielded pipeline, and re-embeds them cleanly without ``<p>`` wrappers.
    """
    if "<details" not in text.lower():
        return _base_render_markdown(text)

    protected = _inline_and_block_code_ranges(text)
    p_starts = [a for a, _ in protected]
    p_ends = [b for _, b in protected]

    stack: list[tuple[int, int, str]] = []
    spans: list[tuple[int, int, int, int, str]] = []
    for match in HTML_TAG_RE.finditer(text):
        if _inside_sorted_ranges(p_starts, p_ends, match.start()):
            continue
        raw = match.group(0)
        if raw.startswith("<!--"):
            continue
        tag_m = TAG_NAME_RE.match(raw)
        if not tag_m or tag_m.group(1).lower() != "details":
            continue
        if raw.startswith("</"):
            if stack:
                open_start, open_end, open_tag = stack.pop()
                if not stack:
                    spans.append((open_start, open_end, match.start(), match.end(), open_tag))
        elif not raw.endswith("/>"):
            if not stack:
                line_start = text.rfind("\n", 0, match.start()) + 1
                if text[line_start:match.start()].strip():
                    continue
            stack.append((match.start(), match.end(), raw))

    if not spans:
        return _base_render_markdown(text)

    prefix = "@@DETAILBLOCK"
    while prefix in text:
        prefix += "X"

    rendered_blocks: list[str] = []
    outer_pieces: list[str] = []
    cursor = 0
    for idx, (open_start, open_end, close_start, close_end, open_tag) in enumerate(spans):
        line_start = text.rfind("\n", 0, open_start) + 1
        indent = text[line_start:open_start]
        inner = text[open_end:close_start]
        sum_m = _LEADING_SUMMARY_RE.match(inner)
        if sum_m:
            summary_html = f"{sum_m.group(1)}{_safe_summary_math(sum_m.group(2))}{sum_m.group(3)}"
            body_raw = inner[sum_m.end():]
        else:
            summary_html = ""
            body_raw = inner

        body_raw = _dedent_by_prefix(body_raw, indent).strip("\r\n")
        if body_raw.strip():
            # Prevent _strip_language_bar from removing a literal "🌐 " line inside a disclosure body.
            globe_token = None
            if _LANG_BAR_IN_DETAILS_RE.search(body_raw):
                globe_token = "@@DETAILGLOBE@@"
                while globe_token in body_raw:
                    globe_token = globe_token[:-2] + "X@@"
                body_raw = _LANG_BAR_IN_DETAILS_RE.sub(globe_token, body_raw)
            body_html = render_markdown(body_raw)
            if globe_token is not None:
                body_html = body_html.replace(globe_token, "🌐 ")
        else:
            body_html = ""

        parts = [open_tag]
        if summary_html:
            parts.append(summary_html)
        if body_html:
            parts.append(body_html)
        parts.append("</details>")
        rendered_blocks.append("\n".join(parts))

        token = f"{prefix}{idx}@@"
        outer_pieces.append(text[cursor:open_start])
        if indent:
            outer_pieces.append(token)
        else:
            outer_pieces.append(f"\n\n{token}\n\n")
        cursor = close_end

    outer_pieces.append(text[cursor:])
    outer_html = _base_render_markdown("".join(outer_pieces))

    token_group_p_re = re.compile(
        rf"<p>\s*((?:{re.escape(prefix)}\d+@@\s*)+)</p>"
    )
    token_bare_re = re.compile(rf"{re.escape(prefix)}(\d+)@@")
    outer_html = token_group_p_re.sub(
        lambda m: "\n".join(rendered_blocks[int(i)] for i in token_bare_re.findall(m.group(1))),
        outer_html,
    )
    outer_html = token_bare_re.sub(lambda m: rendered_blocks[int(m.group(1))], outer_html)
    return outer_html


def _classify_details_kind(existing_classes: list[str], summary_text: str) -> str | None:
    """Classify a content <details> block as 'hint', 'solution', or None (generic disclosure)."""
    cls_set = set(existing_classes)
    if cls_set & {"tutorial-hint", "tutorial-hint-box"}:
        return "hint"
    if cls_set & {"tutorial-solution", "tutorial-solution-box"}:
        return "solution"
    is_hint = bool(_HINT_SUMMARY_RE.search(summary_text))
    is_sol = bool(_SOLUTION_SUMMARY_RE.search(summary_text))
    if is_hint and not is_sol:
        return "hint"
    if is_sol:
        return "solution"
    if is_hint:
        return "hint"
    return None


def _update_details_open_tag(open_tag: str, add_classes: list[str], *, force_open: bool) -> str:
    """Merge ``add_classes`` into a ``<details ...>`` opening tag and optionally force ``open``."""
    inner = open_tag[len("<details"):-1]
    class_m = _CLASS_ATTR_RE.search(inner)
    if class_m:
        quote_ch = class_m.group(1)
        existing = class_m.group(2).split()
        merged = list(existing)
        for cls in add_classes:
            if cls not in merged:
                merged.append(cls)
        class_str = " ".join(merged)
        inner = inner[:class_m.start()] + f"class={quote_ch}{class_str}{quote_ch}" + inner[class_m.end():]
    elif add_classes:
        inner = f' class="{" ".join(add_classes)}"' + inner

    if force_open and not _OPEN_ATTR_RE.search(_QUOTED_ATTR_VAL_RE.sub("", inner)):
        inner = f"{inner} open"
    return f"<details{inner}>"


def enhance_details(
    html_body: str,
    *,
    force_open: bool = False,
    pdf_box_classes: bool = False,
) -> str:
    """Add semantic disclosure classes to content <details> blocks and optionally force ``open`` for PDF.

    Skips ``<details>`` inside ``<pre>``/``<code>``/``<script>``/``<style>`` as well as the
    navigation ``.sidebar-drawer`` element.
    """
    if "<details" not in html_body.lower():
        return html_body
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    edits: list[tuple[int, int, str]] = []
    for match in HTML_TAG_RE.finditer(html_body):
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            continue
        raw = match.group(0)
        if raw.startswith(("<!--", "</")) or raw.endswith("/>"):
            continue
        tag_m = TAG_NAME_RE.match(raw)
        if not tag_m or tag_m.group(1).lower() != "details":
            continue
        class_m = _CLASS_ATTR_RE.search(raw)
        existing_classes = class_m.group(2).split() if class_m else []
        if "sidebar-drawer" in existing_classes or "topnav-dropdown" in existing_classes:
            continue

        tail = html_body[match.end():]
        sum_m = _LEADING_SUMMARY_RE.match(tail)
        summary_text = strip_tags(sum_m.group(2)) if sum_m else ""
        kind = _classify_details_kind(existing_classes, summary_text)

        add_classes = ["tutorial-disclosure"]
        if kind == "hint":
            add_classes.append("tutorial-hint")
            if pdf_box_classes:
                add_classes.append("tutorial-hint-box")
        elif kind == "solution":
            add_classes.append("tutorial-solution")
            if pdf_box_classes:
                add_classes.append("tutorial-solution-box")

        updated = _update_details_open_tag(raw, add_classes, force_open=force_open)
        if updated != raw:
            edits.append((match.start(), match.end(), updated))

    if not edits:
        return html_body
    out: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        out.append(html_body[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(html_body[cursor:])
    return "".join(out)


def strip_tags(raw: str) -> str:
    return unescape(re.sub(r"<[^>]+>", "", raw)).strip()


def _collect_existing_ids(html_body: str) -> set[str]:
    return {m.group(2) for m in ID_ATTR_RE.finditer(html_body)}


def _tag_block_ranges(html_body: str, tag_names: frozenset[str]) -> list[tuple[int, int]]:
    """Return merged (start, end) ranges covering elements in ``tag_names`` and HTML comments."""
    stack: list[tuple[str, int]] = []
    ranges: list[tuple[int, int]] = []
    for match in HTML_TAG_RE.finditer(html_body):
        raw = match.group(0)
        if raw.startswith("<!--"):
            ranges.append((match.start(), match.end()))
            continue
        tag_match = TAG_NAME_RE.match(raw)
        if not tag_match:
            continue
        tag = tag_match.group(1).lower()
        if tag not in tag_names:
            continue
        if raw.startswith("</"):
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx][0] == tag:
                    _, start = stack[idx]
                    del stack[idx:]
                    ranges.append((start, match.end()))
                    break
        elif not raw.endswith("/>"):
            stack.append((tag, match.start()))
    ranges.extend((start, len(html_body)) for _, start in stack)
    return _merge_ranges(ranges)


def _mask_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    """Replace each (start, end) span with equal-length spaces, preserving newlines."""
    if not ranges:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in ranges:
        parts.append(text[cursor:start])
        parts.append(re.sub(r"[^\n]", " ", text[start:end]))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _overlaps_sorted_ranges(starts: list[int], ends: list[int], start: int, end: int) -> bool:
    idx = bisect_right(starts, start) - 1
    if idx >= 0 and ends[idx] > start:
        return True
    nxt = idx + 1
    if nxt < len(starts) and starts[nxt] < end:
        return True
    return False


def _prose_protected_ranges(html_body: str, *, include_code: bool = True) -> tuple[list[int], list[int]]:
    """Sorted (starts, ends) spans where prose auto-linking must never run."""
    tags = {"pre", "a", "audio", "figcaption", "script", "style", "summary", "h1", "h2", "h3", "h4", "h5", "h6"}
    if include_code:
        tags.add("code")
    block_ranges = _tag_block_ranges(html_body, frozenset(tags))
    tag_spans = [(m.start(), m.end()) for m in HTML_TAG_RE.finditer(html_body)]
    masked = _mask_ranges(html_body, _merge_ranges(block_ranges + tag_spans))
    math_spans = _math_ranges(masked)
    merged = _merge_ranges(block_ranges + tag_spans + math_spans)
    return [a for a, _ in merged], [b for _, b in merged]


def inject_audio_players(html_body: str, *, english: bool = False) -> str:
    """Append an inline accessible <audio controls preload="none"> player after every local .wav link."""
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    fallback = "Use the WAV link above to download." if english else "请使用上方 WAV 链接下载。"

    def add_player(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        href = unescape(match.group(2)).strip()
        parsed = urlsplit(href)
        if parsed.scheme or parsed.netloc or not parsed.path.lower().endswith(".wav"):
            return match.group(0)
        if html_body[match.end():match.end() + 24].lstrip().lower().startswith("<audio"):
            return match.group(0)
        raw_label = unescape(re.sub(r"<[^>]+>", "", match.group(3)))
        clean_label = re.sub(r"\s+", " ", raw_label).strip() or Path(parsed.path).name
        safe_href = escape(href, quote=True)
        safe_label = escape(clean_label, quote=True)
        return (
            f"{match.group(0)}"
            f'<audio class="audio-sample" controls preload="none" '
            f'aria-label="{safe_label}" src="{safe_href}">{fallback}</audio>'
        )

    return WAV_LINK_RE.sub(add_player, html_body)


def anchor_numbered_equations(html_body: str) -> tuple[str, set[str]]:
    """Anchor every display equation carrying \\tag{c-k} with unique id="eq-c-k"."""
    existing_ids = _collect_existing_ids(html_body)
    anchored_ids: set[str] = set()

    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def anchor_p(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        formula = match.group(1)
        tag_m = EQ_TAG_RE.search(formula)
        if not tag_m:
            return match.group(0)
        eq_id = f"eq-{tag_m.group(1)}"
        if eq_id in existing_ids:
            return match.group(0)
        existing_ids.add(eq_id)
        anchored_ids.add(eq_id)
        return f'<p id="{eq_id}" class="equation-anchor">{formula}</p>'

    html_body = DISPLAY_EQ_P_RE.sub(anchor_p, html_body)

    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    tag_spans = [(m.start(), m.end()) for m in HTML_TAG_RE.finditer(html_body)]
    blocked = _merge_ranges(code_ranges + tag_spans)
    b_starts = [a for a, _ in blocked]
    b_ends = [b for _, b in blocked]

    def anchor_embedded(match: re.Match) -> str:
        if _inside_sorted_ranges(b_starts, b_ends, match.start()):
            return match.group(0)
        formula = match.group(0)
        tag_m = EQ_TAG_RE.search(formula)
        if not tag_m:
            return formula
        eq_id = f"eq-{tag_m.group(1)}"
        if eq_id in existing_ids:
            return formula
        existing_ids.add(eq_id)
        anchored_ids.add(eq_id)
        return f'<span id="{eq_id}" class="equation-anchor">{formula}</span>'

    html_body = DISPLAY_EQ_ANY_RE.sub(anchor_embedded, html_body)
    return html_body, anchored_ids


def link_equation_references(
    html_body: str,
    eq_ids: set[str] | dict[str, str],
    *,
    english: bool = False,
) -> str:
    """Auto-link single and chained prose equation citations (including fullwidth parens) to #eq-c-k."""
    if not eq_ids:
        return html_body
    p_starts, p_ends = _prose_protected_ranges(html_body, include_code=True)
    nc_starts, nc_ends = _prose_protected_ranges(html_body, include_code=False)
    pattern = EQ_REF_EN_RE if english else EQ_REF_ZH_RE
    is_map = isinstance(eq_ids, dict)

    def resolve_target(eq_id: str) -> str | None:
        if is_map:
            return eq_ids.get(eq_id)
        return eq_id if eq_id in eq_ids else None

    def repl(match: re.Match) -> str:
        prefix = match.group(1)
        sep = match.group(2)
        chain = match.group(3)
        if _overlaps_sorted_ranges(p_starts, p_ends, match.start(1), match.end(1)):
            return match.group(0)
        if sep and _overlaps_sorted_ranges(p_starts, p_ends, match.start(2), match.end(2)):
            return match.group(0)

        chain_abs = match.start(3)
        tokens = list(_EQ_TOKEN_RE.finditer(chain))
        if not tokens:
            return match.group(0)

        if len(tokens) == 1:
            tok = tokens[0]
            num = tok.group("num_h") or tok.group("num_f")
            open_p = tok.group("open_h") or tok.group("open_f")
            close_p = tok.group("close_h") or tok.group("close_f")
            target = resolve_target(f"eq-{num}")
            if target is None:
                return match.group(0)
            tok_s, tok_e = chain_abs + tok.start(), chain_abs + tok.end()
            if tok.group("code"):
                if _overlaps_sorted_ranges(nc_starts, nc_ends, tok_s + 6, tok_e - 7):
                    return match.group(0)
            else:
                if _overlaps_sorted_ranges(p_starts, p_ends, match.start(), match.end()):
                    return match.group(0)
            label = f"{prefix}{open_p}{num}{close_p}" if open_p == "（" else f"{prefix} ({num})"
            return f'<a class="eq-ref" href="#{target}">{label}</a>'

        out: list[str] = [prefix, sep]
        cursor = 0
        any_linked = False
        for tok in tokens:
            if tok.start() > cursor:
                if _overlaps_sorted_ranges(p_starts, p_ends, chain_abs + cursor, chain_abs + tok.start()):
                    out.append(chain[cursor:])
                    cursor = len(chain)
                    break
                out.append(chain[cursor:tok.start()])
            tok_s, tok_e = chain_abs + tok.start(), chain_abs + tok.end()
            if tok.group("code"):
                chk_s, chk_e, span_s, span_e = nc_starts, nc_ends, tok_s + 6, tok_e - 7
            else:
                chk_s, chk_e, span_s, span_e = p_starts, p_ends, tok_s, tok_e
            num = tok.group("num_h") or tok.group("num_f")
            open_p = tok.group("open_h") or tok.group("open_f")
            close_p = tok.group("close_h") or tok.group("close_f")
            target = resolve_target(f"eq-{num}")
            if target is not None and not _overlaps_sorted_ranges(chk_s, chk_e, span_s, span_e):
                out.append(f'<a class="eq-ref" href="#{target}">{open_p}{num}{close_p}</a>')
                any_linked = True
            else:
                out.append(tok.group(0))
            cursor = tok.end()
        if cursor < len(chain):
            out.append(chain[cursor:])
        return "".join(out) if any_linked else match.group(0)

    return pattern.sub(repl, html_body)


def wrap_and_anchor_figures(html_body: str, *, english: bool = False) -> tuple[str, dict[str, str]]:
    """Wrap numbered figure paragraphs in <figure id="fig-N" class="book-figure"> with <figcaption>."""
    existing_ids = _collect_existing_ids(html_body)
    fig_map: dict[str, str] = {}
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    zoom_title = "Open full-size figure" if english else "点击查看原尺寸图"

    def wrap_fig(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        img_tag = match.group(1)
        src_m = IMG_SRC_RE.search(img_tag)
        if not src_m:
            return match.group(0)
        src = unescape(src_m.group(2))
        num_m = FIG_NUM_IN_SRC_RE.search(src)
        if not num_m:
            return match.group(0)
        fig_num_key = f"{int(num_m.group(1))}{num_m.group(2)}"
        fig_id = f"fig-{fig_num_key}"
        id_attr = ""
        if fig_id not in existing_ids:
            existing_ids.add(fig_id)
            id_attr = f' id="{fig_id}"'
            fig_map[fig_num_key] = fig_id
        alt_m = IMG_ALT_RE.search(img_tag)
        alt_text = unescape(alt_m.group(2)).strip() if alt_m else ""
        if id_attr and alt_text:
            sub_m = (ALT_SUBFIG_EN_RE if english else ALT_SUBFIG_ZH_RE).match(alt_text)
            if sub_m and sub_m.group(1) not in fig_map:
                fig_map[sub_m.group(1)] = fig_id
        safe_src = escape(src, quote=True)
        caption_html = f"<figcaption>{escape(alt_text)}</figcaption>" if alt_text else ""
        return (
            f'<figure{id_attr} class="book-figure">'
            f'<a class="figure-original" href="{safe_src}" title="{zoom_title}">{img_tag}</a>'
            f"{caption_html}</figure>"
        )

    html_body = STANDALONE_IMG_P_RE.sub(wrap_fig, html_body)
    return html_body, fig_map


def link_figure_references(html_body: str, fig_map: dict[str, str], *, english: bool = False) -> str:
    """Auto-link single, plural, and chained prose figure mentions to #fig-N outside code/links/captions/math."""
    if not fig_map:
        return html_body
    p_starts, p_ends = _prose_protected_ranges(html_body)

    def link_chain(match: re.Match, prefix: str, sep: str, chain: str, chain_abs: int) -> str:
        if _overlaps_sorted_ranges(p_starts, p_ends, match.start(), match.end()):
            return match.group(0)
        tokens = list(_FIG_TOKEN_RE.finditer(chain))
        if not tokens:
            return match.group(0)
        if len(tokens) == 1:
            raw_key = tokens[0].group(0)
            norm_m = _FIG_NORM_RE.match(raw_key)
            norm_key = f"{int(norm_m.group(1))}{norm_m.group(2)}" if norm_m else raw_key
            fig_id = fig_map.get(norm_key)
            if not fig_id:
                return match.group(0)
            return f'<a class="fig-ref" href="#{fig_id}">{match.group(0)}</a>'

        out: list[str] = [prefix, sep]
        cursor = 0
        any_linked = False
        for tok in tokens:
            if tok.start() > cursor:
                out.append(chain[cursor:tok.start()])
            raw_key = tok.group(0)
            norm_m = _FIG_NORM_RE.match(raw_key)
            norm_key = f"{int(norm_m.group(1))}{norm_m.group(2)}" if norm_m else raw_key
            fig_id = fig_map.get(norm_key)
            if fig_id:
                out.append(f'<a class="fig-ref" href="#{fig_id}">{raw_key}</a>')
                any_linked = True
            else:
                out.append(raw_key)
            cursor = tok.end()
        if cursor < len(chain):
            out.append(chain[cursor:])
        return "".join(out) if any_linked else match.group(0)

    if english:
        def repl_en(match: re.Match) -> str:
            if match.group(1) is not None:
                return link_chain(match, match.group(1), match.group(2), match.group(3), match.start(3))
            return link_chain(match, match.group(4), match.group(5), match.group(6), match.start(6))

        return FIG_REF_EN_RE.sub(repl_en, html_body)

    def repl_zh(match: re.Match) -> str:
        return link_chain(match, match.group(1), match.group(2), match.group(3), match.start(3))

    return FIG_REF_ZH_RE.sub(repl_zh, html_body)


def enhance_tables(html_body: str, *, english: bool = False) -> str:
    """Add scope='col' on <thead> <th> cells and wrap every <table> in an accessible .table-wrap region."""
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def add_thead_scope(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        inner = TH_NO_SCOPE_RE.sub(r'<th scope="col"\1>', match.group(2))
        return f"{match.group(1)}{inner}{match.group(3)}"

    html_body = THEAD_RE.sub(add_thead_scope, html_body)

    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    base_label = "Data table" if english else "数据表"
    ordinal = 0

    def plain_header(markup: str) -> str:
        text = unescape(re.sub(r"<[^>]+>", "", markup))
        text = re.sub(r"(?<!\\)\$[^$]+(?<!\\)\$", "", text)
        return " ".join(text.split())

    def wrap_table(match: re.Match) -> str:
        nonlocal ordinal
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        preceding = html_body[max(0, match.start() - 160):match.start()]
        if re.search(r'<div\b[^>]*class="[^"]*\btable-wrap\b[^"]*"[^>]*>\s*$', preceding):
            return match.group(0)
        ordinal += 1
        table_html = match.group(0)
        row_m = re.search(r"<tr\b[^>]*>(.*?)</tr>", table_html, re.S | re.I)
        headers = re.findall(r"<th\b[^>]*>(.*?)</th>", row_m.group(1), re.S | re.I) if row_m else []
        labels = [lbl for lbl in (plain_header(h) for h in headers) if lbl]
        ctx = " / ".join(labels[:2])
        if ctx:
            aria = f"{base_label} {ordinal} ({ctx})" if english else f"{base_label} {ordinal}（{ctx}）"
        else:
            aria = f"{base_label} {ordinal}"
        return (
            f'<div class="table-wrap" tabindex="0" role="region" '
            f'aria-label="{escape(aria, quote=True)}">{table_html}</div>'
        )

    return TABLE_RE.sub(wrap_table, html_body)


def heading_id_for(level: int, inner_html: str, seen: Counter, used_ids: set[str] | None = None) -> str:
    plain = strip_tags(inner_html)
    if level == 4:
        ex_m = EXERCISE_H4_RE.match(plain)
        if ex_m:
            ex_id = ex_m.group(1).lower()
            if used_ids is None or ex_id not in used_ids:
                seen[ex_id] += 1
                if used_ids is not None:
                    used_ids.add(ex_id)
                return ex_id
            base = f"{ex_id}-heading"
            seen[base] += 1
            cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
            while used_ids is not None and cand in used_ids:
                seen[base] += 1
                cand = f"{base}-{seen[base]}"
            if used_ids is not None:
                used_ids.add(cand)
            return cand
    m = NUM_PREFIX_RE.match(plain)
    if m:
        base = "sec-" + m.group(1).replace(".", "-")
    else:
        slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", plain).strip("-").lower()
        base = f"h{level}-{slug[:36]}" if slug else f"h{level}-section"
    seen[base] += 1
    cand = base if seen[base] == 1 else f"{base}-{seen[base]}"
    while used_ids is not None and cand in used_ids:
        seen[base] += 1
        cand = f"{base}-{seen[base]}"
    if used_ids is not None:
        used_ids.add(cand)
    return cand


def assign_heading_ids(html_body: str) -> tuple[str, list[tuple[int, str, str]]]:
    seen: Counter = Counter()
    used_ids = _collect_existing_ids(html_body)
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    toc: list[tuple[int, str, str]] = []

    def repl(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        level = int(match.group(1))
        attrs = match.group(2)
        inner = match.group(3)
        plain = strip_tags(inner)
        existing_m = ID_ATTR_RE.search(attrs)
        if existing_m:
            hid = existing_m.group(2)
            toc.append((level, hid, plain))
            return match.group(0)
        hid = heading_id_for(level, inner, seen, used_ids)
        toc.append((level, hid, plain))
        return f'<h{level} id="{hid}"{attrs}>{inner}</h{level}>'

    updated = HEADING_HTML_RE.sub(repl, html_body)
    return updated, toc


def enhance_body_html(html_body: str, *, english: bool = False) -> tuple[str, list[tuple[int, str, str]]]:
    """Run all site HTML enhancements (disclosures, audio, equations, figures, tables, heading/exercise IDs)."""
    html_body = enhance_details(html_body, force_open=False, pdf_box_classes=False)
    html_body = inject_audio_players(html_body, english=english)
    html_body, eq_ids = anchor_numbered_equations(html_body)
    html_body = link_equation_references(html_body, eq_ids, english=english)
    html_body, fig_map = wrap_and_anchor_figures(html_body, english=english)
    html_body = link_figure_references(html_body, fig_map, english=english)
    html_body = enhance_tables(html_body, english=english)
    html_body, toc = assign_heading_ids(html_body)
    return html_body, toc


def load_course_home(course_home_dir: Path) -> tuple[str, str, str] | None:
    """Load optional (html_fragment, home_css, home_js) for the interactive course landing page."""
    index_path = course_home_dir / "index.html"
    if not index_path.is_file():
        return None
    html_fragment = index_path.read_text(encoding="utf-8")
    css_path = course_home_dir / "home.css"
    js_path = course_home_dir / "home.js"
    home_css = css_path.read_text(encoding="utf-8") if css_path.is_file() else ""
    home_js = js_path.read_text(encoding="utf-8") if js_path.is_file() else ""
    return html_fragment, home_css, home_js


def rewrite_links_for_site(html_body: str, manifest: dict, *, in_research: bool = False) -> str:
    chapter_map = {ch["file"]: ch["html"] for ch in manifest["chapters"] if ch.get("authored")}
    research_map = {hb["file"]: hb["html"] for hb in manifest["research_handbooks"] if hb.get("authored")}

    def fix_href(match: re.Match) -> str:
        attr, quote_ch, href = match.group(1), match.group(2), match.group(3)
        if href.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        base, frag = (href.split("#", 1) + [""])[:2]
        frag_part = f"#{frag}" if frag else ""
        if not in_research:
            if base in chapter_map:
                return f'{attr}={quote_ch}{chapter_map[base]}{frag_part}{quote_ch}'
            if base.startswith("chapters/") and base[len("chapters/"):] in chapter_map:
                return f'{attr}={quote_ch}{chapter_map[base[len("chapters/"):]]}{frag_part}{quote_ch}'
            if base == "../codes/chapters/ch00/research/README.md":
                return f'{attr}={quote_ch}research/index.html{frag_part}{quote_ch}'
            if base.startswith("../codes/chapters/ch00/research/"):
                fname = Path(base).name
                if fname in research_map:
                    return f'{attr}={quote_ch}research/{research_map[fname]}{frag_part}{quote_ch}'
        else:
            if base in research_map:
                return f'{attr}={quote_ch}{research_map[base]}{frag_part}{quote_ch}'
            if base.startswith("../../../../chapters/"):
                fname = Path(base).name
                if fname in chapter_map:
                    return f'{attr}={quote_ch}../{chapter_map[fname]}{frag_part}{quote_ch}'
            if base.startswith("../../../../"):
                return f'{attr}={quote_ch}../../{base[len("../../../../"):]}{frag_part}{quote_ch}'
            if base.startswith("../../../"):
                return f'{attr}={quote_ch}../../codes/{base[len("../../../"):]}{frag_part}{quote_ch}'
            if base.startswith("../../"):
                return f'{attr}={quote_ch}../../codes/chapters/{base[len("../../"):]}{frag_part}{quote_ch}'
            if base.startswith("../"):
                return f'{attr}={quote_ch}../../codes/chapters/ch00/{base[len("../"):]}{frag_part}{quote_ch}'
        return match.group(0)

    return re.sub(r'(href|src)=(["\'])([^"\']+)\2', fix_href, html_body)


def render_sidebar(manifest: dict, current_html: str, toc: list[tuple[int, str, str]], *, in_research: bool = False) -> str:
    prefix = "../" if in_research else ""
    parts_html = [
        f'<a class="brand" href="{prefix}index.html">{escape(manifest["short_title_zh"])}</a>',
        '<p class="brand-sub">双语完整版 · 零 GPU 教学实验台 · 信息截止 2026-12-15</p>',
        '<details class="sidebar-drawer" open>',
        '<summary class="sidebar-toggle">章节目录与实验导航</summary>',
        '<nav class="sidebar-nav" aria-label="章节与实验导航">',
    ]
    current_part = None
    in_list = False
    for ch in manifest["chapters"]:
        if ch["part_zh"] != current_part:
            if in_list:
                parts_html.append("</ul>")
            current_part = ch["part_zh"]
            parts_html.append(f'<div class="nav-part">{escape(current_part)}</div><ul class="nav-list">')
            in_list = True
        if ch.get("authored"):
            active = (not in_research) and (ch["html"] == current_html)
            cls = ' class="active"' if active else ""
            parts_html.append(f'<li><a href="{prefix}{ch["html"]}"{cls}>{escape(ch["title_zh"])}</a>')
            if active and toc:
                parts_html.append('<ul class="toc-sub">')
                for level, hid, label in toc:
                    if level <= 3:
                        parts_html.append(f'<li><a href="#{hid}">{escape(label)}</a></li>')
                parts_html.append("</ul>")
            parts_html.append("</li>")
        else:
            parts_html.append(f'<li><span class="nav-planned">{escape(ch["title_zh"])}（规划中）</span></li>')
    if in_list:
        parts_html.append("</ul>")

    parts_html.append('<div class="nav-part">Layer-2 源码复现手册</div><ul class="nav-list">')
    for hb in manifest["research_handbooks"]:
        if hb.get("authored"):
            active = in_research and (hb["html"] == current_html)
            cls = ' class="active"' if active else ""
            href = hb["html"] if in_research else f'research/{hb["html"]}'
            parts_html.append(f'<li><a href="{href}"{cls}>{escape(hb["title_zh"])}</a></li>')
        else:
            parts_html.append(f'<li><span class="nav-planned">{escape(hb["title_zh"])}（规划中）</span></li>')
    parts_html.append("</ul>")

    parts_html.append('<div class="nav-part">免安装浏览器实验室</div><ul class="nav-list">')
    for lab in manifest["browser_labs"]:
        if lab.get("authored"):
            lab_prefix = "../../" if in_research else "../"
            parts_html.append(f'<li><a href="{lab_prefix}{lab["file"]}">{escape(lab["title_zh"])}</a></li>')
    parts_html.append("</ul>")
    parts_html.append("</nav></details>")
    return "\n".join(parts_html)



def _topnav_hb_code(hb: dict, idx: int) -> str:
    raw = str(hb.get("id") or "").strip().upper()
    if raw.startswith("HB-"):
        return raw
    if raw.startswith("HB") and raw[2:].isdigit():
        return f"HB-{int(raw[2:]):02d}"
    return f"HB-{idx:02d}"


def _topnav_label(item: dict, *, english: bool, fallback: str) -> str:
    if english:
        val = str(item.get("title_en") or "").strip()
        if val and not re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", val):
            return val
        return fallback
    return str(item.get("title_zh") or item.get("title") or fallback).strip()


def render_topbar(
    manifest: dict,
    current_html: str = "",
    *,
    in_research: bool = False,
    counterpart_rel: str = "../site_en/index.html",
    english: bool = False,
) -> str:
    """Render sticky primary top-bar navigation (HB-00..07, Lab 1-6, Search, 3-Track, Glossary, Lang)."""
    prefix = "../" if in_research else ""
    lab_prefix = "../../" if in_research else "../"
    lab_query = "?lang=en" if english else ""

    if english:
        nav_aria = "Primary navigation"
        home_label = "Home"
        tracks_label = "3-Track Guide"
        quick_label = "15-Min Start"
        hb_trigger = "Handbooks (HB-00-07)"
        hb_aria = "Research handbooks menu"
        lab_trigger = "Browser Labs (Lab 1-6)"
        lab_aria = "Interactive browser labs menu"
        glossary_label = "Glossary"
        search_label = "Search"
        search_aria = "Open offline full-text search (shortcut / or Ctrl+K)"
        lang_text = "ZH"
        lang_attr = "zh-CN"
        lang_aria = "Switch to Chinese edition"
    else:
        nav_aria = "主导航"
        home_label = "首页"
        tracks_label = "三轨入口"
        quick_label = "15min 上手"
        hb_trigger = "实战手册 (HB-00–07)"
        hb_aria = "实战研究手册菜单"
        lab_trigger = "浏览器实验 (Lab 1–6)"
        lab_aria = "免安装浏览器实验室菜单"
        glossary_label = "术语表"
        search_label = "全文搜索"
        search_aria = "打开离线全文搜索 (快捷键 / 或 Ctrl+K)"
        lang_text = "EN"
        lang_attr = "en"
        lang_aria = "切换到英文版"

    def _is_active(target_name: str, *, expect_research: bool = False) -> str:
        if expect_research == in_research and current_html == target_name:
            return ' aria-current="page"'
        return ""

    hb_items: list[str] = []
    for idx, hb in enumerate(manifest.get("research_handbooks", [])):
        if not hb.get("authored"):
            continue
        hb_html = str(hb["html"])
        href = hb_html if in_research else f"research/{hb_html}"
        code = _topnav_hb_code(hb, idx)
        title = _topnav_label(hb, english=english, fallback=code)
        title = re.sub(rf"^{re.escape(code)}\s*[·:：—–-]?\s*", "", title, flags=re.I) or title
        active_attr = _is_active(hb_html, expect_research=True)
        hb_items.append(
            f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}"{active_attr}>'
            f'<span class="topnav-badge">{escape(code)}</span>'
            f'<span class="topnav-item-title">{escape(title)}</span></a>'
        )

    lab_items: list[str] = []
    for idx, lab in enumerate(manifest.get("browser_labs", []), start=1):
        if lab.get("authored") is False:
            continue
        lab_file = str(lab["file"]).lstrip("/")
        href = f"{lab_prefix}{lab_file}{lab_query}"
        code = f"Lab {idx}"
        title = _topnav_label(lab, english=english, fallback=code)
        title = re.sub(rf"^(?:Lab\s*0?{idx}|实验室\s*0?{idx})\s*[·:：—–-]?\s*", "", title, flags=re.I) or title
        lab_items.append(
            f'<a class="topnav-menu-item" role="menuitem" href="{escape(href)}">'
            f'<span class="topnav-badge topnav-badge--lab">{escape(code)}</span>'
            f'<span class="topnav-item-title">{escape(title)}</span></a>'
        )

    home_href = f"{prefix}index.html"
    tracks_href = f"{prefix}index.html#course-three-tracks"
    quick_href = f"{prefix}00a_quickstart.html"
    glossary_href = (
        f"{lab_prefix}docs/glossary.md#english"
        if english
        else f"{lab_prefix}docs/glossary.md"
    )

    return (
        '<header class="site-topbar">'
        f'<nav class="site-topnav" aria-label="{escape(nav_aria)}">'
        '<div class="topnav-links">'
        f'<a class="topnav-link" href="{escape(home_href)}"{_is_active("index.html")}>'
        f'<span>{escape(home_label)}</span></a>'
        f'<a class="topnav-link" href="{escape(tracks_href)}">'
        f'<span>{escape(tracks_label)}</span></a>'
        f'<a class="topnav-link" href="{escape(quick_href)}"{_is_active("00a_quickstart.html")}>'
        f'<span>{escape(quick_label)}</span></a>'
        '<details class="topnav-dropdown" data-topnav-menu="handbooks">'
        f'<summary class="topnav-btn" aria-label="{escape(hb_aria)}">'
        f'<span>{escape(hb_trigger)}</span></summary>'
        '<div class="topnav-menu" role="menu">'
        + "".join(hb_items)
        + "</div></details>"
        '<details class="topnav-dropdown" data-topnav-menu="labs">'
        f'<summary class="topnav-btn" aria-label="{escape(lab_aria)}">'
        f'<span>{escape(lab_trigger)}</span></summary>'
        '<div class="topnav-menu" role="menu">'
        + "".join(lab_items)
        + "</div></details>"
        f'<a class="topnav-link" href="{escape(glossary_href)}">'
        f'<span>{escape(glossary_label)}</span></a>'
        "</div>"
        '<div class="topnav-actions">'
        '<button type="button" class="topnav-search-btn" data-open-omni-search '
        f'aria-label="{escape(search_aria)}" aria-haspopup="dialog">'
        f'<span>{escape(search_label)}</span> <kbd>/</kbd></button>'
        f'<a class="topnav-lang" href="{escape(counterpart_rel)}" '
        f'lang="{escape(lang_attr)}" hreflang="{escape(lang_attr)}" '
        f'aria-label="{escape(lang_aria)}">{escape(lang_text)}</a>'
        "</div></nav></header>"
    )


def site_source_digest(manifest: dict) -> str:
    h = hashlib.sha256()
    paths = [
        ROOT / "scripts" / "book_manifest.json",
        ROOT / "scripts" / "build_site.py",
        ROOT / "scripts" / "build_markdown_helpers.py",
        ROOT / "scripts" / "site_search.py",
        ROOT / "docs" / "glossary.md",
        INLINE_LAYOUT_PATH,
    ]
    for name in COURSE_HOME_FILES:
        candidate = COURSE_HOME_ROOT / name
        if candidate.is_file():
            paths.append(candidate)
    for ch in authored_chapters(manifest):
        paths.append(SRC / ch["file"])
    for hb in authored_research(manifest):
        paths.append(RESEARCH_SRC / hb["file"])
    paths.extend(publication_assets(ROOT, manifest, english=False))
    for p in paths:
        h.update(p.relative_to(ROOT).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def render_page(
    *,
    title: str,
    body_html: str,
    sidebar_html: str,
    breadcrumb_label: str,
    digest: str,
    en_counterpart_rel: str = "../site_en/index.html",
    pager_html: str = "",
    in_research: bool = False,
    course_home: tuple[str, str, str] | None = None,
    site_title: str = "全模态与语音语言模型教程",
    topbar_html: str | None = None,
) -> str:
    prefix = "../" if in_research else ""
    mathjax_local = f"{prefix}../scripts/vendor/mathjax-3.2.2/tex-svg.js"
    inline_js = INLINE_LAYOUT_PATH.read_text(encoding="utf-8")
    body_class = ""
    course_html = ""
    extra_css = ""
    course_script_tag = ""
    if course_home is not None:
        course_html, home_css, home_js = course_home
        body_class = ' class="course-page"'
        if home_css:
            extra_css = "\n" + home_css
        if home_js:
            course_script_tag = f"\n<script>{home_js}</script>"
        if re.search(r"<h1\b", course_html, re.I):
            body_html = re.sub(r"<h1(\b[^>]*>.*?)</h1>", r"<h2\1</h2>", body_html, count=1, flags=re.S)
    if topbar_html is None:
        topbar_html = render_topbar(
            load_manifest(),
            in_research=in_research,
            counterpart_rel=en_counterpart_rel,
            english=False,
        )
    main_open = '<main class="main">' if course_home is not None else '<main class="main" id="main-content" tabindex="-1">'
    content_open = '<div id="main-content" class="content" tabindex="-1">' if course_home is not None else '<div class="content">'
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="tutorial-source-digest" content="{digest}">
<title>{escape(title)} · {escape(site_title)}</title>
<style>{SITE_CSS}{extra_css}</style>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [["$", "$"], ["\\\\(", "\\\\)"]], displayMath: [["$$", "$$"]] }},
  svg: {{ fontCache: "global" }},
  startup: {{
    pageReady: function () {{
      return MathJax.startup.defaultPageReady().then(function () {{
        if (window.OmniTutorialLayout) window.OmniTutorialLayout.apply();
        if (window.fitWideDisplayMath) window.fitWideDisplayMath();
      }});
    }}
  }}
}};
</script>
<script defer src="{mathjax_local}"></script>
</head>
<body{body_class}>
<a class="skip-link" href="#main-content">跳至正文</a>
<div class="layout">
  <aside class="sidebar" aria-label="全书目录导航">
    {sidebar_html}
  </aside>
  <script>(function(){{if(window.matchMedia&&window.matchMedia("(max-width: 920px)").matches){{var d=document.querySelector(".sidebar-drawer");if(d)d.removeAttribute("open");}}}})();</script>
  <div class="page-col">
  {topbar_html}
  {main_open}
    {course_html}
    <nav class="breadcrumb" aria-label="当前位置">
      <span><a href="{prefix}index.html">首页</a> / {escape(breadcrumb_label)}</span>
      <span class="lang-pill">
        <a href="{escape(en_counterpart_rel)}" lang="en" hreflang="en">English</a>
        <a href="{prefix}../dist/omni-lm-tutorial.pdf">下载合订本 PDF</a>
      </span>
    </nav>
    {content_open}
      {body_html}
    </div>
    {pager_html}
    <footer class="footer-meta">
      <div>信息截止：2026-12-15</div>
      <div>代码采用 MIT 许可，正文与插图采用 CC BY-NC-SA 4.0 许可 · 构建指纹 <code>{digest}</code></div>
    </footer>
  </main>
  </div>
</div>
<script>{inline_js}</script>
<script>{WEB_MATH_FIT_JS}</script>{course_script_tag}
<script defer src="{prefix}site_search.js"></script>
</body>
</html>
"""
    validate_url_schemes(page)
    return page



LEGACY_HTML_REDIRECTS: dict[str, str] = {
    "09_full-duplex-dialogue.html": "11_full-duplex-dialogue.html",
    "10_voice-agent-engineering.html": "12_voice-agent-engineering.html",
    "10a_data-engineering-and-multimodal-pretraining.html": "09_data-engineering-and-multimodal-pretraining.html",
    "11_sft-preference-and-audio-rl.html": "10_sft-preference-and-audio-rl.html",
    "12_streaming-serving-edge.html": "13_streaming-serving-edge.html",
    "13_evaluation-benchmarks-selection.html": "14_evaluation-benchmarks-selection.html",
    "14_spatial-array-enhancement-bridge.html": "15_spatial-array-enhancement-bridge.html",
    "15_continuous-and-diffusion-audio-lm.html": "16_continuous-and-diffusion-audio-lm.html",
    "16_safety-watermarking-privacy.html": "17_safety-watermarking-privacy.html",
    "17_embodied-av-avatars-gui-agents.html": "18_embodied-av-avatars-gui-agents.html",
    "18_multilingual-clinical-bioacoustics.html": "19_clinical-neuro-and-scientific-acoustics.html",
    "19_appendix-symbols-math.html": "20_appendix-symbols-math.html",
    "20_appendix-guide.html": "21_appendix-guide.html",
    "21_appendix-advanced-math.html": "22_appendix-advanced-math.html",
}


# Only top-level sections with matching subjects before/after b8e6827.
# In particular, the former multilingual first section moved out of Ch 19.
_LEGACY_SECTIONS = {
    "09": (1, 2, 3, 4, 5), "10": (1, 2, 3, 4, 5), "10a": (1, 2, 3, 4, 5, 6),
    "11": (1, 2, 3, 4, 5), "12": (1, 2, 3, 4, 5), "13": (1, 2, 3, 4, 5, 6, 7),
    "14": (1, 2, 3, 4, 5), "15": (1, 2, 3, 4), "16": (1, 2, 3, 4, 5),
    "17": (1, 2, 3, 4, 5), "18": (2, 3, 4), "19": (1, 2, 4),
    "20": (1, 2, 3), "21": (1, 2, 3, 4, 5, 7),
}


def legacy_fragments(target_html: str) -> dict[str, str]:
    old = next((k.split("_")[0] for k, v in LEGACY_HTML_REDIRECTS.items() if v == target_html), "")
    new = target_html.split("_")[0].lstrip("0")
    return {f"sec-{old.lstrip('0')}-{n}": f"sec-{new}-{n - int(old == '18')}"
            for n in _LEGACY_SECTIONS.get(old, ())}


def render_legacy_redirect_html(target_html: str, *, english: bool = False) -> str:
    title = "Redirecting..." if english else "页面已迁移，正在跳转……"
    lang = "en" if english else "zh-CN"
    msg = f'This chapter has moved to <a href="{escape(target_html)}">{escape(target_html)}</a>.' if english else f'本章节已归位至 <a href="{escape(target_html)}">{escape(target_html)}</a>。'
    mapping = json.dumps(legacy_fragments(target_html))
    return (
        f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
        f'<link rel="canonical" href="{escape(target_html)}">'
        f'<script>const ids={mapping}, key=location.hash.slice(1);'
        'location.replace(document.querySelector("link[rel=canonical]").href+'
        '(Object.prototype.hasOwnProperty.call(ids,key)?"#"+ids[key]:""));</script>'
        f'<noscript><meta http-equiv="refresh" content="0; url={escape(target_html)}"></noscript>'
        f"<title>{title}</title></head><body><p>{msg}</p></body></html>\n"
    )


def build() -> int:
    manifest = load_manifest()
    chapters = authored_chapters(manifest)
    handbooks = authored_research(manifest)
    digest = site_source_digest(manifest)
    course_home = load_course_home(COURSE_HOME_ROOT)

    tmp_dir = Path(tempfile.mkdtemp(prefix=".site-build-", dir=ROOT))
    os.chmod(tmp_dir, 0o755)
    try:
        (tmp_dir / "research").mkdir(parents=True, exist_ok=True)
        os.chmod(tmp_dir / "research", 0o755)
        for idx, ch in enumerate(chapters):
            md_path = SRC / ch["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site(html_body, manifest, in_research=False)
            html_body, toc = enhance_body_html(html_body, english=False)
            sidebar = render_sidebar(manifest, ch["html"], toc, in_research=False)

            pager = ""
            if idx > 0:
                prev_ch = chapters[idx - 1]
                prev_link = f'<a href="{prev_ch["html"]}">← {escape(prev_ch["title_zh"])}</a>'
                next_link = (
                    f'<a href="{chapters[idx + 1]["html"]}">{escape(chapters[idx + 1]["title_zh"])} →</a>'
                    if idx + 1 < len(chapters) else "<span></span>"
                )
                pager = f'<nav class="pager" aria-label="章节翻页">{prev_link}{next_link}</nav>'

            page_html = render_page(
                title=ch["title_zh"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=ch["title_zh"],
                digest=digest,
                en_counterpart_rel=f'../site_en/{ch["html"]}',
                pager_html=pager,
                in_research=False,
                course_home=course_home if ch["html"] == "index.html" else None,
                site_title=manifest["short_title_zh"],
                topbar_html=render_topbar(manifest, ch["html"], in_research=False, counterpart_rel=f'../site_en/{ch["html"]}', english=False),
            )
            (tmp_dir / ch["html"]).write_text(page_html, encoding="utf-8")

        for hb in handbooks:
            md_path = RESEARCH_SRC / hb["file"]
            raw_md = md_path.read_text(encoding="utf-8")
            html_body = render_markdown(raw_md)
            html_body = rewrite_links_for_site(html_body, manifest, in_research=True)
            html_body, toc = enhance_body_html(html_body, english=False)
            sidebar = render_sidebar(manifest, hb["html"], toc, in_research=True)
            page_html = render_page(
                title=hb["title_zh"],
                body_html=html_body,
                sidebar_html=sidebar,
                breadcrumb_label=f'源码手册 / {hb["title_zh"]}',
                digest=digest,
                en_counterpart_rel=f'../../site_en/research/{hb["html"]}',
                in_research=True,
                site_title=manifest["short_title_zh"],
                topbar_html=render_topbar(manifest, hb["html"], in_research=True, counterpart_rel=f'../../site_en/research/{hb["html"]}', english=False),
            )
            (tmp_dir / "research" / hb["html"]).write_text(page_html, encoding="utf-8")

        from scripts import site_search
        site_search.build_search_assets(tmp_dir, manifest, english=False, root=ROOT, site_digest=digest)

        for old_html, new_html in LEGACY_HTML_REDIRECTS.items():
            (tmp_dir / old_html).write_text(render_legacy_redirect_html(new_html, english=False), encoding="utf-8")

        backup = None
        if OUT.exists():
            backup = Path(tempfile.mkdtemp(prefix=".publish-backup-", dir=ROOT)) / "site"
            shutil.move(str(OUT), str(backup))
        try:
            shutil.move(str(tmp_dir), str(OUT))
        except Exception:
            if backup and backup.exists():
                shutil.move(str(backup), str(OUT))
            raise
        finally:
            if backup and backup.parent.exists():
                shutil.rmtree(backup.parent, ignore_errors=True)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"Built site/: {len(chapters)} chapters + {len(handbooks)} research pages (digest={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
