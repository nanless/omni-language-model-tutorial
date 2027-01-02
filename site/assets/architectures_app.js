/* Bilingual Interactive System Architecture Museum Frontend
 * Unified ZH/EN runtime: auto-localizes via <html lang>, [data-lang], or bundle metadata.
 * Zero external dependencies, zero CDN, strict pure DOM API (no dynamic HTML string injection).
 */
(function (root) {
  "use strict";

  var COMPARE_SLOT_KEYS = ["input", "rate", "backbone", "output", "boundary"];

  /* ---------------- 1. Security & Normalization Helpers ---------------- */

  function escHtml(raw) {
    if (raw === null || raw === undefined) return "";
    return String(raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isSafeHref(raw) {
    if (typeof raw !== "string") return false;
    var u = raw.trim();
    if (!u) return false;
    for (var i = 0; i < u.length; i++) {
      var code = u.charCodeAt(i);
      if (code <= 0x1f || code === 0x7f) return false;
    }
    var low = u.toLowerCase();
    if (
      low.indexOf("javascript:") === 0 ||
      low.indexOf("data:") === 0 ||
      low.indexOf("vbscript:") === 0 ||
      low.indexOf("file:") === 0
    ) {
      return false;
    }
    if (
      /^(?:https?:\/\/|#|\/|\.\.?\/|[A-Za-z0-9._-]+\/|[A-Za-z0-9._-]+\.(?:html|md|pdf|svg|png|jpg|jpeg|webp|wav)(?:[?#]|$))/i.test(u)
    ) {
      return true;
    }
    return false;
  }

  function normText(s) {
    return String(s === null || s === undefined ? "" : s).toLowerCase().trim();
  }

  function toStringList(val) {
    if (Array.isArray(val)) {
      var arr = [];
      for (var i = 0; i < val.length; i++) {
        var item = String(val[i] === null || val[i] === undefined ? "" : val[i]).trim();
        if (item) arr.push(item);
      }
      return arr;
    }
    if (typeof val === "string" && val.trim()) {
      return val.split(/[,，、;；]+/).map(function (x) { return x.trim(); }).filter(Boolean);
    }
    return [];
  }

  function getAssetPrefix(doc) {
    if (doc && doc.documentElement && doc.documentElement.hasAttribute("data-asset-prefix")) {
      return doc.documentElement.dataset.assetPrefix || "";
    }
    return "";
  }

  function resolveAssetUrl(rawUrl, assetPrefix) {
    var u = String(rawUrl || "").trim();
    if (!u) return "";
    if (/^(?:https?:\/\/|#|\/|\.\.?\/)/i.test(u)) return u;
    return (assetPrefix || "") + u;
  }

  function normalizeVolume(vol) {
    var s = normText(vol).replace(/\s+/g, "");
    if (!s || s === "all" || s === "全部") return "";
    if (s === "上册") return "vol1";
    if (s === "下册") return "vol2";
    if (s === "附册") return "vol3";
    var m = s.match(/^(?:vol\.?|v|卷)?(1[01]|0?[0-9])(?:[_-].*)?$/);
    if (m) return "vol" + parseInt(m[1], 10);
    return s;
  }

  function formatVolumeLabel(volKey, lang, customMap) {
    if (!volKey) return lang === "en" ? "All" : "全部";
    if (customMap && customMap[volKey]) return customMap[volKey];
    var m = String(volKey).match(/^vol(\d+)$/i);
    if (m) return "Vol." + m[1];
    return String(volKey);
  }

  function normalizeAnchorId(rawId) {
    var s = String(rawId || "").trim();
    if (!s) return "";
    return /^(?:arch|pf)(?:-|\d)/i.test(s) ? s : ("arch-" + s);
  }

  function normalizeExhibit(raw, index) {
    var r = raw && typeof raw === "object" ? raw : {};
    var id = String(r.id || ("exhibit-" + (index + 1))).trim();
    var code = String(r.code || id.toUpperCase()).trim();
    var rawKind = normText(r.kind);
    var kind = rawKind === "paper"
      ? "paper"
      : ((rawKind === "svg" || rawKind === "arch" || /^arch/i.test(code)) ? "arch" : "fig");
    var slotsRaw = r.compare_slots && typeof r.compare_slots === "object" ? r.compare_slots : {};
    var compareSlots = {};
    for (var i = 0; i < COMPARE_SLOT_KEYS.length; i++) {
      var k = COMPARE_SLOT_KEYS[i];
      var v = slotsRaw[k];
      compareSlots[k] = (v !== null && v !== undefined && String(v).trim()) ? String(v).trim() : "";
    }
    var volKey = normalizeVolume(r.volume);
    return {
      id: id,
      anchorId: normalizeAnchorId(id),
      code: code,
      kind: kind,
      asset: String(r.asset || "").trim(),
      category: String(r.category || "").trim(),
      volume: volKey,
      volumeLabel: formatVolumeLabel(volKey, "en"),
      title: String(r.title || code).trim(),
      summary: String(r.summary || "").trim(),
      systems: toStringList(r.systems),
      compare_slots: compareSlots,
      chapter_href: String(r.chapter_href || "").trim(),
      hb_href: String(r.hb_href || "").trim(),
      tags: toStringList(r.tags),
      config_id: String(r.config_id || "").trim(),
      license_badge: normText(r.license_badge || ""),
      license_spdx: String(r.license_spdx || "").trim(),
      attribution_text: String(r.attribution_text || "").trim(),
      source_url: String(r.source_url || r.url || "").trim(),
      aspect_ratio: Number(r.aspect_ratio) || 0,
      tier: Number(r.tier) || 0
    };
  }

  function normalizePaperFigure(raw, index, lang, assetPrefix) {
    var r = raw && typeof raw === "object" ? raw : {};
    var pfId = String(r.pf_id || r.id || ("PF-" + (index + 1))).trim();
    var id = pfId.toLowerCase();
    var volKey = normalizeVolume(r.volume);
    var title = lang === "en"
      ? String(r.title_en || r.title || r.paper_title || r.title_zh || pfId).trim()
      : String(r.title_zh || r.title || r.paper_title || r.title_en || pfId).trim();
    var summary = lang === "en"
      ? String(r.summary_en || r.summary || r.caption_en || "").trim()
      : String(r.summary_zh || r.summary || r.caption_zh || "").trim();
    var spdx = String(r.license_spdx || r.license || "").trim();
    var licBadge = normText(r.license_badge || "");
    if (!licBadge) {
      var spdxLow = normText(spdx);
      if (spdxLow.indexOf("by-sa") !== -1) licBadge = "sa";
      else if (spdxLow.indexOf("nc") !== -1) licBadge = "nc";
      else licBadge = "open";
    }
    return {
      id: id,
      anchorId: normalizeAnchorId(id),
      code: pfId.toUpperCase(),
      kind: "paper",
      asset: resolveAssetUrl(r.asset || "", assetPrefix),
      category: String(r.category || "paper_figures").trim(),
      volume: volKey,
      volumeLabel: formatVolumeLabel(volKey, lang),
      title: title,
      summary: summary,
      systems: toStringList(r.systems || r.models),
      compare_slots: { input: "", rate: "", backbone: "", output: "", boundary: "" },
      chapter_href: resolveAssetUrl(r.chapter_href || "", assetPrefix),
      hb_href: resolveAssetUrl(r.hb_href || "", assetPrefix),
      tags: toStringList(r.tags),
      config_id: String(r.config_id || "").trim(),
      license_badge: licBadge,
      license_spdx: spdx,
      attribution_text: String(r.attribution_text || r.attribution || "").trim(),
      source_url: String(r.source_url || r.url || "").trim(),
      aspect_ratio: Number(r.aspect_ratio) || 0,
      tier: Number(r.tier) || 1
    };
  }

  function normalizeConfigSpecimen(raw, index, lang) {
    var r = raw && typeof raw === "object" ? raw : {};
    var id = String(r.id || r.specimen_id || ("cfg-" + (index + 1))).trim();
    var label = lang === "en"
      ? String(r.name_en || r.name || r.model_id || id).trim()
      : String(r.name_zh || r.name || r.model_id || id).trim();
    var fields = (r.fields && typeof r.fields === "object")
      ? r.fields
      : ((r.summary_fields && typeof r.summary_fields === "object") ? r.summary_fields : {});
    var rawObj = r.config && typeof r.config === "object" ? r.config : null;
    if (!Object.keys(fields).length && rawObj) {
      fields = {};
      var keys = Object.keys(rawObj).slice(0, 24);
      for (var k = 0; k < keys.length; k++) {
        var kv = rawObj[keys[k]];
        fields[keys[k]] = (kv !== null && typeof kv === "object") ? JSON.stringify(kv) : String(kv === null ? "null" : kv);
      }
    }
    var pitfall = lang === "en"
      ? String(r.pitfall_en || r.pitfalls_en || r.pitfall || "").trim()
      : String(r.pitfall_zh || r.pitfalls_zh || r.pitfall || "").trim();
    var rawText = typeof r.raw_text === "string"
      ? r.raw_text
      : (rawObj ? JSON.stringify(rawObj, null, 2) : JSON.stringify(fields, null, 2));
    return {
      id: id,
      label: label,
      model_id: String(r.model_id || label).trim(),
      format: String(r.format || "json").trim(),
      fields: fields,
      pitfall: pitfall,
      raw_text: rawText,
      source_url: String(r.source_url || "").trim()
    };
  }

  function buildConfigDiffRows(specA, specB) {
    var fA = specA && specA.fields ? specA.fields : {};
    var fB = specB && specB.fields ? specB.fields : {};
    var keys = [];
    var seen = Object.create(null);
    Object.keys(fA).concat(Object.keys(fB)).forEach(function (k) {
      if (!seen[k]) {
        seen[k] = true;
        keys.push(k);
      }
    });
    var rows = [];
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      var vA = fA[k] === undefined ? "—" : (fA[k] === null ? "null" : String(fA[k]));
      var vB = fB[k] === undefined ? "—" : (fB[k] === null ? "null" : String(fB[k]));
      rows.push({
        key: k,
        valueA: vA,
        valueB: vB,
        differs: normText(vA) !== normText(vB)
      });
    }
    return rows;
  }

  function normalizeCategories(rawCategories, exhibits) {
    var out = [];
    var seen = Object.create(null);
    if (Array.isArray(rawCategories)) {
      for (var i = 0; i < rawCategories.length; i++) {
        var c = rawCategories[i];
        if (!c || !c.id) continue;
        var cid = String(c.id).trim();
        if (!cid || seen[cid]) continue;
        seen[cid] = true;
        out.push({
          id: cid,
          label: String(c.label || cid).trim()
        });
      }
    }
    for (var j = 0; j < exhibits.length; j++) {
      var catId = exhibits[j].category;
      if (catId && !seen[catId]) {
        seen[catId] = true;
        out.push({ id: catId, label: catId });
      }
    }
    return out;
  }

  /* ---------------- 2. Bilingual Localization (EN Strict 0 CJK) ---------------- */

  var I18N = {
    zh: {
      museumAria: "交互式系统架构博物馆",
      searchPlaceholder: "检索系统架构、模型名、编号或关键词（如 Qwen3-Omni、Moshi、12.5 Hz、流匹配、barge-in）…",
      searchAria: "检索系统架构展品",
      volAll: "全部",
      vol1: "Vol.1",
      vol2: "Vol.2",
      vol3: "Vol.3",
      volGroupAria: "按分卷筛选",
      catAll: "全部赛道",
      catGroupAria: "按技术赛道筛选",
      resetFilters: "重置筛选",
      cutoffPrefix: "图谱截止：",
      statsShowing: function (shown, total) {
        return "当前展示 " + shown + " / " + total + " 座系统架构";
      },
      statsCompareBadge: function (n) {
        return "已选对比 " + n + " / 2";
      },
      emptyTitle: "当前筛选条件下暂无匹配架构",
      emptyHint: "可清空关键词或切回“全部赛道 / 全部”浏览全部馆藏架构图。",
      inspectHint: "点击放大原图",
      inspectBtn: "放大原图",
      chapterBtn: "精读对应章 →",
      handbookBtn: "源码手册 →",
      compareAdd: "+ 加入对比",
      compareAdded: "✓ 已选对比",
      compareLimitMsg: "对比台最多并排 2 座架构，请先在底部对比条移除 1 座或清空后再加入。",
      compareDockAria: "双系统架构对比条",
      compareDockTitle: "双系统 5 槽位对比台",
      compareEmptySlot: "待选第 2 座架构…",
      compareOpenBtn: function (n) {
        return n >= 2 ? "展开双系统 5 槽位对比 (2/2)" : "查看已选架构 5 槽位 (1/2)";
      },
      compareClearBtn: "清空",
      compareRemoveAria: function (code) { return "移出对比：" + code; },
      compareDrawerTitle: "双系统 5 槽位并排架构对比",
      compareSwapBtn: "⇄ 交换左右",
      compareCloseBtn: "关闭 (Esc)",
      compareSlotCol: "对比槽位",
      compareDiffTag: "结构差异",
      compareSingleHint: "当前仅选定 1 座架构；关闭抽屉并再勾选 1 座即可激活完整双系统并排对比。",
      compareEmptyVal: "—",
      kindArch: "架构 SVG",
      kindFig: "图谱",
      kindPaper: "论文原图",
      kindFilterAria: "按展品类型筛选",
      kindAll: "全部展品",
      kindOnlyArch: "自绘架构图",
      kindOnlyPaper: "论文原图",
      kindOnlyCfg: "含 Config Diff",
      saBadge: "CC BY-SA 4.0 · 原件未改",
      ncBadge: "🔒NC · 仅限非商参考",
      ncNoticePrefix: "第三方独立许可图（CC BY-NC，不随 MIT/CC-BY-SA 再分发）：",
      paperSourceLink: "查看一手论文源 ↗",
      cfgOpenBtn: function (n) { return "HF Config 跨代 Diff (" + n + ")"; },
      cfgCardBtn: "对比 config.json",
      cfgDrawerTitle: "HF config.json 跨代参数 Diff 抽屉",
      cfgLeftLabel: "左侧模型标本",
      cfgRightLabel: "右侧模型标本",
      cfgDiffOnly: "仅看差异项",
      cfgShowAll: "显示全部字段",
      cfgFieldCol: "配置字段",
      cfgPitfallLabel: "已知工程坑点：",
      cfgRawSummary: "展开原始 JSON / YAML 标本只读视图",
      imgFallback: "架构预览图暂不可用",
      lightboxAria: "原尺寸架构图无障碍灯箱",
      lbZoomOut: "缩小",
      lbZoomIn: "放大",
      lbFit: "适应屏幕",
      lbActual: "原尺寸 1:1",
      lbClose: "关闭 (Esc)",
      lbHint: "滚轮缩放 · 拖拽平移 · 双击切换 2× · 按 Esc 或点击暗色背景关闭",
      slots: {
        input: "输入前端",
        rate: "帧率码率",
        backbone: "主干控制",
        output: "输出解码",
        boundary: "失效边界"
      }
    },
    en: {
      museumAria: "Interactive System Architecture Museum",
      searchPlaceholder: "Search architectures, systems, codes, or keywords (e.g. Qwen3-Omni, Moshi, 12.5 Hz, flow matching, barge-in)...",
      searchAria: "Search architecture exhibits",
      volAll: "All",
      vol1: "Vol.1",
      vol2: "Vol.2",
      vol3: "Vol.3",
      volGroupAria: "Filter by volume",
      catAll: "All Tracks",
      catGroupAria: "Filter by architecture track",
      resetFilters: "Reset filters",
      cutoffPrefix: "Snapshot: ",
      statsShowing: function (shown, total) {
        return "Showing " + shown + " / " + total + " system architectures";
      },
      statsCompareBadge: function (n) {
        return "Compare " + n + " / 2";
      },
      emptyTitle: "No architecture exhibits match the current filters",
      emptyHint: "Clear the search query or switch back to All Tracks / All volumes to browse the full gallery.",
      inspectHint: "Click to inspect full-size",
      inspectBtn: "Inspect",
      chapterBtn: "Read Chapter →",
      handbookBtn: "Handbook →",
      compareAdd: "+ Compare",
      compareAdded: "✓ Comparing",
      compareLimitMsg: "Up to 2 architectures can be compared side-by-side. Remove one or clear the compare dock first.",
      compareDockAria: "Dual-system architecture compare dock",
      compareDockTitle: "5-Slot Side-by-Side Compare",
      compareEmptySlot: "Select a 2nd architecture...",
      compareOpenBtn: function (n) {
        return n >= 2 ? "Compare 5 Slots Side-by-Side (2/2)" : "Preview 5 Slots (1/2)";
      },
      compareClearBtn: "Clear",
      compareRemoveAria: function (code) { return "Remove from compare: " + code; },
      compareDrawerTitle: "Dual-System 5-Slot Architecture Comparison",
      compareSwapBtn: "⇄ Swap Sides",
      compareCloseBtn: "Close (Esc)",
      compareSlotCol: "Compare Slot",
      compareDiffTag: "Differs",
      compareSingleHint: "Only 1 architecture is selected. Pick a second card to unlock full side-by-side comparison.",
      compareEmptyVal: "—",
      kindArch: "ARCH SVG",
      kindFig: "FIGURE",
      kindPaper: "PAPER FIG",
      kindFilterAria: "Filter by exhibit type",
      kindAll: "All Exhibits",
      kindOnlyArch: "Curated Diagrams",
      kindOnlyPaper: "Paper Figures",
      kindOnlyCfg: "Has Config Diff",
      saBadge: "CC BY-SA 4.0 · Unmodified",
      ncBadge: "🔒NC · Non-Commercial",
      ncNoticePrefix: "Independent third-party figure (CC BY-NC; excluded from MIT/CC-BY-SA redistribution): ",
      paperSourceLink: "Primary paper source ↗",
      cfgOpenBtn: function (n) { return "HF Config Diff (" + n + ")"; },
      cfgCardBtn: "Compare config.json",
      cfgDrawerTitle: "HF config.json Cross-Generation Diff",
      cfgLeftLabel: "Left specimen",
      cfgRightLabel: "Right specimen",
      cfgDiffOnly: "Diffs only",
      cfgShowAll: "Show all fields",
      cfgFieldCol: "Config Field",
      cfgPitfallLabel: "Engineering pitfall: ",
      cfgRawSummary: "Expand raw JSON / YAML specimen view",
      imgFallback: "Architecture diagram preview unavailable",
      lightboxAria: "Full-size accessible architecture lightbox",
      lbZoomOut: "Zoom out",
      lbZoomIn: "Zoom in",
      lbFit: "Fit",
      lbActual: "1:1 Actual",
      lbClose: "Close (Esc)",
      lbHint: "Scroll to zoom · Drag to pan · Double-click to toggle 2x · Press Esc or click backdrop to close",
      slots: {
        input: "Input Front-End",
        rate: "Frame Rate & Bitrate",
        backbone: "Backbone & Control",
        output: "Output & Decoding",
        boundary: "Failure Boundary"
      }
    }
  };

  function getI18n(lang) {
    return lang === "en" ? I18N.en : I18N.zh;
  }

  function detectLang(doc, container, data) {
    if (container && typeof container.getAttribute === "function") {
      var attr = normText(container.getAttribute("data-lang"));
      if (attr === "en" || attr === "zh") return attr;
    }
    var htmlLang = "";
    if (doc && doc.documentElement) {
      htmlLang = normText(
        doc.documentElement.lang ||
        (typeof doc.documentElement.getAttribute === "function" ? doc.documentElement.getAttribute("lang") : "")
      );
    }
    if (htmlLang.indexOf("en") === 0) return "en";
    if (htmlLang.indexOf("zh") === 0) return "zh";
    if (data && (data.lang === "en" || data.lang === "zh")) return data.lang;
    return "zh";
  }

  /* ---------------- 3. Pure Functional Core (Unit-Testable) ---------------- */

  function buildSearchBlob(exhibit, catLabelMap) {
    var slots = exhibit.compare_slots || {};
    var parts = [
      exhibit.id,
      exhibit.code,
      exhibit.title,
      exhibit.summary,
      exhibit.category,
      catLabelMap && catLabelMap[exhibit.category] ? catLabelMap[exhibit.category] : "",
      exhibit.volume,
      exhibit.volumeLabel,
      toStringList(exhibit.systems).join(" "),
      toStringList(exhibit.tags).join(" "),
      slots.input || "",
      slots.rate || "",
      slots.backbone || "",
      slots.output || "",
      slots.boundary || ""
    ];
    return normText(parts.join(" "));
  }

  function filterExhibits(exhibits, filters, categories) {
    var list = Array.isArray(exhibits) ? exhibits : [];
    var f = filters && typeof filters === "object" ? filters : {};
    var query = normText(f.query !== undefined ? f.query : f.q);
    var tokens = query ? query.split(/\s+/).filter(Boolean) : [];
    var cat = String(f.category || "ALL").trim();
    var vol = normalizeVolume(f.volume);

    var catLabelMap = Object.create(null);
    if (Array.isArray(categories)) {
      for (var c = 0; c < categories.length; c++) {
        if (categories[c] && categories[c].id) {
          catLabelMap[categories[c].id] = String(categories[c].label || "");
        }
      }
    }

    var matched = [];
    for (var i = 0; i < list.length; i++) {
      var raw = list[i];
      var ex = raw && raw.compare_slots ? raw : normalizeExhibit(raw, i);
      if (cat && cat !== "ALL" && ex.category !== cat) continue;
      if (vol && normalizeVolume(ex.volume) !== vol) continue;
      if (tokens.length) {
        var blob = buildSearchBlob(ex, catLabelMap);
        var allHit = true;
        for (var t = 0; t < tokens.length; t++) {
          if (blob.indexOf(tokens[t]) === -1) {
            allHit = false;
            break;
          }
        }
        if (!allHit) continue;
      }
      matched.push(raw);
    }
    return matched;
  }

  function buildCompareTableData(exhibitA, exhibitB, lang) {
    var L = getI18n(lang);
    var slotsA = exhibitA && exhibitA.compare_slots ? exhibitA.compare_slots : {};
    var slotsB = exhibitB && exhibitB.compare_slots ? exhibitB.compare_slots : {};
    var rows = [];
    for (var i = 0; i < COMPARE_SLOT_KEYS.length; i++) {
      var key = COMPARE_SLOT_KEYS[i];
      var valA = String(slotsA[key] || "").trim() || L.compareEmptyVal;
      var valB = exhibitB ? (String(slotsB[key] || "").trim() || L.compareEmptyVal) : L.compareEmptyVal;
      rows.push({
        key: key,
        label: L.slots[key] || key,
        valueA: valA,
        valueB: valB,
        differs: Boolean(exhibitA && exhibitB && normText(valA) !== normText(valB))
      });
    }
    return rows;
  }

  function parseHashTarget(rawHash, categories, exhibits) {
    var h = String(rawHash || "").replace(/^#/, "").trim();
    if (!h) return null;
    try { h = decodeURIComponent(h); } catch (_e) {}
    var low = h.toLowerCase();

    var catList = Array.isArray(categories) ? categories : [];
    if (low.indexOf("cat-") === 0) {
      var targetCat = low.slice(4);
      for (var c = 0; c < catList.length; c++) {
        if (catList[c] && String(catList[c].id).toLowerCase() === targetCat) {
          return { type: "category", id: catList[c].id };
        }
      }
      return { type: "category", id: h.slice(4) };
    }

    var exList = Array.isArray(exhibits) ? exhibits : [];
    var stripped = low.indexOf("arch-") === 0 ? low.slice(5) : low;
    var compactLow = low.replace(/^arch-/, "arch");
    for (var i = 0; i < exList.length; i++) {
      var ex = exList[i];
      if (!ex) continue;
      var idLow = String(ex.id || "").toLowerCase();
      var anchorLow = normalizeAnchorId(ex.id || "").toLowerCase();
      var codeLow = String(ex.code || "").toLowerCase();
      var compactCode = codeLow.replace(/^arch-/, "arch");
      if (
        low === anchorLow ||
        low === idLow ||
        low === codeLow ||
        low === ("arch-" + idLow) ||
        stripped === idLow ||
        stripped === codeLow ||
        stripped === anchorLow ||
        compactLow === compactCode
      ) {
        return { type: "exhibit", id: ex.id, anchorId: normalizeAnchorId(ex.id) };
      }
    }
    return null;
  }

  /* ---------------- 4. Stylesheet Injection (Warm-Paper & Dark Mode) ---------------- */

  function injectStyles(doc) {
    if (!doc || !doc.createElement) return;
    if (typeof doc.getElementById === "function" && doc.getElementById("omni-arch-museum-style")) {
      return;
    }
    var style = doc.createElement("style");
    style.id = "omni-arch-museum-style";
    style.textContent = [
      ".arch-museum{display:flex;flex-direction:column;gap:14px;color:var(--ink,#14191F);font-family:var(--font-sans,system-ui,sans-serif);max-width:100%;}",
      ".arch-museum *{box-sizing:border-box;}",
      ".arch-toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:12px 14px;border-radius:12px;border:1px solid var(--line,#DBD5C7);background:var(--bg-panel,#FFFFFF);box-shadow:var(--shadow-sm,0 1px 2px rgba(20,25,31,.05));}",
      ".arch-search-wrap{flex:1 1 260px;min-width:0;position:relative;}",
      ".arch-search-input{width:100%;min-width:0;padding:8px 12px;border-radius:8px;border:1px solid var(--line-strong,#B8B09E);background:var(--bg-soft,#FAF8F2);color:var(--ink,#14191F);font:inherit;font-size:.9rem;}",
      ".arch-search-input:focus{outline:2px solid var(--cobalt,#1C4A86);outline-offset:1px;background:var(--bg-panel,#FFFFFF);}",
      ".arch-vol-group{display:inline-flex;flex-wrap:wrap;gap:4px;padding:3px;border-radius:9px;background:var(--bg-muted,#F0ECE3);border:1px solid var(--line,#DBD5C7);}",
      ".arch-vol-btn{appearance:none;border:0;background:transparent;color:var(--ink-2,#333E4A);padding:5px 11px;border-radius:6px;font:inherit;font-size:.82rem;font-weight:650;cursor:pointer;transition:background .14s,color .14s;}",
      ".arch-vol-btn:hover{color:var(--cobalt,#1C4A86);background:rgba(28,74,134,.08);}",
      ".arch-vol-btn.is-active{background:var(--cobalt,#1C4A86);color:#FFFFFF;}",
      ".arch-reset-btn{appearance:none;border:1px solid var(--line-strong,#B8B09E);background:var(--bg-soft,#FAF8F2);color:var(--ink-2,#333E4A);padding:6px 11px;border-radius:8px;font:inherit;font-size:.82rem;font-weight:600;cursor:pointer;}",
      ".arch-reset-btn:hover{border-color:var(--vermilion,#C43724);color:var(--vermilion,#C43724);}",
      ".arch-reset-btn[hidden]{display:none;}",
      ".arch-stats-row{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;font-size:.84rem;color:var(--ink-3,#4E5A67);font-variant-numeric:tabular-nums;}",
      ".arch-stats-pills{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}",
      ".arch-stat-badge{display:inline-flex;align-items:center;gap:4px;padding:3px 9px;border-radius:999px;font-size:.78rem;font-weight:650;background:var(--cobalt-soft,#E9F0FA);color:var(--cobalt,#1C4A86);border:1px solid var(--cobalt-border,#BCCFE9);}",
      ".arch-stat-badge.is-cutoff{background:var(--bg-muted,#F0ECE3);color:var(--ink-2,#333E4A);border-color:var(--line,#DBD5C7);}",
      ".arch-cat-bar{display:flex;flex-wrap:wrap;gap:6px;padding:2px 0;transition:box-shadow .25s ease;}",
      ".arch-cat-bar.is-flash{box-shadow:0 0 0 2px var(--cobalt,#1C4A86);border-radius:10px;padding:6px;}",
      ".arch-cat-pill{appearance:none;display:inline-flex;align-items:center;gap:5px;padding:5px 11px;border-radius:999px;border:1px solid var(--line,#DBD5C7);background:var(--bg-panel,#FFFFFF);color:var(--ink-2,#333E4A);font:inherit;font-size:.81rem;font-weight:600;cursor:pointer;transition:background .14s,border-color .14s,color .14s;}",
      ".arch-cat-pill:hover{border-color:var(--cobalt,#1C4A86);color:var(--cobalt,#1C4A86);}",
      ".arch-cat-pill.is-active{background:var(--cobalt,#1C4A86);border-color:var(--cobalt,#1C4A86);color:#FFFFFF;}",
      ".arch-cat-count{font-family:var(--font-mono,monospace);font-size:.74rem;opacity:.82;}",
      ".arch-notice{padding:8px 12px;border-radius:8px;font-size:.84rem;font-weight:600;background:var(--amber-soft,#FCF2E2);color:var(--amber,#9E5207);border:1px solid var(--amber-border,#ECCB99);}",
      ".arch-notice[hidden]{display:none;}",
      ".arch-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr));gap:16px;padding-bottom:76px;}",
      ".arch-card{display:flex;flex-direction:column;border-radius:12px;border:1px solid var(--line,#DBD5C7);background:var(--bg-panel,#FFFFFF);box-shadow:var(--shadow-sm,0 1px 2px rgba(20,25,31,.05));overflow:hidden;transition:border-color .18s,box-shadow .18s,transform .18s;min-width:0;}",
      ".arch-card:hover{border-color:var(--cobalt-border,#BCCFE9);box-shadow:var(--shadow-md,0 6px 18px rgba(20,25,31,.08));}",
      ".arch-card.is-compared{border-color:var(--teal,#0C6B64);box-shadow:0 0 0 2px var(--teal-border,#B2DBD5);}",
      ".arch-card.is-target{border-color:var(--vermilion,#C43724);box-shadow:0 0 0 3px var(--vermilion-border,#EABBB2);}",
      ".arch-card-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;padding:10px 12px 8px;border-bottom:1px solid var(--line,#DBD5C7);background:var(--bg-soft,#FAF8F2);}",
      ".arch-badges{display:flex;flex-wrap:wrap;align-items:center;gap:5px;min-width:0;}",
      ".arch-code-badge{display:inline-flex;align-items:center;padding:2px 8px;border-radius:6px;font-family:var(--font-mono,monospace);font-size:.75rem;font-weight:700;letter-spacing:.02em;}",
      ".arch-code-badge.is-arch{background:var(--cobalt-soft,#E9F0FA);color:var(--cobalt,#1C4A86);border:1px solid var(--cobalt-border,#BCCFE9);}",
      ".arch-code-badge.is-fig{background:var(--vermilion-soft,#FCECE9);color:var(--vermilion,#C43724);border:1px solid var(--vermilion-border,#EABBB2);}",
      ".arch-vol-badge{display:inline-flex;align-items:center;padding:2px 7px;border-radius:6px;font-family:var(--font-mono,monospace);font-size:.72rem;font-weight:700;background:var(--plum-soft,#F2ECFA);color:var(--plum,#603891);border:1px solid var(--plum-border,#D2BDEA);}",
      ".arch-cat-badge{display:inline-flex;align-items:center;padding:2px 7px;border-radius:6px;font-size:.72rem;font-weight:600;background:var(--bg-muted,#F0ECE3);color:var(--ink-3,#4E5A67);}",
      ".arch-cmp-toggle{appearance:none;padding:4px 9px;border-radius:999px;border:1px solid var(--line-strong,#B8B09E);background:var(--bg-panel,#FFFFFF);color:var(--ink-2,#333E4A);font:inherit;font-size:.76rem;font-weight:650;cursor:pointer;white-space:nowrap;transition:background .14s,border-color .14s,color .14s;}",
      ".arch-cmp-toggle:hover{border-color:var(--teal,#0C6B64);color:var(--teal,#0C6B64);}",
      ".arch-cmp-toggle.is-selected{background:var(--teal,#0C6B64);border-color:var(--teal,#0C6B64);color:#FFFFFF;}",
      ".arch-thumb-btn{appearance:none;position:relative;display:flex;align-items:center;justify-content:center;width:100%;aspect-ratio:16/10;padding:10px;border:0;border-bottom:1px solid var(--line,#DBD5C7);background:#FCFBF7;cursor:zoom-in;overflow:hidden;}",
      "[data-theme='dark'] .arch-thumb-btn{background:#F5F3EC;}",
      ".arch-thumb-img{max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;display:block;transition:transform .2s ease;}",
      ".arch-thumb-btn:hover .arch-thumb-img{transform:scale(1.02);}",
      ".arch-thumb-hint{position:absolute;right:8px;bottom:8px;padding:3px 8px;border-radius:999px;font-size:.72rem;font-weight:650;background:rgba(20,25,31,.78);color:#FFFFFF;opacity:0;transition:opacity .16s ease;pointer-events:none;}",
      ".arch-thumb-btn:hover .arch-thumb-hint,.arch-thumb-btn:focus-visible .arch-thumb-hint{opacity:1;}",
      ".arch-img-fallback{font-size:.82rem;color:#5A6470;text-align:center;padding:12px;}",
      ".arch-card-body{display:flex;flex-direction:column;gap:8px;padding:12px 14px 14px;flex:1 1 auto;min-width:0;}",
      ".arch-card-title{margin:0;font-family:var(--font-serif,Georgia,serif);font-size:1.02rem;line-height:1.36;color:var(--ink,#14191F);overflow-wrap:anywhere;}",
      ".arch-systems{display:flex;flex-wrap:wrap;gap:5px;}",
      ".arch-sys-chip{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;font-size:.74rem;font-weight:650;background:var(--teal-soft,#E6F4F2);color:var(--teal,#0C6B64);border:1px solid var(--teal-border,#B2DBD5);}",
      ".arch-card-summary{margin:0;font-size:.86rem;line-height:1.55;color:var(--ink-2,#333E4A);}",
      ".arch-tags{display:flex;flex-wrap:wrap;gap:4px;margin-top:auto;}",
      ".arch-tag{font-family:var(--font-mono,monospace);font-size:.71rem;padding:1px 6px;border-radius:4px;background:var(--bg-inline-code,#EFEBE1);color:var(--ink-3,#4E5A67);}",
      ".arch-card-actions{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding-top:8px;border-top:1px dashed var(--line,#DBD5C7);}",
      ".arch-link-btn{display:inline-flex;align-items:center;gap:4px;padding:5px 10px;border-radius:8px;font-size:.79rem;font-weight:650;text-decoration:none;border:1px solid var(--cobalt-border,#BCCFE9);background:var(--cobalt-soft,#E9F0FA);color:var(--cobalt,#1C4A86);cursor:pointer;}",
      ".arch-link-btn:hover{background:var(--cobalt,#1C4A86);border-color:var(--cobalt,#1C4A86);color:#FFFFFF;}",
      ".arch-link-btn.is-secondary{border-color:var(--line-strong,#B8B09E);background:var(--bg-soft,#FAF8F2);color:var(--ink-2,#333E4A);}",
      ".arch-link-btn.is-secondary:hover{border-color:var(--cobalt,#1C4A86);color:var(--cobalt,#1C4A86);background:var(--cobalt-soft,#E9F0FA);}",
      ".arch-empty{padding:36px 20px;text-align:center;border-radius:12px;border:1px dashed var(--line-strong,#B8B09E);background:var(--bg-soft,#FAF8F2);}",
      ".arch-empty h3{margin:0 0 6px;font-size:1.05rem;}",
      ".arch-empty p{margin:0 0 12px;font-size:.88rem;color:var(--ink-3,#4E5A67);}",

      /* Floating Compare Dock */
      ".arch-compare-dock{position:fixed;left:50%;transform:translateX(-50%);bottom:14px;z-index:1250;width:min(940px,calc(100vw - 24px));padding:10px 14px;border-radius:14px;border:1px solid var(--teal-border,#B2DBD5);background:var(--bg-panel,#FFFFFF);box-shadow:0 12px 32px rgba(20,25,31,.22);display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;}",
      "[data-theme='dark'] .arch-compare-dock{box-shadow:0 12px 32px rgba(0,0,0,.55);}",
      ".arch-compare-dock[hidden]{display:none;}",
      ".arch-dock-slots{display:flex;flex-wrap:wrap;align-items:center;gap:8px;flex:1 1 360px;min-width:0;}",
      ".arch-dock-slot{display:inline-flex;align-items:center;gap:6px;max-width:100%;padding:5px 9px;border-radius:8px;background:var(--bg-soft,#FAF8F2);border:1px solid var(--line,#DBD5C7);font-size:.8rem;min-width:0;}",
      ".arch-dock-slot.is-empty{border-style:dashed;color:var(--ink-3,#4E5A67);}",
      ".arch-dock-slot-title{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:210px;}",
      ".arch-dock-remove{appearance:none;border:0;background:transparent;color:var(--ink-3,#4E5A67);font-size:.95rem;line-height:1;padding:0 3px;cursor:pointer;border-radius:4px;}",
      ".arch-dock-remove:hover{color:var(--vermilion,#C43724);background:var(--vermilion-soft,#FCECE9);}",
      ".arch-dock-actions{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}",
      ".arch-dock-primary{appearance:none;border:0;padding:7px 14px;border-radius:9px;background:var(--teal,#0C6B64);color:#FFFFFF;font:inherit;font-size:.83rem;font-weight:700;cursor:pointer;}",
      ".arch-dock-primary:hover{filter:brightness(1.06);}",
      ".arch-dock-clear{appearance:none;border:1px solid var(--line-strong,#B8B09E);background:var(--bg-soft,#FAF8F2);color:var(--ink-2,#333E4A);padding:6px 11px;border-radius:9px;font:inherit;font-size:.81rem;font-weight:600;cursor:pointer;}",

      /* Compare Drawer Modal */
      ".arch-modal-backdrop{position:fixed;inset:0;z-index:1400;background:rgba(14,19,26,.72);display:flex;align-items:center;justify-content:center;padding:16px;}",
      ".arch-modal-backdrop[hidden]{display:none;}",
      ".arch-drawer{width:min(1160px,calc(100vw - 24px));max-height:calc(100vh - 32px);display:flex;flex-direction:column;border-radius:14px;border:1px solid var(--line,#DBD5C7);background:var(--bg-panel,#FFFFFF);color:var(--ink,#14191F);box-shadow:0 20px 54px rgba(0,0,0,.35);overflow:hidden;}",
      ".arch-drawer-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:12px 16px;border-bottom:1px solid var(--line,#DBD5C7);background:var(--bg-soft,#FAF8F2);}",
      ".arch-drawer-title{margin:0;font-family:var(--font-serif,Georgia,serif);font-size:1.1rem;}",
      ".arch-drawer-tools{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}",
      ".arch-drawer-body{padding:16px;overflow-y:auto;display:flex;flex-direction:column;gap:16px;}",
      ".arch-compare-visuals{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;}",
      ".arch-compare-pane{border:1px solid var(--line,#DBD5C7);border-radius:10px;background:var(--bg-soft,#FAF8F2);padding:12px;display:flex;flex-direction:column;gap:8px;min-width:0;}",
      ".arch-compare-pane-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px;}",
      ".arch-compare-pane-title{margin:0;font-size:.96rem;font-weight:700;line-height:1.35;}",
      ".arch-compare-figure-btn{appearance:none;width:100%;aspect-ratio:16/10;padding:8px;border:1px solid var(--line,#DBD5C7);border-radius:8px;background:#FCFBF7;display:flex;align-items:center;justify-content:center;cursor:zoom-in;overflow:hidden;}",
      ".arch-compare-figure-btn img{max-width:100%;max-height:100%;object-fit:contain;display:block;}",
      ".arch-compare-table-wrap{width:100%;overflow-x:auto;border:1px solid var(--line,#DBD5C7);border-radius:10px;}",
      ".arch-compare-table{width:100%;border-collapse:collapse;font-size:.86rem;line-height:1.55;min-width:520px;}",
      ".arch-compare-table th,.arch-compare-table td{padding:10px 12px;border-bottom:1px solid var(--line,#DBD5C7);vertical-align:top;text-align:left;}",
      ".arch-compare-table thead th{background:var(--bg-muted,#F0ECE3);font-weight:700;color:var(--ink,#14191F);}",
      ".arch-compare-table tbody tr:last-child th,.arch-compare-table tbody tr:last-child td{border-bottom:0;}",
      ".arch-compare-slot-th{width:18%;font-weight:700;background:var(--bg-soft,#FAF8F2);color:var(--ink-2,#333E4A);white-space:nowrap;}",
      ".arch-compare-row-diff .arch-compare-slot-th{border-left:3px solid var(--amber,#9E5207);}",
      ".arch-diff-pill{display:inline-block;margin-top:4px;padding:1px 6px;border-radius:999px;font-size:.69rem;font-weight:700;background:var(--amber-soft,#FCF2E2);color:var(--amber,#9E5207);border:1px solid var(--amber-border,#ECCB99);}",

      /* Accessible Full-Size Lightbox */
      ".arch-lb-backdrop{position:fixed;inset:0;z-index:1500;background:rgba(10,14,20,.90);color:#F4F6F8;display:flex;flex-direction:column;}",
      ".arch-lb-backdrop[hidden]{display:none;}",
      ".arch-lb-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:10px 16px;background:rgba(20,25,31,.92);border-bottom:1px solid rgba(255,255,255,.14);}",
      ".arch-lb-caption{font-size:.92rem;font-weight:700;min-width:0;flex:1 1 220px;overflow-wrap:anywhere;}",
      ".arch-lb-controls{display:flex;flex-wrap:wrap;align-items:center;gap:6px;}",
      ".arch-lb-btn{appearance:none;border:1px solid rgba(255,255,255,.26);background:rgba(255,255,255,.08);color:#FFFFFF;padding:5px 10px;border-radius:7px;font:inherit;font-size:.82rem;font-weight:650;cursor:pointer;}",
      ".arch-lb-btn:hover{background:rgba(255,255,255,.18);}",
      ".arch-lb-zoom{font-family:var(--font-mono,monospace);font-size:.8rem;min-width:46px;text-align:center;}",
      ".arch-lb-stage{flex:1 1 auto;position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center;padding:18px;cursor:grab;user-select:none;}",
      ".arch-lb-stage.is-dragging{cursor:grabbing;}",
      ".arch-lb-media-wrap{transform-origin:center center;transition:transform .08s ease-out;background:#FCFBF7;border-radius:10px;padding:12px;box-shadow:0 16px 48px rgba(0,0,0,.5);max-width:94vw;max-height:76vh;display:flex;align-items:center;justify-content:center;}",
      ".arch-lb-media-wrap.is-actual{max-width:none;max-height:none;}",
      ".arch-lb-img{display:block;max-width:88vw;max-height:70vh;width:auto;height:auto;object-fit:contain;pointer-events:none;}",
      ".arch-lb-media-wrap.is-actual .arch-lb-img{max-width:none;max-height:none;}",
      ".arch-lb-foot{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:8px 16px;background:rgba(20,25,31,.92);border-top:1px solid rgba(255,255,255,.14);font-size:.78rem;color:#C7D0DA;}",
      ".arch-lb-slots{display:flex;flex-wrap:wrap;gap:10px;font-size:.78rem;}",
      ".arch-lb-slot-item strong{color:#FFFFFF;}",
      ".arch-kind-group{display:inline-flex;flex-wrap:wrap;gap:4px;padding:3px;border-radius:9px;background:var(--bg-muted,#F0ECE3);border:1px solid var(--line,#DBD5C7);}",
      ".arch-paper-plate--sa,[data-theme='dark'] .arch-paper-plate--sa{background:#FFFFFF !important;filter:none !important;padding:12px;border:1.5px solid #D4A03E;border-radius:8px;}",
      ".arch-paper-plate--sa img,[data-theme='dark'] .arch-paper-plate--sa img{background:transparent !important;filter:none !important;border:0 !important;}",
      ".arch-lic-badge{display:inline-flex;align-items:center;padding:2px 7px;border-radius:6px;font-size:.72rem;font-weight:700;}",
      ".arch-lic-badge--sa{background:#FCF5E2;color:#7A5207;border:1px solid #D4A03E;}",
      ".arch-lic-badge--nc{background:#FCECE9;color:#9B2718;border:1px solid #E5A59A;}",
      ".arch-paper-attr{margin:0;padding:6px 8px;border-radius:6px;font-size:.74rem;line-height:1.45;background:var(--bg-soft,#FAF8F2);border:1px solid var(--line,#DBD5C7);color:var(--ink-3,#4E5A67);overflow-wrap:anywhere;}",
      ".arch-lb-license-strip--nc{padding:7px 16px;background:#3A1916;color:#FFDCD6;border-top:1px solid rgba(255,180,170,.35);font-size:.78rem;line-height:1.45;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;}",
      ".arch-lb-license-strip--nc a{color:#FFE58F;font-weight:700;text-decoration:underline;}",
      ".arch-cfg-controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px;}",
      ".arch-cfg-select-wrap{display:flex;flex-direction:column;gap:4px;flex:1 1 220px;min-width:0;font-size:.8rem;font-weight:650;}",
      ".arch-cfg-select{width:100%;padding:6px 10px;border-radius:8px;border:1px solid var(--line-strong,#B8B09E);background:var(--bg-soft,#FAF8F2);color:var(--ink,#14191F);font:inherit;font-size:.84rem;}",
      ".arch-cfg-pitfall{padding:8px 11px;border-radius:8px;background:var(--amber-soft,#FCF2E2);border:1px solid var(--amber-border,#ECCB99);color:var(--amber,#9E5207);font-size:.82rem;line-height:1.45;}",
      ".arch-cfg-raw-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:8px;}",
      ".arch-cfg-pre{margin:0;padding:10px;border-radius:8px;background:var(--bg-soft,#FAF8F2);border:1px solid var(--line,#DBD5C7);font-family:var(--font-mono,monospace);font-size:.75rem;line-height:1.45;max-height:260px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;}",

      "@media (max-width: 780px){",
      "  .arch-compare-visuals,.arch-cfg-raw-grid{grid-template-columns:1fr;}",
      "  .arch-dock-slot-title{max-width:140px;}",
      "  .arch-compare-dock{padding:9px 10px;bottom:10px;}",
      "}"
    ].join("\n");
    (doc.head || doc.documentElement).appendChild(style);
  }

  /* ---------------- 5. DOM Builder & Interactive Controller ---------------- */

  function clearNode(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function renderMuseum(container, rawData, options) {
    if (!container || !container.ownerDocument) return null;
    var doc = container.ownerDocument;
    var win = doc.defaultView || root;
    var opts = options && typeof options === "object" ? options : {};
    var data = rawData && typeof rawData === "object" ? rawData : {};
    var lang = opts.lang || detectLang(doc, container, data);
    var L = getI18n(lang);

    injectStyles(doc);
    var assetPrefix = getAssetPrefix(doc);

    var rawExhibits = Array.isArray(data.exhibits) ? data.exhibits : [];
    var exhibits = [];
    var exhibitById = Object.create(null);
    for (var i = 0; i < rawExhibits.length; i++) {
      var ex = normalizeExhibit(rawExhibits[i], i);
      ex.asset = resolveAssetUrl(ex.asset, assetPrefix);
      ex.chapter_href = resolveAssetUrl(ex.chapter_href, assetPrefix);
      ex.hb_href = resolveAssetUrl(ex.hb_href, assetPrefix);
      exhibits.push(ex);
      exhibitById[ex.id] = ex;
    }

    var rawPapers = Array.isArray(data.paper_figures) ? data.paper_figures : [];
    var hasPaperFigures = rawPapers.length > 0;
    for (var pIdx = 0; pIdx < rawPapers.length; pIdx++) {
      var pf = normalizePaperFigure(rawPapers[pIdx], pIdx, lang, assetPrefix);
      if (!exhibitById[pf.id]) {
        exhibits.push(pf);
        exhibitById[pf.id] = pf;
      }
    }

    var rawSpecs = Array.isArray(data.config_specimens) ? data.config_specimens : [];
    var configSpecimens = [];
    var configById = Object.create(null);
    for (var cs = 0; cs < rawSpecs.length; cs++) {
      var sp = normalizeConfigSpecimen(rawSpecs[cs], cs, lang);
      configSpecimens.push(sp);
      configById[sp.id] = sp;
    }
    var hasConfigSpecimens = configSpecimens.length > 0;

    var categories = normalizeCategories(data.categories, exhibits);
    var catLabelMap = Object.create(null);
    var catCounts = Object.create(null);
    for (var c = 0; c < categories.length; c++) {
      catLabelMap[categories[c].id] = categories[c].label;
      catCounts[categories[c].id] = 0;
    }

    var volCounts = Object.create(null);
    volCounts.all = exhibits.length;
    for (var e = 0; e < exhibits.length; e++) {
      var item = exhibits[e];
      if (item.category) {
        catCounts[item.category] = (catCounts[item.category] || 0) + 1;
      }
      if (item.volume) {
        volCounts[item.volume] = (volCounts[item.volume] || 0) + 1;
      }
    }

    var volumeLabelMap = Object.create(null);
    var volOrder = [];
    if (Array.isArray(data.volumes) && data.volumes.length > 0) {
      for (var vi = 0; vi < data.volumes.length; vi++) {
        var vEntry = data.volumes[vi];
        var vk = normalizeVolume(typeof vEntry === "string" ? vEntry : (vEntry && (vEntry.key || vEntry.id || vEntry.volume)));
        if (!vk || volOrder.indexOf(vk) !== -1) continue;
        if (typeof vEntry === "object" && vEntry) {
          var vLbl = lang === "en"
            ? (vEntry.label_en || vEntry.short_en || vEntry.label || formatVolumeLabel(vk, lang))
            : (vEntry.label_zh || vEntry.short_zh || vEntry.label || formatVolumeLabel(vk, lang));
          volumeLabelMap[vk] = String(vLbl).trim();
        }
        if ((volCounts[vk] || 0) > 0) volOrder.push(vk);
      }
    }
    Object.keys(volCounts).forEach(function (vk) {
      if (vk === "all" || (volCounts[vk] || 0) <= 0) return;
      if (volOrder.indexOf(vk) === -1) volOrder.push(vk);
    });
    volOrder.sort(function (a, b) {
      var ma = String(a).match(/^vol(\d+)$/);
      var mb = String(b).match(/^vol(\d+)$/);
      if (ma && mb) return Number(ma[1]) - Number(mb[1]);
      return String(a).localeCompare(String(b));
    });

    var state = {
      query: "",
      category: "ALL",
      volume: "",
      kindFilter: "ALL",
      compareIds: [],
      highlightId: "",
      drawerOpen: false,
      cfgOpen: false,
      cfgLeftId: configSpecimens[0] ? configSpecimens[0].id : "",
      cfgRightId: configSpecimens[1] ? configSpecimens[1].id : (configSpecimens[0] ? configSpecimens[0].id : ""),
      cfgDiffOnly: false,
      lightboxId: "",
      lbScale: 1,
      lbTx: 0,
      lbTy: 0,
      lbActual: false,
      lbDragging: false,
      lbStartX: 0,
      lbStartY: 0,
      lastTrigger: null,
      lastCompareTrigger: null,
      lastCfgTrigger: null
    };

    function syncBodyScrollLock() {
      if (!doc || !doc.body || !doc.body.style) return;
      var locked = Boolean(state.drawerOpen || state.cfgOpen || (lbBackdrop && !lbBackdrop.hidden));
      doc.body.style.overflow = locked ? "hidden" : "";
    }

    clearNode(container);
    var shell = doc.createElement("div");
    shell.className = "arch-museum";
    shell.setAttribute("role", "region");
    shell.setAttribute("aria-label", L.museumAria);
    shell.setAttribute("data-lang", lang);
    container.appendChild(shell);

    /* -- 5.1 Top Toolbar: Search + Dynamic Vol.0-Vol.8 Switch + Optional Kind/Config + Reset -- */
    var toolbar = doc.createElement("div");
    toolbar.className = "arch-toolbar";

    var searchWrap = doc.createElement("div");
    searchWrap.className = "arch-search-wrap";
    var searchInput = doc.createElement("input");
    searchInput.type = "search";
    searchInput.className = "arch-search-input";
    searchInput.placeholder = L.searchPlaceholder;
    searchInput.setAttribute("aria-label", L.searchAria);
    searchWrap.appendChild(searchInput);
    toolbar.appendChild(searchWrap);

    var volGroup = doc.createElement("div");
    volGroup.className = "arch-vol-group";
    volGroup.setAttribute("role", "group");
    volGroup.setAttribute("aria-label", L.volGroupAria);
    var volDefs = [{ key: "", label: L.volAll, count: volCounts.all }];
    for (var vo = 0; vo < volOrder.length; vo++) {
      var ok = volOrder[vo];
      volDefs.push({ key: ok, label: formatVolumeLabel(ok, lang, volumeLabelMap), count: volCounts[ok] || 0 });
    }
    var volBtns = [];
    for (var v = 0; v < volDefs.length; v++) {
      (function (vd) {
        var btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "arch-vol-btn" + (vd.key === "" ? " is-active" : "");
        btn.setAttribute("data-vol", vd.key);
        btn.setAttribute("aria-pressed", vd.key === "" ? "true" : "false");
        btn.textContent = vd.label + " (" + vd.count + ")";
        btn.addEventListener("click", function () {
          state.volume = vd.key;
          state.highlightId = "";
          renderAll();
        });
        volGroup.appendChild(btn);
        volBtns.push(btn);
      })(volDefs[v]);
    }
    toolbar.appendChild(volGroup);

    var kindBtns = [];
    if (hasPaperFigures || hasConfigSpecimens) {
      var kindGroup = doc.createElement("div");
      kindGroup.className = "arch-kind-group";
      kindGroup.setAttribute("role", "group");
      kindGroup.setAttribute("aria-label", L.kindFilterAria);
      var kindDefs = [
        { key: "ALL", label: L.kindAll },
        { key: "curated", label: L.kindOnlyArch }
      ];
      if (hasPaperFigures) kindDefs.push({ key: "paper", label: L.kindOnlyPaper });
      if (hasConfigSpecimens) kindDefs.push({ key: "config", label: L.kindOnlyCfg });
      for (var kd = 0; kd < kindDefs.length; kd++) {
        (function (kdef) {
          var kBtn = doc.createElement("button");
          kBtn.type = "button";
          kBtn.className = "arch-vol-btn" + (kdef.key === "ALL" ? " is-active" : "");
          kBtn.setAttribute("data-kind", kdef.key);
          kBtn.setAttribute("aria-pressed", kdef.key === "ALL" ? "true" : "false");
          kBtn.textContent = kdef.label;
          kBtn.addEventListener("click", function () {
            state.kindFilter = kdef.key;
            state.highlightId = "";
            renderAll();
          });
          kindGroup.appendChild(kBtn);
          kindBtns.push(kBtn);
        })(kindDefs[kd]);
      }
      toolbar.appendChild(kindGroup);
    }

    if (hasConfigSpecimens) {
      var cfgTopBtn = doc.createElement("button");
      cfgTopBtn.type = "button";
      cfgTopBtn.className = "arch-link-btn";
      cfgTopBtn.textContent = L.cfgOpenBtn(configSpecimens.length);
      cfgTopBtn.addEventListener("click", function () {
        openConfigDrawer(state.cfgLeftId, state.cfgRightId, cfgTopBtn);
      });
      toolbar.appendChild(cfgTopBtn);
    }

    var resetBtn = doc.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "arch-reset-btn";
    resetBtn.textContent = L.resetFilters;
    resetBtn.hidden = true;
    resetBtn.addEventListener("click", function () {
      state.query = "";
      state.category = "ALL";
      state.volume = "";
      state.kindFilter = "ALL";
      state.highlightId = "";
      searchInput.value = "";
      updateHashSafe("");
      renderAll();
    });
    toolbar.appendChild(resetBtn);
    shell.appendChild(toolbar);

    /* -- 5.2 Stats Row -- */
    var statsRow = doc.createElement("div");
    statsRow.className = "arch-stats-row";
    var statsText = doc.createElement("span");
    statsText.setAttribute("aria-live", "polite");
    statsRow.appendChild(statsText);

    var statsPills = doc.createElement("div");
    statsPills.className = "arch-stats-pills";
    var compareStatBadge = doc.createElement("span");
    compareStatBadge.className = "arch-stat-badge";
    statsPills.appendChild(compareStatBadge);
    if (data.cutoff_date) {
      var cutoffBadge = doc.createElement("span");
      cutoffBadge.className = "arch-stat-badge is-cutoff";
      cutoffBadge.textContent = L.cutoffPrefix + String(data.cutoff_date);
      statsPills.appendChild(cutoffBadge);
    }
    statsRow.appendChild(statsPills);
    shell.appendChild(statsRow);

    /* -- 5.3 Category Pills Bar -- */
    var catBar = doc.createElement("div");
    catBar.className = "arch-cat-bar";
    catBar.setAttribute("role", "group");
    catBar.setAttribute("aria-label", L.catGroupAria);
    var catBtns = [];

    function makeCatPill(cid, label, count) {
      var btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "arch-cat-pill" + (cid === "ALL" ? " is-active" : "");
      btn.setAttribute("data-cat", cid);
      btn.setAttribute("aria-pressed", cid === "ALL" ? "true" : "false");
      var lblSpan = doc.createElement("span");
      lblSpan.textContent = label;
      var cntSpan = doc.createElement("span");
      cntSpan.className = "arch-cat-count";
      cntSpan.textContent = "(" + count + ")";
      btn.appendChild(lblSpan);
      btn.appendChild(cntSpan);
      btn.addEventListener("click", function () {
        state.category = cid;
        state.highlightId = "";
        updateHashSafe(cid === "ALL" ? "" : ("#cat-" + cid));
        renderAll();
      });
      catBar.appendChild(btn);
      catBtns.push(btn);
    }

    makeCatPill("ALL", L.catAll, exhibits.length);
    for (var ci = 0; ci < categories.length; ci++) {
      makeCatPill(categories[ci].id, categories[ci].label, catCounts[categories[ci].id] || 0);
    }
    shell.appendChild(catBar);

    /* -- 5.4 Notice Banner (Compare Limit etc.) -- */
    var noticeEl = doc.createElement("div");
    noticeEl.className = "arch-notice";
    noticeEl.setAttribute("role", "status");
    noticeEl.setAttribute("aria-live", "polite");
    noticeEl.hidden = true;
    shell.appendChild(noticeEl);
    var noticeTimer = null;

    function showNotice(msg) {
      noticeEl.textContent = msg;
      noticeEl.hidden = false;
      if (noticeTimer) clearTimeout(noticeTimer);
      noticeTimer = setTimeout(function () {
        noticeEl.hidden = true;
      }, 3600);
    }

    /* -- 5.5 Exhibit Grid -- */
    var gridEl = doc.createElement("div");
    gridEl.className = "arch-grid";
    shell.appendChild(gridEl);

    /* -- 5.6 Floating Compare Dock -- */
    var dockEl = doc.createElement("div");
    dockEl.className = "arch-compare-dock";
    dockEl.setAttribute("role", "region");
    dockEl.setAttribute("aria-label", L.compareDockAria);
    dockEl.hidden = true;
    (doc.body || shell).appendChild(dockEl);

    /* -- 5.7 Dual-System Compare Drawer Modal -- */
    var drawerBackdrop = doc.createElement("div");
    drawerBackdrop.className = "arch-modal-backdrop";
    drawerBackdrop.setAttribute("role", "dialog");
    drawerBackdrop.setAttribute("aria-hidden", "true");
    drawerBackdrop.setAttribute("aria-label", L.compareDrawerTitle);
    drawerBackdrop.hidden = true;
    drawerBackdrop.addEventListener("click", function (ev) {
      if (ev.target === drawerBackdrop) closeCompare();
    });
    (doc.body || shell).appendChild(drawerBackdrop);

    /* -- 5.7b HF Config Cross-Generation Diff Drawer Modal -- */
    var cfgBackdrop = doc.createElement("div");
    cfgBackdrop.className = "arch-modal-backdrop arch-cfg-backdrop";
    cfgBackdrop.setAttribute("role", "dialog");
    cfgBackdrop.setAttribute("aria-hidden", "true");
    cfgBackdrop.setAttribute("aria-label", L.cfgDrawerTitle);
    cfgBackdrop.hidden = true;
    cfgBackdrop.addEventListener("click", function (ev) {
      if (ev.target === cfgBackdrop) closeConfigDrawer();
    });
    (doc.body || shell).appendChild(cfgBackdrop);

    function openConfigDrawer(leftId, rightId, triggerEl) {
      if (!hasConfigSpecimens) return;
      if (!state.cfgOpen) {
        state.lastCfgTrigger = triggerEl || doc.activeElement || null;
      }
      if (leftId && configById[leftId]) state.cfgLeftId = leftId;
      if (rightId && configById[rightId]) state.cfgRightId = rightId;
      if (!state.cfgLeftId && configSpecimens[0]) state.cfgLeftId = configSpecimens[0].id;
      if (!state.cfgRightId) {
        state.cfgRightId = (configSpecimens[1] && configSpecimens[1].id !== state.cfgLeftId)
          ? configSpecimens[1].id
          : state.cfgLeftId;
      }
      state.cfgOpen = true;
      renderConfigDrawer();
      syncBodyScrollLock();
    }

    function closeConfigDrawer() {
      var wasOpen = state.cfgOpen || !cfgBackdrop.hidden;
      state.cfgOpen = false;
      cfgBackdrop.hidden = true;
      cfgBackdrop.removeAttribute("aria-modal");
      cfgBackdrop.setAttribute("aria-hidden", "true");
      syncBodyScrollLock();
      if (wasOpen && state.lastCfgTrigger && typeof state.lastCfgTrigger.focus === "function") {
        try { state.lastCfgTrigger.focus(); } catch (_e) {}
      }
      state.lastCfgTrigger = null;
    }

    function renderConfigDrawer() {
      clearNode(cfgBackdrop);
      if (!state.cfgOpen || !hasConfigSpecimens) {
        cfgBackdrop.hidden = true;
        cfgBackdrop.removeAttribute("aria-modal");
        cfgBackdrop.setAttribute("aria-hidden", "true");
        syncBodyScrollLock();
        return;
      }
      var specA = configById[state.cfgLeftId] || configSpecimens[0];
      var specB = configById[state.cfgRightId] || configSpecimens[1] || configSpecimens[0];

      var drawer = doc.createElement("div");
      drawer.className = "arch-drawer";

      var head = doc.createElement("div");
      head.className = "arch-drawer-head";
      var h3 = doc.createElement("h3");
      h3.className = "arch-drawer-title";
      h3.textContent = L.cfgDrawerTitle;

      var tools = doc.createElement("div");
      tools.className = "arch-drawer-tools";
      var diffToggleBtn = doc.createElement("button");
      diffToggleBtn.type = "button";
      diffToggleBtn.className = "arch-dock-clear";
      diffToggleBtn.setAttribute("aria-pressed", state.cfgDiffOnly ? "true" : "false");
      diffToggleBtn.textContent = state.cfgDiffOnly ? L.cfgShowAll : L.cfgDiffOnly;
      diffToggleBtn.addEventListener("click", function () {
        state.cfgDiffOnly = !state.cfgDiffOnly;
        renderConfigDrawer();
      });
      tools.appendChild(diffToggleBtn);

      if (configSpecimens.length >= 2) {
        var swapCfgBtn = doc.createElement("button");
        swapCfgBtn.type = "button";
        swapCfgBtn.className = "arch-dock-clear";
        swapCfgBtn.textContent = L.compareSwapBtn;
        swapCfgBtn.addEventListener("click", function () {
          var tmp = state.cfgLeftId;
          state.cfgLeftId = state.cfgRightId;
          state.cfgRightId = tmp;
          renderConfigDrawer();
        });
        tools.appendChild(swapCfgBtn);
      }

      var closeCfgBtn = doc.createElement("button");
      closeCfgBtn.type = "button";
      closeCfgBtn.className = "arch-dock-clear";
      closeCfgBtn.textContent = L.compareCloseBtn;
      closeCfgBtn.addEventListener("click", closeConfigDrawer);
      tools.appendChild(closeCfgBtn);

      head.appendChild(h3);
      head.appendChild(tools);
      drawer.appendChild(head);

      var body = doc.createElement("div");
      body.className = "arch-drawer-body";

      var ctrlRow = doc.createElement("div");
      ctrlRow.className = "arch-cfg-controls";
      function buildSpecSelect(labelText, currentId, onChange) {
        var wrap = doc.createElement("label");
        wrap.className = "arch-cfg-select-wrap";
        var sp = doc.createElement("span");
        sp.textContent = labelText;
        var sel = doc.createElement("select");
        sel.className = "arch-cfg-select";
        for (var si = 0; si < configSpecimens.length; si++) {
          var opt = doc.createElement("option");
          opt.value = configSpecimens[si].id;
          opt.textContent = configSpecimens[si].label;
          if (configSpecimens[si].id === currentId) opt.selected = true;
          sel.appendChild(opt);
        }
        sel.addEventListener("change", function () { onChange(sel.value); });
        wrap.appendChild(sp);
        wrap.appendChild(sel);
        return wrap;
      }
      ctrlRow.appendChild(buildSpecSelect(L.cfgLeftLabel, specA.id, function (v) { state.cfgLeftId = v; renderConfigDrawer(); }));
      ctrlRow.appendChild(buildSpecSelect(L.cfgRightLabel, specB.id, function (v) { state.cfgRightId = v; renderConfigDrawer(); }));
      body.appendChild(ctrlRow);

      if (specA.pitfall || specB.pitfall) {
        var pitBox = doc.createElement("div");
        pitBox.className = "arch-cfg-pitfall";
        var pitParts = [];
        if (specA.pitfall) pitParts.push(specA.label + ": " + specA.pitfall);
        if (specB.pitfall && specB.id !== specA.id) pitParts.push(specB.label + ": " + specB.pitfall);
        var pitStrong = doc.createElement("strong");
        pitStrong.textContent = L.cfgPitfallLabel;
        pitBox.appendChild(pitStrong);
        pitBox.appendChild(doc.createTextNode(pitParts.join(" | ")));
        body.appendChild(pitBox);
      }

      var tableWrap = doc.createElement("div");
      tableWrap.className = "arch-compare-table-wrap";
      var table = doc.createElement("table");
      table.className = "arch-compare-table";
      var thead = doc.createElement("thead");
      var hTr = doc.createElement("tr");
      [L.cfgFieldCol, specA.label, specB.label].forEach(function (colTxt) {
        var th = doc.createElement("th");
        th.scope = "col";
        th.textContent = colTxt;
        hTr.appendChild(th);
      });
      thead.appendChild(hTr);
      table.appendChild(thead);

      var tbody = doc.createElement("tbody");
      var diffRows = buildConfigDiffRows(specA, specB);
      for (var dr = 0; dr < diffRows.length; dr++) {
        var row = diffRows[dr];
        if (state.cfgDiffOnly && !row.differs) continue;
        var tr = doc.createElement("tr");
        if (row.differs) tr.className = "arch-compare-row-diff";
        var th = doc.createElement("th");
        th.scope = "row";
        th.className = "arch-compare-slot-th";
        th.textContent = row.key;
        var tdA = doc.createElement("td");
        tdA.textContent = row.valueA;
        var tdB = doc.createElement("td");
        tdB.textContent = row.valueB;
        tr.appendChild(th);
        tr.appendChild(tdA);
        tr.appendChild(tdB);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      tableWrap.appendChild(table);
      body.appendChild(tableWrap);

      var rawDet = doc.createElement("details");
      var rawSum = doc.createElement("summary");
      rawSum.textContent = L.cfgRawSummary;
      rawDet.appendChild(rawSum);
      var rawGrid = doc.createElement("div");
      rawGrid.className = "arch-cfg-raw-grid";
      var preA = doc.createElement("pre");
      preA.className = "arch-cfg-pre";
      preA.textContent = specA.raw_text;
      var preB = doc.createElement("pre");
      preB.className = "arch-cfg-pre";
      preB.textContent = specB.raw_text;
      rawGrid.appendChild(preA);
      rawGrid.appendChild(preB);
      rawDet.appendChild(rawGrid);
      body.appendChild(rawDet);

      drawer.appendChild(body);
      cfgBackdrop.appendChild(drawer);
      cfgBackdrop.removeAttribute("aria-hidden");
      cfgBackdrop.setAttribute("aria-modal", "true");
      cfgBackdrop.hidden = false;
      if (typeof closeCfgBtn.focus === "function") {
        try { closeCfgBtn.focus(); } catch (_e) {}
      }
    }

    /* -- 5.8 Full-Size Accessible Lightbox -- */
    var lbBackdrop = doc.createElement("div");
    lbBackdrop.className = "arch-lb-backdrop";
    lbBackdrop.setAttribute("role", "dialog");
    lbBackdrop.setAttribute("aria-hidden", "true");
    lbBackdrop.setAttribute("aria-label", L.lightboxAria);
    lbBackdrop.hidden = true;

    var lbBar = doc.createElement("div");
    lbBar.className = "arch-lb-bar";
    var lbCaption = doc.createElement("div");
    lbCaption.className = "arch-lb-caption";
    var lbControls = doc.createElement("div");
    lbControls.className = "arch-lb-controls";

    var lbOutBtn = doc.createElement("button");
    lbOutBtn.type = "button";
    lbOutBtn.className = "arch-lb-btn";
    lbOutBtn.textContent = "−";
    lbOutBtn.setAttribute("aria-label", L.lbZoomOut);

    var lbZoomReadout = doc.createElement("span");
    lbZoomReadout.className = "arch-lb-zoom";
    lbZoomReadout.textContent = "100%";

    var lbInBtn = doc.createElement("button");
    lbInBtn.type = "button";
    lbInBtn.className = "arch-lb-btn";
    lbInBtn.textContent = "+";
    lbInBtn.setAttribute("aria-label", L.lbZoomIn);

    var lbFitBtn = doc.createElement("button");
    lbFitBtn.type = "button";
    lbFitBtn.className = "arch-lb-btn";
    lbFitBtn.textContent = L.lbFit;

    var lbActualBtn = doc.createElement("button");
    lbActualBtn.type = "button";
    lbActualBtn.className = "arch-lb-btn";
    lbActualBtn.textContent = L.lbActual;

    var lbCloseBtn = doc.createElement("button");
    lbCloseBtn.type = "button";
    lbCloseBtn.className = "arch-lb-btn";
    lbCloseBtn.textContent = L.lbClose;

    lbControls.appendChild(lbOutBtn);
    lbControls.appendChild(lbZoomReadout);
    lbControls.appendChild(lbInBtn);
    lbControls.appendChild(lbFitBtn);
    lbControls.appendChild(lbActualBtn);
    lbControls.appendChild(lbCloseBtn);
    lbBar.appendChild(lbCaption);
    lbBar.appendChild(lbControls);

    var lbStage = doc.createElement("div");
    lbStage.className = "arch-lb-stage";
    var lbMediaWrap = doc.createElement("div");
    lbMediaWrap.className = "arch-lb-media-wrap";
    lbStage.appendChild(lbMediaWrap);

    var lbFoot = doc.createElement("div");
    lbFoot.className = "arch-lb-foot";
    var lbSlotsEl = doc.createElement("div");
    lbSlotsEl.className = "arch-lb-slots";
    var lbHintEl = doc.createElement("span");
    lbHintEl.textContent = L.lbHint;
    lbFoot.appendChild(lbSlotsEl);
    lbFoot.appendChild(lbHintEl);

    var lbLicenseStrip = doc.createElement("div");
    lbLicenseStrip.className = "arch-lb-license-strip--nc";
    lbLicenseStrip.hidden = true;

    lbBackdrop.appendChild(lbBar);
    lbBackdrop.appendChild(lbStage);
    lbBackdrop.appendChild(lbLicenseStrip);
    lbBackdrop.appendChild(lbFoot);
    (doc.body || shell).appendChild(lbBackdrop);

    function applyLbTransform() {
      lbMediaWrap.style.transform =
        "translate(" + state.lbTx.toFixed(1) + "px, " + state.lbTy.toFixed(1) + "px) scale(" + state.lbScale.toFixed(3) + ")";
      lbZoomReadout.textContent = Math.round(state.lbScale * 100) + "%";
    }

    function setLbScale(nextScale) {
      var clamped = Math.max(0.5, Math.min(4.0, nextScale));
      state.lbScale = clamped;
      if (clamped <= 1.01 && !state.lbActual) {
        state.lbTx = 0;
        state.lbTy = 0;
      }
      applyLbTransform();
    }

    function openLightbox(exhibitId, triggerEl) {
      var ex = exhibitById[exhibitId];
      if (!ex) return;
      state.lightboxId = ex.id;
      state.lastTrigger = triggerEl || doc.activeElement || null;
      state.lbScale = 1;
      state.lbTx = 0;
      state.lbTy = 0;
      state.lbActual = false;
      lbMediaWrap.classList.remove("is-actual");
      lbMediaWrap.classList.toggle("arch-paper-plate--sa", ex.license_badge === "sa");
      applyLbTransform();

      lbCaption.textContent = ex.code + " · " + ex.title +
        (ex.license_badge === "sa" ? (" · " + L.saBadge) : (ex.license_badge === "nc" ? (" · " + L.ncBadge) : ""));
      clearNode(lbMediaWrap);
      if (isSafeHref(ex.asset)) {
        var img = doc.createElement("img");
        img.className = "arch-lb-img";
        img.src = ex.asset;
        img.alt = ex.code + " - " + ex.title;
        img.addEventListener("error", function () {
          clearNode(lbMediaWrap);
          var fb = doc.createElement("div");
          fb.className = "arch-img-fallback";
          fb.textContent = L.imgFallback;
          lbMediaWrap.appendChild(fb);
        });
        lbMediaWrap.appendChild(img);
      } else {
        var noImg = doc.createElement("div");
        noImg.className = "arch-img-fallback";
        noImg.textContent = L.imgFallback;
        lbMediaWrap.appendChild(noImg);
      }

      clearNode(lbLicenseStrip);
      if (ex.license_badge === "nc" || (ex.kind === "paper" && ex.attribution_text)) {
        var licTxt = doc.createElement("span");
        licTxt.textContent = (ex.license_badge === "nc" ? L.ncNoticePrefix : "") + (ex.attribution_text || ex.license_spdx || "");
        lbLicenseStrip.appendChild(licTxt);
        if (ex.source_url && isSafeHref(ex.source_url)) {
          var srcA = doc.createElement("a");
          srcA.href = ex.source_url;
          srcA.target = "_blank";
          srcA.rel = "noopener noreferrer";
          srcA.textContent = L.paperSourceLink;
          lbLicenseStrip.appendChild(srcA);
        }
        lbLicenseStrip.hidden = false;
      } else {
        lbLicenseStrip.hidden = true;
      }

      clearNode(lbSlotsEl);
      for (var s = 0; s < COMPARE_SLOT_KEYS.length; s++) {
        var sk = COMPARE_SLOT_KEYS[s];
        var sv = ex.compare_slots[sk];
        if (!sv) continue;
        var span = doc.createElement("span");
        span.className = "arch-lb-slot-item";
        var st = doc.createElement("strong");
        st.textContent = L.slots[sk] + ": ";
        span.appendChild(st);
        span.appendChild(doc.createTextNode(sv));
        lbSlotsEl.appendChild(span);
      }

      lbBackdrop.removeAttribute("aria-hidden");
      lbBackdrop.setAttribute("aria-modal", "true");
      lbBackdrop.hidden = false;
      syncBodyScrollLock();
      if (typeof lbCloseBtn.focus === "function") {
        try { lbCloseBtn.focus(); } catch (_e) {}
      }
    }

    function closeLightbox() {
      if (lbBackdrop.hidden) return;
      lbBackdrop.hidden = true;
      lbBackdrop.removeAttribute("aria-modal");
      lbBackdrop.setAttribute("aria-hidden", "true");
      lbMediaWrap.classList.remove("arch-paper-plate--sa");
      state.lightboxId = "";
      clearNode(lbMediaWrap);
      syncBodyScrollLock();
      if (state.lastTrigger && typeof state.lastTrigger.focus === "function") {
        try { state.lastTrigger.focus(); } catch (_e) {}
      }
      state.lastTrigger = null;
    }

    lbOutBtn.addEventListener("click", function () { setLbScale(state.lbScale / 1.25); });
    lbInBtn.addEventListener("click", function () { setLbScale(state.lbScale * 1.25); });
    lbFitBtn.addEventListener("click", function () {
      state.lbActual = false;
      lbMediaWrap.classList.remove("is-actual");
      state.lbTx = 0;
      state.lbTy = 0;
      setLbScale(1);
    });
    lbActualBtn.addEventListener("click", function () {
      state.lbActual = true;
      lbMediaWrap.classList.add("is-actual");
      state.lbTx = 0;
      state.lbTy = 0;
      setLbScale(1);
    });
    lbCloseBtn.addEventListener("click", closeLightbox);
    lbStage.addEventListener("click", function (ev) {
      if (ev.target === lbStage) closeLightbox();
    });
    lbStage.addEventListener("dblclick", function (ev) {
      ev.preventDefault();
      if (state.lbScale > 1.2) {
        state.lbTx = 0;
        state.lbTy = 0;
        setLbScale(1);
      } else {
        setLbScale(2.0);
      }
    });
    lbStage.addEventListener("wheel", function (ev) {
      ev.preventDefault();
      setLbScale(state.lbScale * (ev.deltaY < 0 ? 1.15 : 0.87));
    }, { passive: false });
    lbStage.addEventListener("pointerdown", function (ev) {
      if (ev.pointerType === "touch") return;
      state.lbDragging = true;
      state.lbStartX = ev.clientX - state.lbTx;
      state.lbStartY = ev.clientY - state.lbTy;
      lbStage.classList.add("is-dragging");
    });
    lbStage.addEventListener("pointermove", function (ev) {
      if (!state.lbDragging) return;
      state.lbTx = ev.clientX - state.lbStartX;
      state.lbTy = ev.clientY - state.lbStartY;
      applyLbTransform();
    });
    function endLbDrag() {
      state.lbDragging = false;
      lbStage.classList.remove("is-dragging");
    }
    lbStage.addEventListener("pointerup", endLbDrag);
    lbStage.addEventListener("pointercancel", endLbDrag);

    /* -- 5.9 Compare Selection & Drawer Logic -- */

    function toggleCompare(exhibitId) {
      if (!exhibitById[exhibitId]) return false;
      var idx = state.compareIds.indexOf(exhibitId);
      if (idx !== -1) {
        state.compareIds.splice(idx, 1);
        if (state.compareIds.length === 0) closeCompare();
        renderAll();
        return true;
      }
      if (state.compareIds.length >= 2) {
        showNotice(L.compareLimitMsg);
        return false;
      }
      state.compareIds.push(exhibitId);
      renderAll();
      return true;
    }

    function openCompare(triggerEl) {
      if (!state.compareIds.length) return;
      if (!state.drawerOpen) {
        state.lastCompareTrigger = triggerEl || doc.activeElement || null;
      }
      state.drawerOpen = true;
      renderCompareDrawer();
      syncBodyScrollLock();
    }

    function closeCompare() {
      var wasOpen = state.drawerOpen || !drawerBackdrop.hidden;
      state.drawerOpen = false;
      drawerBackdrop.hidden = true;
      drawerBackdrop.removeAttribute("aria-modal");
      drawerBackdrop.setAttribute("aria-hidden", "true");
      syncBodyScrollLock();
      if (wasOpen && state.lastCompareTrigger && typeof state.lastCompareTrigger.focus === "function") {
        try { state.lastCompareTrigger.focus(); } catch (_e) {}
      }
      state.lastCompareTrigger = null;
    }

    function renderCompareDock() {
      clearNode(dockEl);
      compareStatBadge.textContent = L.statsCompareBadge(state.compareIds.length);
      if (!state.compareIds.length) {
        dockEl.hidden = true;
        return;
      }
      dockEl.hidden = false;

      var slotsWrap = doc.createElement("div");
      slotsWrap.className = "arch-dock-slots";

      for (var slotIdx = 0; slotIdx < 2; slotIdx++) {
        var eid = state.compareIds[slotIdx];
        var ex = eid ? exhibitById[eid] : null;
        var slotEl = doc.createElement("div");
        slotEl.className = "arch-dock-slot" + (ex ? "" : " is-empty");

        if (ex) {
          var codeSpan = doc.createElement("span");
          codeSpan.className = "arch-code-badge " + (ex.kind === "arch" ? "is-arch" : "is-fig");
          codeSpan.textContent = ex.code;
          var titleSpan = doc.createElement("span");
          titleSpan.className = "arch-dock-slot-title";
          titleSpan.textContent = ex.title;
          titleSpan.title = ex.title;
          var rmBtn = doc.createElement("button");
          rmBtn.type = "button";
          rmBtn.className = "arch-dock-remove";
          rmBtn.textContent = "×";
          rmBtn.setAttribute("aria-label", L.compareRemoveAria(ex.code));
          (function (removeId) {
            rmBtn.addEventListener("click", function () {
              toggleCompare(removeId);
            });
          })(ex.id);
          slotEl.appendChild(codeSpan);
          slotEl.appendChild(titleSpan);
          slotEl.appendChild(rmBtn);
        } else {
          slotEl.textContent = L.compareEmptySlot;
        }
        slotsWrap.appendChild(slotEl);
      }

      var actions = doc.createElement("div");
      actions.className = "arch-dock-actions";
      var openBtn = doc.createElement("button");
      openBtn.type = "button";
      openBtn.className = "arch-dock-primary";
      openBtn.textContent = L.compareOpenBtn(state.compareIds.length);
      openBtn.addEventListener("click", function () {
        openCompare(openBtn);
      });

      var clearBtn = doc.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "arch-dock-clear";
      clearBtn.textContent = L.compareClearBtn;
      clearBtn.addEventListener("click", function () {
        state.compareIds = [];
        closeCompare();
        renderAll();
      });

      actions.appendChild(openBtn);
      actions.appendChild(clearBtn);
      dockEl.appendChild(slotsWrap);
      dockEl.appendChild(actions);
    }

    function buildComparePane(ex) {
      var pane = doc.createElement("div");
      pane.className = "arch-compare-pane";

      if (!ex) {
        var hint = doc.createElement("p");
        hint.className = "arch-card-summary";
        hint.textContent = L.compareSingleHint;
        pane.appendChild(hint);
        return pane;
      }

      var head = doc.createElement("div");
      head.className = "arch-compare-pane-head";
      var codeEl = doc.createElement("span");
      codeEl.className = "arch-code-badge " + (ex.kind === "arch" ? "is-arch" : "is-fig");
      codeEl.textContent = ex.code;
      head.appendChild(codeEl);
      if (ex.volume) {
        var volEl = doc.createElement("span");
        volEl.className = "arch-vol-badge";
        volEl.textContent = formatVolumeLabel(ex.volume, lang, volumeLabelMap);
        head.appendChild(volEl);
      }
      if (ex.category && catLabelMap[ex.category]) {
        var catEl = doc.createElement("span");
        catEl.className = "arch-cat-badge";
        catEl.textContent = catLabelMap[ex.category];
        head.appendChild(catEl);
      }
      pane.appendChild(head);

      var titleEl = doc.createElement("h4");
      titleEl.className = "arch-compare-pane-title";
      titleEl.textContent = ex.title;
      pane.appendChild(titleEl);

      var figBtn = doc.createElement("button");
      figBtn.type = "button";
      figBtn.className = "arch-compare-figure-btn";
      figBtn.setAttribute("aria-label", L.inspectHint + ": " + ex.title);
      if (isSafeHref(ex.asset)) {
        var img = doc.createElement("img");
        img.src = ex.asset;
        img.alt = ex.code + " - " + ex.title;
        img.loading = "lazy";
        figBtn.appendChild(img);
      } else {
        var fb = doc.createElement("span");
        fb.className = "arch-img-fallback";
        fb.textContent = L.imgFallback;
        figBtn.appendChild(fb);
      }
      figBtn.addEventListener("click", function () {
        openLightbox(ex.id, figBtn);
      });
      pane.appendChild(figBtn);

      if (ex.systems.length) {
        var sysWrap = doc.createElement("div");
        sysWrap.className = "arch-systems";
        for (var s = 0; s < ex.systems.length; s++) {
          var chip = doc.createElement("span");
          chip.className = "arch-sys-chip";
          chip.textContent = ex.systems[s];
          sysWrap.appendChild(chip);
        }
        pane.appendChild(sysWrap);
      }

      var linkBar = doc.createElement("div");
      linkBar.className = "arch-card-actions";
      if (isSafeHref(ex.chapter_href)) {
        var chA = doc.createElement("a");
        chA.className = "arch-link-btn";
        chA.href = ex.chapter_href;
        chA.textContent = L.chapterBtn;
        linkBar.appendChild(chA);
      }
      if (isSafeHref(ex.hb_href)) {
        var hbA = doc.createElement("a");
        hbA.className = "arch-link-btn is-secondary";
        hbA.href = ex.hb_href;
        hbA.textContent = L.handbookBtn;
        linkBar.appendChild(hbA);
      }
      if (linkBar.firstChild) pane.appendChild(linkBar);

      return pane;
    }

    function renderCompareDrawer() {
      clearNode(drawerBackdrop);
      if (!state.drawerOpen || !state.compareIds.length) {
        drawerBackdrop.hidden = true;
        drawerBackdrop.removeAttribute("aria-modal");
        drawerBackdrop.setAttribute("aria-hidden", "true");
        syncBodyScrollLock();
        return;
      }
      var exA = exhibitById[state.compareIds[0]] || null;
      var exB = state.compareIds[1] ? (exhibitById[state.compareIds[1]] || null) : null;
      if (!exA) {
        drawerBackdrop.hidden = true;
        drawerBackdrop.removeAttribute("aria-modal");
        drawerBackdrop.setAttribute("aria-hidden", "true");
        syncBodyScrollLock();
        return;
      }

      var drawer = doc.createElement("div");
      drawer.className = "arch-drawer";

      var head = doc.createElement("div");
      head.className = "arch-drawer-head";
      var h3 = doc.createElement("h3");
      h3.className = "arch-drawer-title";
      h3.textContent = L.compareDrawerTitle;

      var tools = doc.createElement("div");
      tools.className = "arch-drawer-tools";
      if (exA && exB) {
        var swapBtn = doc.createElement("button");
        swapBtn.type = "button";
        swapBtn.className = "arch-dock-clear";
        swapBtn.textContent = L.compareSwapBtn;
        swapBtn.addEventListener("click", function () {
          state.compareIds = [state.compareIds[1], state.compareIds[0]];
          renderCompareDock();
          renderCompareDrawer();
        });
        tools.appendChild(swapBtn);
      }
      var closeBtn = doc.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "arch-dock-clear";
      closeBtn.textContent = L.compareCloseBtn;
      closeBtn.addEventListener("click", closeCompare);
      tools.appendChild(closeBtn);
      head.appendChild(h3);
      head.appendChild(tools);
      drawer.appendChild(head);

      var body = doc.createElement("div");
      body.className = "arch-drawer-body";

      var visuals = doc.createElement("div");
      visuals.className = "arch-compare-visuals";
      visuals.appendChild(buildComparePane(exA));
      visuals.appendChild(buildComparePane(exB));
      body.appendChild(visuals);

      var tableWrap = doc.createElement("div");
      tableWrap.className = "arch-compare-table-wrap";
      var table = doc.createElement("table");
      table.className = "arch-compare-table";

      var thead = doc.createElement("thead");
      var headTr = doc.createElement("tr");
      var thSlot = doc.createElement("th");
      thSlot.scope = "col";
      thSlot.textContent = L.compareSlotCol;
      var thA = doc.createElement("th");
      thA.scope = "col";
      thA.textContent = exA.code + " · " + exA.title;
      var thB = doc.createElement("th");
      thB.scope = "col";
      thB.textContent = exB ? (exB.code + " · " + exB.title) : L.compareEmptySlot;
      headTr.appendChild(thSlot);
      headTr.appendChild(thA);
      headTr.appendChild(thB);
      thead.appendChild(headTr);
      table.appendChild(thead);

      var tbody = doc.createElement("tbody");
      var rows = buildCompareTableData(exA, exB, lang);
      for (var r = 0; r < rows.length; r++) {
        var row = rows[r];
        var tr = doc.createElement("tr");
        if (row.differs) tr.className = "arch-compare-row-diff";

        var th = doc.createElement("th");
        th.scope = "row";
        th.className = "arch-compare-slot-th";
        var lblDiv = doc.createElement("div");
        lblDiv.textContent = row.label;
        th.appendChild(lblDiv);
        if (row.differs) {
          var diffBadge = doc.createElement("span");
          diffBadge.className = "arch-diff-pill";
          diffBadge.textContent = L.compareDiffTag;
          th.appendChild(diffBadge);
        }

        var tdA = doc.createElement("td");
        tdA.textContent = row.valueA;
        var tdB = doc.createElement("td");
        tdB.textContent = row.valueB;

        tr.appendChild(th);
        tr.appendChild(tdA);
        tr.appendChild(tdB);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      tableWrap.appendChild(table);
      body.appendChild(tableWrap);

      drawer.appendChild(body);
      drawerBackdrop.appendChild(drawer);
      drawerBackdrop.removeAttribute("aria-hidden");
      drawerBackdrop.setAttribute("aria-modal", "true");
      drawerBackdrop.hidden = false;
      if (typeof closeBtn.focus === "function") {
        try { closeBtn.focus(); } catch (_e) {}
      }
    }

    /* -- 5.10 Exhibit Card Rendering -- */

    function buildExhibitCard(ex) {
      var isCompared = state.compareIds.indexOf(ex.id) !== -1;
      var isTarget = state.highlightId === ex.id;
      var card = doc.createElement("article");
      card.id = ex.anchorId;
      card.className =
        "arch-card" +
        (isCompared ? " is-compared" : "") +
        (isTarget ? " is-target" : "");
      card.setAttribute("data-exhibit-id", ex.id);
      card.setAttribute("data-exhibit-code", ex.code);
      card.setAttribute("data-category", ex.category);
      card.setAttribute("data-volume", ex.volume);

      var head = doc.createElement("div");
      head.className = "arch-card-head";

      var badges = doc.createElement("div");
      badges.className = "arch-badges";
      var codeBadge = doc.createElement("span");
      codeBadge.className = "arch-code-badge " + (ex.kind === "arch" ? "is-arch" : "is-fig");
      codeBadge.textContent = ex.code;
      codeBadge.title = ex.kind === "paper" ? L.kindPaper : (ex.kind === "arch" ? L.kindArch : L.kindFig);
      badges.appendChild(codeBadge);

      if (ex.volume) {
        var volBadge = doc.createElement("span");
        volBadge.className = "arch-vol-badge";
        volBadge.textContent = formatVolumeLabel(ex.volume, lang, volumeLabelMap);
        badges.appendChild(volBadge);
      }

      if (ex.license_badge === "sa") {
        var saBadge = doc.createElement("span");
        saBadge.className = "arch-lic-badge arch-lic-badge--sa";
        saBadge.textContent = L.saBadge;
        badges.appendChild(saBadge);
      } else if (ex.license_badge === "nc") {
        var ncBadge = doc.createElement("span");
        ncBadge.className = "arch-lic-badge arch-lic-badge--nc";
        ncBadge.textContent = L.ncBadge;
        badges.appendChild(ncBadge);
      }

      if (ex.category && catLabelMap[ex.category]) {
        var catBadge = doc.createElement("span");
        catBadge.className = "arch-cat-badge";
        catBadge.textContent = catLabelMap[ex.category];
        badges.appendChild(catBadge);
      }

      var cmpBtn = doc.createElement("button");
      cmpBtn.type = "button";
      cmpBtn.className = "arch-cmp-toggle" + (isCompared ? " is-selected" : "");
      cmpBtn.setAttribute("aria-pressed", isCompared ? "true" : "false");
      cmpBtn.textContent = isCompared ? L.compareAdded : L.compareAdd;
      cmpBtn.addEventListener("click", function () {
        toggleCompare(ex.id);
      });

      head.appendChild(badges);
      if (ex.kind !== "paper") head.appendChild(cmpBtn);
      card.appendChild(head);

      var thumbBtn = doc.createElement("button");
      thumbBtn.type = "button";
      thumbBtn.className = "arch-thumb-btn" + (ex.license_badge === "sa" ? " arch-paper-plate--sa" : "");
      thumbBtn.setAttribute("aria-label", L.inspectHint + ": " + ex.code + " " + ex.title);
      if (isSafeHref(ex.asset)) {
        var img = doc.createElement("img");
        img.className = "arch-thumb-img";
        img.src = ex.asset;
        img.alt = ex.code + " - " + ex.title;
        img.loading = "lazy";
        img.decoding = "async";
        img.addEventListener("error", function () {
          clearNode(thumbBtn);
          var fb = doc.createElement("span");
          fb.className = "arch-img-fallback";
          fb.textContent = L.imgFallback;
          thumbBtn.appendChild(fb);
        });
        thumbBtn.appendChild(img);
      } else {
        var noImg = doc.createElement("span");
        noImg.className = "arch-img-fallback";
        noImg.textContent = L.imgFallback;
        thumbBtn.appendChild(noImg);
      }
      var hintSpan = doc.createElement("span");
      hintSpan.className = "arch-thumb-hint";
      hintSpan.textContent = L.inspectHint;
      thumbBtn.appendChild(hintSpan);
      thumbBtn.addEventListener("click", function () {
        openLightbox(ex.id, thumbBtn);
      });
      card.appendChild(thumbBtn);

      var body = doc.createElement("div");
      body.className = "arch-card-body";

      var titleEl = doc.createElement("h3");
      titleEl.className = "arch-card-title";
      titleEl.textContent = ex.title;
      body.appendChild(titleEl);

      if (ex.systems.length) {
        var sysWrap = doc.createElement("div");
        sysWrap.className = "arch-systems";
        for (var s = 0; s < ex.systems.length; s++) {
          var sysChip = doc.createElement("span");
          sysChip.className = "arch-sys-chip";
          sysChip.textContent = ex.systems[s];
          sysWrap.appendChild(sysChip);
        }
        body.appendChild(sysWrap);
      }

      if (ex.summary) {
        var sumP = doc.createElement("p");
        sumP.className = "arch-card-summary";
        sumP.textContent = ex.summary;
        body.appendChild(sumP);
      }

      if (ex.license_badge === "nc" || (ex.kind === "paper" && ex.attribution_text)) {
        var attrP = doc.createElement("p");
        attrP.className = "arch-paper-attr";
        attrP.textContent = (ex.license_badge === "nc" ? L.ncNoticePrefix : "") + (ex.attribution_text || ex.license_spdx || "");
        body.appendChild(attrP);
      }

      if (ex.tags.length) {
        var tagsWrap = doc.createElement("div");
        tagsWrap.className = "arch-tags";
        for (var t = 0; t < ex.tags.length; t++) {
          var tagEl = doc.createElement("span");
          tagEl.className = "arch-tag";
          tagEl.textContent = "#" + ex.tags[t];
          tagsWrap.appendChild(tagEl);
        }
        body.appendChild(tagsWrap);
      }

      var actions = doc.createElement("div");
      actions.className = "arch-card-actions";
      if (isSafeHref(ex.chapter_href)) {
        var chLink = doc.createElement("a");
        chLink.className = "arch-link-btn";
        chLink.href = ex.chapter_href;
        chLink.textContent = L.chapterBtn;
        actions.appendChild(chLink);
      }
      if (isSafeHref(ex.hb_href)) {
        var hbLink = doc.createElement("a");
        hbLink.className = "arch-link-btn is-secondary";
        hbLink.href = ex.hb_href;
        hbLink.textContent = L.handbookBtn;
        actions.appendChild(hbLink);
      }
      if (hasConfigSpecimens && ex.config_id && configById[ex.config_id]) {
        var cfgCardBtn = doc.createElement("button");
        cfgCardBtn.type = "button";
        cfgCardBtn.className = "arch-link-btn is-secondary";
        cfgCardBtn.textContent = L.cfgCardBtn;
        cfgCardBtn.addEventListener("click", function () {
          openConfigDrawer(ex.config_id, state.cfgRightId !== ex.config_id ? state.cfgRightId : "", cfgCardBtn);
        });
        actions.appendChild(cfgCardBtn);
      }
      var inspectBtn = doc.createElement("button");
      inspectBtn.type = "button";
      inspectBtn.className = "arch-link-btn is-secondary";
      inspectBtn.textContent = L.inspectBtn;
      inspectBtn.addEventListener("click", function () {
        openLightbox(ex.id, inspectBtn);
      });
      actions.appendChild(inspectBtn);

      body.appendChild(actions);
      card.appendChild(body);
      return card;
    }

    function renderAll() {
      var hasActiveFilter = Boolean(state.query || state.category !== "ALL" || state.volume || state.kindFilter !== "ALL");
      resetBtn.hidden = !hasActiveFilter;

      for (var v = 0; v < volBtns.length; v++) {
        var activeVol = volBtns[v].getAttribute("data-vol") === state.volume;
        volBtns[v].classList.toggle("is-active", activeVol);
        volBtns[v].setAttribute("aria-pressed", activeVol ? "true" : "false");
      }
      for (var kb = 0; kb < kindBtns.length; kb++) {
        var activeKind = kindBtns[kb].getAttribute("data-kind") === state.kindFilter;
        kindBtns[kb].classList.toggle("is-active", activeKind);
        kindBtns[kb].setAttribute("aria-pressed", activeKind ? "true" : "false");
      }
      for (var c = 0; c < catBtns.length; c++) {
        var activeCat = catBtns[c].getAttribute("data-cat") === state.category;
        catBtns[c].classList.toggle("is-active", activeCat);
        catBtns[c].setAttribute("aria-pressed", activeCat ? "true" : "false");
      }

      var matched = filterExhibits(
        exhibits,
        { query: state.query, category: state.category, volume: state.volume },
        categories
      );
      if (state.kindFilter === "curated") {
        matched = matched.filter(function (x) { return x.kind !== "paper"; });
      } else if (state.kindFilter === "paper") {
        matched = matched.filter(function (x) { return x.kind === "paper"; });
      } else if (state.kindFilter === "config") {
        matched = matched.filter(function (x) { return Boolean(x.config_id && configById[x.config_id]); });
      }
      statsText.textContent = L.statsShowing(matched.length, exhibits.length);

      clearNode(gridEl);
      if (!matched.length) {
        var empty = doc.createElement("div");
        empty.className = "arch-empty";
        var eh = doc.createElement("h3");
        eh.textContent = L.emptyTitle;
        var ep = doc.createElement("p");
        ep.textContent = L.emptyHint;
        var eBtn = doc.createElement("button");
        eBtn.type = "button";
        eBtn.className = "arch-link-btn";
        eBtn.textContent = L.resetFilters;
        eBtn.addEventListener("click", function () {
          state.query = "";
          state.category = "ALL";
          state.volume = "";
          state.kindFilter = "ALL";
          state.highlightId = "";
          searchInput.value = "";
          updateHashSafe("");
          renderAll();
        });
        empty.appendChild(eh);
        empty.appendChild(ep);
        empty.appendChild(eBtn);
        gridEl.appendChild(empty);
      } else {
        for (var i = 0; i < matched.length; i++) {
          gridEl.appendChild(buildExhibitCard(matched[i]));
        }
      }

      renderCompareDock();
      if (state.drawerOpen) renderCompareDrawer();
    }

    /* -- 5.11 URL Hash Deep-Linking & Keyboard Handling -- */

    function updateHashSafe(nextHash) {
      if (!win || !win.history || typeof win.history.replaceState !== "function") return;
      try {
        var loc = win.location || {};
        var base = (loc.pathname || "") + (loc.search || "");
        win.history.replaceState(null, "", nextHash ? (base + nextHash) : base);
      } catch (_e) {}
    }

    function applyHash(rawHash) {
      var hashStr = rawHash !== undefined ? rawHash : (win && win.location ? win.location.hash : "");
      var target = parseHashTarget(hashStr, categories, exhibits);
      if (!target) return false;

      if (target.type === "category") {
        state.category = target.id;
        state.query = "";
        state.volume = "";
        state.highlightId = "";
        searchInput.value = "";
        renderAll();
        catBar.classList.add("is-flash");
        setTimeout(function () { catBar.classList.remove("is-flash"); }, 1200);
        if (typeof catBar.scrollIntoView === "function") {
          try { catBar.scrollIntoView({ behavior: "smooth", block: "nearest" }); } catch (_e) {}
        }
        return true;
      }

      if (target.type === "exhibit") {
        var visibleNow = filterExhibits(
          exhibits,
          { query: state.query, category: state.category, volume: state.volume },
          categories
        ).some(function (x) { return x.id === target.id; });
        if (!visibleNow) {
          state.query = "";
          state.category = "ALL";
          state.volume = "";
          searchInput.value = "";
        }
        state.highlightId = target.id;
        renderAll();
        var cardEl = typeof doc.getElementById === "function" ? doc.getElementById(target.anchorId) : null;
        if (cardEl && typeof cardEl.scrollIntoView === "function") {
          try { cardEl.scrollIntoView({ behavior: "smooth", block: "center" }); } catch (_e) {}
        }
        return true;
      }
      return false;
    }

    searchInput.addEventListener("input", function () {
      state.query = searchInput.value || "";
      state.highlightId = "";
      renderAll();
    });

    function onKeyDown(ev) {
      if (ev.key !== "Escape") return;
      if (!lbBackdrop.hidden) {
        ev.preventDefault();
        closeLightbox();
      } else if (state.cfgOpen) {
        ev.preventDefault();
        closeConfigDrawer();
      } else if (state.drawerOpen) {
        ev.preventDefault();
        closeCompare();
      }
    }

    function onHashChange() {
      applyHash();
    }

    doc.addEventListener("keydown", onKeyDown);
    if (win && typeof win.addEventListener === "function") {
      win.addEventListener("hashchange", onHashChange);
    }

    renderAll();
    if (win && win.location && win.location.hash) {
      applyHash(win.location.hash);
    }

    return {
      getState: function () {
        return {
          lang: lang,
          query: state.query,
          category: state.category,
          volume: state.volume,
          compareIds: state.compareIds.slice(),
          highlightId: state.highlightId,
          drawerOpen: state.drawerOpen,
          lightboxId: state.lightboxId
        };
      },
      setFilter: function (next) {
        if (!next || typeof next !== "object") return;
        if (next.query !== undefined) {
          state.query = String(next.query || "");
          searchInput.value = state.query;
        }
        if (next.category !== undefined) state.category = String(next.category || "ALL");
        if (next.volume !== undefined) state.volume = normalizeVolume(next.volume);
        renderAll();
      },
      toggleCompare: toggleCompare,
      openCompare: openCompare,
      closeCompare: closeCompare,
      openConfigDrawer: openConfigDrawer,
      closeConfigDrawer: closeConfigDrawer,
      openLightbox: openLightbox,
      closeLightbox: closeLightbox,
      applyHash: applyHash,
      destroy: function () {
        state.drawerOpen = false;
        state.cfgOpen = false;
        lbBackdrop.hidden = true;
        cfgBackdrop.hidden = true;
        syncBodyScrollLock();
        doc.removeEventListener("keydown", onKeyDown);
        if (win && typeof win.removeEventListener === "function") {
          win.removeEventListener("hashchange", onHashChange);
        }
        if (dockEl.parentNode) dockEl.parentNode.removeChild(dockEl);
        if (drawerBackdrop.parentNode) drawerBackdrop.parentNode.removeChild(drawerBackdrop);
        if (cfgBackdrop.parentNode) cfgBackdrop.parentNode.removeChild(cfgBackdrop);
        if (lbBackdrop.parentNode) lbBackdrop.parentNode.removeChild(lbBackdrop);
        clearNode(container);
      }
    };
  }

  /* ---------------- 6. Public Exports & Auto-Mount ---------------- */

  var api = {
    COMPARE_SLOT_KEYS: COMPARE_SLOT_KEYS,
    escHtml: escHtml,
    isSafeHref: isSafeHref,
    detectLang: detectLang,
    normalizeAnchorId: normalizeAnchorId,
    normalizeVolume: normalizeVolume,
    normalizeExhibit: normalizeExhibit,
    normalizePaperFigure: normalizePaperFigure,
    normalizeConfigSpecimen: normalizeConfigSpecimen,
    buildConfigDiffRows: buildConfigDiffRows,
    filterExhibits: filterExhibits,
    buildCompareTableData: buildCompareTableData,
    parseHashTarget: parseHashTarget,
    getI18n: getI18n,
    renderMuseum: renderMuseum
  };

  if (root) {
    root.OMNI_ARCHITECTURES_APP = api;
  }
  if (typeof module !== "undefined" && module && module.exports) {
    module.exports = api;
  }

  function autoMount() {
    var doc = root && root.document;
    if (!doc || typeof doc.getElementById !== "function") return;
    var mountEl = doc.getElementById("arch-museum-root");
    var data = root.OMNI_ARCHITECTURES_DATA;
    if (!mountEl || !data || mountEl.getAttribute("data-arch-mounted") === "1") return;
    mountEl.setAttribute("data-arch-mounted", "1");
    root.OMNI_ARCHITECTURES_INSTANCE = renderMuseum(mountEl, data);
  }

  if (root && root.document) {
    if (root.document.readyState === "loading") {
      root.document.addEventListener("DOMContentLoaded", autoMount);
    } else {
      autoMount();
    }
  }
})(typeof window !== "undefined" ? window : globalThis);
