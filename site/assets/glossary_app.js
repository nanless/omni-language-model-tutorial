/* Bilingual Interactive Glossary, Plain-Language Takeaway & Symbol Disambiguation App
 * Unified ZH/EN frontend script: auto-localizes via [data-lang="zh|en"] or <html lang>.
 * Zero-CDN, pure DOM API (zero innerHTML), strict escHtml & URL validation, serialized MathJax.
 */
(function (root) {
  "use strict";

  var CJK_CHAR_RE = /[\u3400-\u4dbf\u4e00-\u9fff]/;
  var CJK_ONLY_RE = /^[\u3400-\u4dbf\u4e00-\u9fff]+$/;

  /* ---------------- Security Helpers ---------------- */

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
      var c = u.charCodeAt(i);
      if (c <= 0x1f || c === 0x7f) return false;
    }
    var low = u.toLowerCase();
    if (
      low.indexOf("javascript:") === 0 ||
      low.indexOf("data:") === 0 ||
      low.indexOf("vbscript:") === 0
    ) {
      return false;
    }
    return true;
  }

  /* ---------------- Bilingual Localization ---------------- */

  var I18N = {
    zh: {
      all: "全部",
      allLabs: "全部实验",
      allVols: "全部分卷",
      volFilterPrefix: "按分卷筛选：",
      labFilterPrefix: "按交互实验筛选：",
      plainBadge: "白话一句懂",
      formalLabel: "正式定义：",
      collisionBadge: "撞车警示",
      collisionTitlePrefix: "高频易混符号：",
      collisionConflictPrefix: "跨领域冲突：",
      collisionCanonicalPrefix: "本书唯一消歧约定：",
      symbolBadge: "核心符号",
      symbolAnchorPrefix: "典型单位与数值锚点：",
      symbolDefaultAnchor: "见附录 A",
      abbrPrefix: "缩写：",
      refPrefix: "归属：",
      refFallback: "全书",
      gotoChapter: "前往对应章节 →",
      openLabPrefix: "打开实验 ",
      resetFilters: "重置筛选",
      emptyMessage: "未找到匹配词条，请清空筛选或尝试英文缩写、白话关键词（如 RVQ / OT-CFM / GRPO / 频谱图 / 电流声 / blank）。",
      searchPlaceholder: "支持白话提问与双语别名（如“什么是 RVQ”“为什么有混叠”“blank”“OT-CFM”“基频”）…",
      statusFmt: function (shown, total, counts) {
        return (
          "当前显示 " + shown + " / " + total + " 条（含 " +
          (counts.terms || 0) + " 条术语 + " +
          (counts.symbols || 0) + " 个核心符号 + " +
          (counts.collisions || 0) + " 组撞车警示）"
        );
      },
      stopwords: [
        "为什么要有", "为什么会", "有什么用", "怎么解决", "怎么才能", "为什么有",
        "怎么做", "如何做", "为什么", "什么是", "会怎样", "怎么", "如何",
        "啥是", "为啥", "要有", "到底", "请问", "的", "了", "吗", "呢", "啊"
      ]
    },
    en: {
      all: "All",
      allLabs: "All Labs",
      allVols: "All Volumes",
      volFilterPrefix: "Filter by volume:",
      labFilterPrefix: "Filter by interactive lab:",
      plainBadge: "Plain-English Takeaway",
      formalLabel: "Formal definition: ",
      collisionBadge: "Collision Alert",
      collisionTitlePrefix: "High-Collision Symbol: ",
      collisionConflictPrefix: "Cross-domain conflict: ",
      collisionCanonicalPrefix: "Unified book convention: ",
      symbolBadge: "Core Symbol",
      symbolAnchorPrefix: "Units & numerical anchor: ",
      symbolDefaultAnchor: "See Appendix A",
      abbrPrefix: "Abbreviation: ",
      refPrefix: "Chapter: ",
      refFallback: "Full book",
      gotoChapter: "Go to chapter →",
      openLabPrefix: "Launch ",
      resetFilters: "Reset filters",
      emptyMessage: "No matching entries found. Clear filters or try an acronym or plain phrase (e.g., RVQ, OT-CFM, GRPO, blank, spectrogram).",
      searchPlaceholder: "Search by plain question, bilingual term, acronym, or symbol (e.g., what is RVQ, blank, OT-CFM, f0)...",
      statusFmt: function (shown, total, counts) {
        return (
          "Showing " + shown + " / " + total + " entries (" +
          (counts.terms || 0) + " terms + " +
          (counts.symbols || 0) + " core symbols + " +
          (counts.collisions || 0) + " collision alerts)"
        );
      },
      stopwords: [
        "why", "how", "what", "when", "where", "does", "do", "did",
        "is", "are", "can", "could", "should", "would", "the", "a",
        "an", "to", "of", "in", "for", "on", "with", "about"
      ]
    }
  };

  var SYNONYM_GROUPS = [
    ["频谱图", "梅尔谱", "对数梅尔", "log-mel", "mel", "stft", "spectrogram"],
    ["打断", "插话", "抢话", "barge-in", "bargein", "interrupt", "rollback", "回滚", "全双工", "duplex"],
    ["基频", "音高", "f0", "pitch", "声调", "四声", "tone", "fundamental", "共振峰", "formant"],
    ["词错率", "字错率", "wer", "cer", "mer", "cpwer", "归一化", "normalization"],
    ["量化", "quantization", "rvq", "fsq", "int4", "int8", "4-bit", "4bit", "sqnr", "码本", "codebook"],
    ["流匹配", "flow matching", "ot-cfm", "cfm", "扩散", "diffusion", "ode", "蒸馏", "distillation"],
    ["空白符", "blank", "ctc", "epsilon"],
    ["混叠", "aliasing", "奈奎斯特", "nyquist", "采样", "sampling"],
    ["回声", "echo", "aec", "erle", "nlms", "自打断"],
    ["延迟", "latency", "ttfa", "v2v", "rtf", "rtfx", "itl"],
    ["声码器", "vocoder", "code2wav", "ola", "hann"],
    ["强化学习", "rl", "grpo", "gspo", "diffro", "duplexpo", "dpo", "simpo"],
    ["许可证", "许可", "商用", "license", "commercial", "apache", "gpl", "cc-by-nc"],
    ["水印", "watermark", "c2pa", "synthid", "deepfake", "深伪"],
    ["位置编码", "rope", "tmrope", "clock"],
    ["感受野", "receptive field", "seanet", "dilated", "causal"],
    ["撞车", "冲突", "collision", "disambiguation", "消歧"]
  ];

  var SYNONYM_MAP = (function () {
    var map = Object.create(null);
    for (var g = 0; g < SYNONYM_GROUPS.length; g++) {
      var grp = SYNONYM_GROUPS[g];
      for (var i = 0; i < grp.length; i++) {
        var k = grp[i].toLowerCase();
        if (!map[k]) map[k] = [];
        for (var j = 0; j < grp.length; j++) {
          var alt = grp[j].toLowerCase();
          if (alt !== k && map[k].indexOf(alt) === -1) map[k].push(alt);
        }
      }
    }
    return map;
  })();

  function normalizeVolumeKey(rawVol) {
    var s = normalizeText(rawVol).replace(/\s+/g, "");
    if (!s || s === "all" || s === "全部") return "";
    var m = s.match(/^(?:vol\.?|v|卷)?(1[01]|0?[0-9])(?:[_-].*)?$/);
    return m ? ("vol" + parseInt(m[1], 10)) : "";
  }

  function formatVolumeBadge(volKey) {
    var m = String(volKey || "").match(/^vol(\d+)$/i);
    return m ? ("Vol." + m[1]) : "";
  }

  function ensureEnglishLabLang(url, lang) {
    if (!url || lang !== "en") return url;
    if (/[?&]lang=/.test(url)) return url;
    return url + (url.indexOf("?") === -1 ? "?lang=en" : "&lang=en");
  }

  /* ---------------- Smart Tokenizer, Stopwords, 2-gram & Ranking ---------------- */

  function normalizeText(value) {
    if (value === null || value === undefined) return "";
    var s = String(value);
    if (typeof s.normalize === "function") s = s.normalize("NFKC");
    return s.toLowerCase();
  }

  function splitCjkLatin(str) {
    var s = String(str || "");
    s = s.replace(/([\u3400-\u4dbf\u4e00-\u9fff])([a-z0-9#])/g, "$1 $2");
    s = s.replace(/([a-z0-9])([\u3400-\u4dbf\u4e00-\u9fff])/g, "$1 $2");
    return s;
  }

  function cleanPunct(str) {
    return String(str || "")
      .replace(/[?!,;:"'()\[\]{}<>|~\u3000-\u303f\uff01-\uff0f\uff1a-\uff20\uff3b-\uff40\uff5b-\uff65\u2018-\u201f\u2026\u00b7]/g, " ")
      .replace(/(?:^|\s)[-+./]+(?:\s|$)/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function tokenizeGlossaryQuery(query, lang) {
    var norm = normalizeText(query).trim();
    if (!norm) return [];
    var s = splitCjkLatin(cleanPunct(norm));
    var zhStops = I18N.zh.stopwords;
    var enStops = I18N.en.stopwords;
    var asciiStopSet = Object.create(null);
    for (var e = 0; e < enStops.length; e++) asciiStopSet[enStops[e]] = true;

    if (CJK_CHAR_RE.test(s)) {
      for (var i = 0; i < zhStops.length; i++) {
        if (s.indexOf(zhStops[i]) !== -1) {
          s = s.split(zhStops[i]).join(" ");
        }
      }
    }
    var parts = s.split(/\s+/);
    var kept = [];
    for (var j = 0; j < parts.length; j++) {
      var p = parts[j].replace(/^[-+./]+|[-+./]+$/g, "");
      if (!p) continue;
      if (parts.length > 1 && asciiStopSet[p]) continue;
      kept.push(p);
    }
    if (!kept.length) {
      kept = splitCjkLatin(cleanPunct(norm)).split(/\s+/);
    }
    var seen = Object.create(null);
    var out = [];
    for (var k = 0; k < kept.length; k++) {
      var tok = kept[k].replace(/^[-+./]+|[-+./]+$/g, "");
      if (tok && !seen[tok]) {
        seen[tok] = true;
        out.push(tok);
      }
    }
    return out;
  }

  function cjkBigrams(tok) {
    var out = [];
    if (!tok || !CJK_ONLY_RE.test(tok) || tok.length < 2) return out;
    for (var i = 0; i <= tok.length - 2; i++) {
      var bg = tok.slice(i, i + 2);
      if (out.indexOf(bg) === -1) out.push(bg);
    }
    return out;
  }

  function expandAliases(tok) {
    var alts = SYNONYM_MAP[tok];
    return alts && alts.length ? [tok].concat(alts) : [tok];
  }

  function scoreGlossaryItem(item, tokens, rawQueryNorm) {
    if (!tokens || !tokens.length) return 1;
    var titleNorm = item.titleNorm;
    var abbrNorm = item.abbrNorm;
    var aliasNorm = item.aliasNorm;
    var plainNorm = item.plainNorm;
    var defNorm = item.defNorm;
    var blob = item.searchBlob;

    var score = 0;
    if (rawQueryNorm && (abbrNorm === rawQueryNorm || item.numNorm === rawQueryNorm || item.idNorm === rawQueryNorm)) {
      score += 240;
    }

    var matched = 0;
    for (var i = 0; i < tokens.length; i++) {
      var tok = tokens[i];
      var vars = expandAliases(tok);
      var hitTok = 0;

      for (var v = 0; v < vars.length; v++) {
        var term = vars[v];
        if (blob.indexOf(term) === -1) continue;
        var mult = v === 0 ? 1.0 : 0.78;
        var s = 0;
        if (abbrNorm === term || item.numNorm === term) s += 160;
        if (titleNorm === term) s += 140;
        else if (titleNorm.indexOf(term) === 0) s += 105;
        else if (titleNorm.indexOf(term) !== -1) s += 85;
        if (aliasNorm.indexOf(term) !== -1) s += 65;
        if (plainNorm.indexOf(term) !== -1) s += 45;
        if (defNorm.indexOf(term) !== -1) s += 30;
        if (s === 0) s = 18;
        var weighted = s * mult;
        if (weighted > hitTok) hitTok = weighted;
      }

      if (hitTok > 0) {
        score += hitTok;
        matched += 1;
      } else if (CJK_ONLY_RE.test(tok) && tok.length >= 3) {
        var bgs = cjkBigrams(tok);
        var bgHits = 0;
        for (var b = 0; b < bgs.length; b++) {
          if (blob.indexOf(bgs[b]) !== -1) {
            bgHits += 1;
            score += (titleNorm.indexOf(bgs[b]) !== -1 ? 26 : 12);
          }
        }
        if (bgs.length && bgHits / bgs.length >= 0.4) {
          matched += 0.85;
        }
      }
    }

    if (matched <= 0) return 0;
    var cov = Math.min(1.0, matched / tokens.length);
    if (tokens.length >= 3 && cov < 0.34) return 0;
    score = score * (0.35 + 0.65 * cov * cov);
    if (cov >= 0.99 && tokens.length >= 2) score *= 1.35;
    return Math.round(score * 10) / 10;
  }

  function resolveLabMeta(labId, data, lang, repoPrefix) {
    var lid = String(labId || "").toLowerCase().trim();
    if (!lid) return null;
    var lookup = data && data.labs_lookup && typeof data.labs_lookup === "object" ? data.labs_lookup : null;
    var info = lookup ? lookup[lid] : null;
    if (!info || typeof info !== "object") return null;
    var prefix = repoPrefix || "../";
    var relFile = String(info.file || "").replace(/^\/+/, "");
    var rawHref = lang === "en"
      ? (info.url_en || (relFile ? (prefix + relFile) : ""))
      : (info.url_zh || (relFile ? (prefix + relFile) : ""));
    var href = ensureEnglishLabLang(rawHref, lang);
    return {
      id: lid,
      badge: info.badge || lid.toUpperCase(),
      title: lang === "en" ? (info.title_en || info.badge || lid) : (info.title_zh || info.badge || lid),
      url: href
    };
  }

  function buildGlossaryItems(data, lang) {
    var L = I18N[lang] || I18N.zh;
    var items = [];
    var terms = Array.isArray(data && data.terms) ? data.terms : [];
    for (var i = 0; i < terms.length; i++) {
      var t = terms[i];
      var zhName = t.zh || t.term_zh || "";
      var enName = t.en || t.term_en || "";
      var title = lang === "en" ? (enName || zhName) : (zhName || enName);
      var sub = lang === "en"
        ? (t.abbr ? (L.abbrPrefix + t.abbr) : "")
        : (enName && enName !== zhName ? enName : (t.abbr ? L.abbrPrefix + t.abbr : ""));
      var plain = lang === "en"
        ? (t.plain_en || t.plain || t.def_en || "")
        : (t.plain_zh || t.plain || t.def_zh || "");
      var formal = lang === "en"
        ? (t.def_en || t.plain_en || t.def_zh || "")
        : (t.def_zh || t.plain_zh || t.def_en || "");
      var labs = Array.isArray(t.related_labs) ? t.related_labs.map(function (x) { return String(x || "").toLowerCase(); }).filter(Boolean) : [];
      var aliasText = [zhName, enName, t.abbr || "", "#" + t.num, t.num, t.ref || "", t.group_zh || "", t.group_en || ""].join(" ");
      var blob = normalizeText(aliasText + " " + plain + " " + formal + " " + labs.join(" "));
      items.push({
        kind: "term",
        id: t.id,
        idNorm: normalizeText(t.id),
        numNorm: normalizeText(t.num),
        badge: "#" + t.num,
        subBadge: t.abbr || "",
        title: title,
        sub: sub,
        plain: plain,
        def: formal,
        ref: t.ref || "",
        url: t.url || "",
        cat: t.cat || "frontend",
        volume: normalizeVolumeKey(t.volume),
        initial: t.initial || "#",
        relatedLabs: labs,
        titleNorm: normalizeText(title),
        abbrNorm: normalizeText(t.abbr),
        aliasNorm: normalizeText(aliasText),
        plainNorm: normalizeText(plain),
        defNorm: normalizeText(formal),
        searchBlob: blob
      });
    }

    var cols = Array.isArray(data && data.collisions) ? data.collisions : [];
    for (var c = 0; c < cols.length; c++) {
      var col = cols[c];
      var colTitle = L.collisionTitlePrefix + (col.symbol_tex || col.symbol || "");
      var colSub = L.collisionConflictPrefix + (col.conflict || "");
      var colDef = L.collisionCanonicalPrefix + (col.canonical || "");
      var colPlain = col.plain || (colSub + " " + colDef);
      var colBlob = normalizeText((col.symbol || "") + " " + (col.conflict || "") + " " + (col.canonical || "") + " " + colPlain + " " + (col.chapters || "") + " collision 撞车 符号 symbol");
      items.push({
        kind: "collision",
        id: col.id,
        idNorm: normalizeText(col.id),
        numNorm: "",
        badge: L.collisionBadge,
        subBadge: col.symbol || "",
        title: colTitle,
        sub: colSub,
        plain: colPlain,
        def: colDef,
        ref: col.chapters || "",
        url: col.url || "",
        cat: "symbols",
        volume: normalizeVolumeKey(col.volume),
        initial: col.initial || "#",
        relatedLabs: [],
        titleNorm: normalizeText(colTitle),
        abbrNorm: normalizeText(col.symbol),
        aliasNorm: normalizeText((col.symbol || "") + " " + (col.chapters || "")),
        plainNorm: normalizeText(colPlain),
        defNorm: normalizeText(colDef),
        searchBlob: colBlob
      });
    }

    var syms = Array.isArray(data && data.symbols) ? data.symbols : [];
    var ssotBySymbol = Object.create(null);
    var ssotList = (data && data.symbols_ssot && Array.isArray(data.symbols_ssot.symbols)) ? data.symbols_ssot.symbols : [];
    for (var ss = 0; ss < ssotList.length; ss++) {
      var srec = ssotList[ss];
      if (srec && srec.symbol) ssotBySymbol[normalizeText(srec.symbol)] = srec;
    }

    for (var s = 0; s < syms.length; s++) {
      var sym = syms[s];
      var ssotMatch = ssotBySymbol[normalizeText(sym.symbol)] || null;
      var symTitle = (sym.symbol_tex || sym.symbol || "") + " — " + (sym.meaning || (ssotMatch ? (lang === "en" ? ssotMatch.name_en : ssotMatch.name_zh) : ""));
      var symPlain = ssotMatch
        ? (lang === "en" ? (ssotMatch.plain_en || sym.plain || "") : (ssotMatch.plain_zh || sym.plain || ""))
        : (sym.plain || "");
      var symDef = L.symbolAnchorPrefix + (sym.anchor || L.symbolDefaultAnchor);
      if (ssotMatch && (lang === "en" ? ssotMatch.disambiguation_en : ssotMatch.disambiguation_zh)) {
        symDef += " · " + (lang === "en" ? ssotMatch.disambiguation_en : ssotMatch.disambiguation_zh);
      } else if (sym.intuition) {
        symDef += " — " + sym.intuition;
      }
      var symBlob = normalizeText((sym.symbol || "") + " " + (sym.meaning || "") + " " + (sym.anchor || "") + " " + symPlain + " " + symDef + " " + (sym.ref || "") + " " + (sym.domain || ""));
      items.push({
        kind: "symbol",
        id: sym.id,
        idNorm: normalizeText(sym.id),
        numNorm: "",
        badge: L.symbolBadge,
        subBadge: sym.symbol || "",
        title: symTitle,
        sub: sym.domain || "",
        plain: symPlain,
        def: symDef,
        ref: sym.ref || "",
        url: sym.url || "",
        cat: "symbols",
        volume: normalizeVolumeKey(sym.volume || (ssotMatch && ssotMatch.volume)),
        initial: sym.initial || "#",
        relatedLabs: [],
        titleNorm: normalizeText(symTitle),
        abbrNorm: normalizeText(sym.symbol),
        aliasNorm: normalizeText((sym.symbol || "") + " " + (sym.domain || "") + " " + (sym.ref || "")),
        plainNorm: normalizeText(symPlain),
        defNorm: normalizeText(symDef),
        searchBlob: symBlob
      });
    }
    return items;
  }

  function filterAndRankGlossary(items, state, lang) {
    var tokens = tokenizeGlossaryQuery(state.q || "", lang);
    var rawNorm = normalizeText(state.q || "").trim();
    var scored = [];
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (state.cat && state.cat !== "all" && it.cat !== state.cat) continue;
      if (state.vol && state.vol !== "ALL" && it.volume !== state.vol) continue;
      if (state.letter && state.letter !== "ALL" && it.initial !== state.letter) continue;
      if (state.lab && state.lab !== "ALL") {
        if (!Array.isArray(it.relatedLabs) || it.relatedLabs.indexOf(state.lab) === -1) continue;
      }
      var sc = tokens.length ? scoreGlossaryItem(it, tokens, rawNorm) : 1;
      if (sc > 0) {
        scored.push({ item: it, score: sc, order: i });
      }
    }
    if (tokens.length) {
      scored.sort(function (a, b) {
        if (b.score !== a.score) return b.score - a.score;
        return a.order - b.order;
      });
    }
    return scored.map(function (x) { return x.item; });
  }

  if (typeof module !== "undefined" && module && module.exports) {
    module.exports = {
      escHtml: escHtml,
      isSafeHref: isSafeHref,
      normalizeText: normalizeText,
      normalizeVolumeKey: normalizeVolumeKey,
      tokenizeGlossaryQuery: tokenizeGlossaryQuery,
      cjkBigrams: cjkBigrams,
      buildGlossaryItems: buildGlossaryItems,
      filterAndRankGlossary: filterAndRankGlossary,
      resolveLabMeta: resolveLabMeta
    };
  }

  /* ---------------- Browser Controller ---------------- */

  var doc = root && root.document;
  if (!doc || typeof doc.getElementById !== "function") return;

  var data = root.OMNI_GLOSSARY_DATA;
  var rootEl = doc.getElementById("glossary-app");
  if (!data || !rootEl) return;

  function detectLang() {
    var attr = (rootEl.getAttribute("data-lang") || "").toLowerCase().trim();
    if (attr === "en" || attr === "zh") return attr;
    if (data.lang === "en" || data.lang === "zh") return data.lang;
    var htmlLang = ((doc.documentElement && doc.documentElement.getAttribute("lang")) || "").toLowerCase();
    if (htmlLang.indexOf("en") === 0) return "en";
    return "zh";
  }

  var LANG = detectLang();
  var L = I18N[LANG] || I18N.zh;
  var ASSET_PREFIX = (doc.documentElement && doc.documentElement.hasAttribute("data-asset-prefix"))
    ? (doc.documentElement.dataset.assetPrefix || "")
    : "";
  var REPO_META = doc.querySelector('meta[name="omni-repo-root"]');
  var REPO_PREFIX = (REPO_META && REPO_META.getAttribute("content")) || (ASSET_PREFIX + "../");

  function injectScopedStyles() {
    if (doc.getElementById("omni-glossary-v2-style")) return;
    var style = doc.createElement("style");
    style.id = "omni-glossary-v2-style";
    style.textContent = [
      ".gl-plain-box{margin:8px 0;padding:8px 10px;border-radius:8px;background:rgba(37,99,235,.06);border-left:3px solid var(--cobalt,#1c4a86);font-size:.9rem;line-height:1.55;}",
      "[data-theme='dark'] .gl-plain-box{background:rgba(121,174,242,.10);border-left-color:var(--cobalt,#79aef2);color:var(--ink,#eae6dc);}",
      ".gl-plain-tag{display:inline-block;margin-right:6px;padding:1px 6px;border-radius:4px;font-size:.74rem;font-weight:700;background:rgba(28,74,134,.14);color:var(--cobalt,#1c4a86);}",
      "[data-theme='dark'] .gl-plain-tag{background:rgba(121,174,242,.22);color:#9cc7fa;}",
      ".gl-lab-row{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;align-items:center;}",
      ".gl-lab-btn{display:inline-flex;align-items:center;gap:4px;padding:3px 9px;border-radius:999px;font-size:.76rem;font-weight:600;text-decoration:none;border:1px solid rgba(28,74,134,.35);background:rgba(28,74,134,.08);color:var(--cobalt,#1c4a86);transition:background .12s ease;}",
      ".gl-lab-btn:hover{background:var(--cobalt,#1c4a86);color:#fff;}",
      "[data-theme='dark'] .gl-lab-btn{border-color:rgba(121,174,242,.42);background:rgba(121,174,242,.14);color:#9cc7fa;}",
      "[data-theme='dark'] .gl-lab-btn:hover{background:#79aef2;color:#101419;}",
      ".gl-lab-filter-label{font-size:.8rem;color:var(--ink-3,#64748b);margin-right:4px;align-self:center;}"
    ].join("\n");
    (doc.head || doc.documentElement).appendChild(style);
  }
  injectScopedStyles();

  var searchInput = doc.getElementById("gl-search");
  var volRow = doc.getElementById("gl-vols");
  var catRow = doc.getElementById("gl-cats");
  var letterRow = doc.getElementById("gl-letters");
  var labRow = doc.getElementById("gl-labs");
  var statusEl = doc.getElementById("gl-status");
  var gridEl = doc.getElementById("gl-grid");
  var rulesEl = doc.getElementById("gl-rules-body");

  if (!volRow && catRow && catRow.parentNode) {
    volRow = doc.createElement("div");
    volRow.id = "gl-vols";
    volRow.className = "wb-chips";
    volRow.setAttribute("role", "group");
    volRow.setAttribute("aria-label", L.volFilterPrefix);
    volRow.hidden = true;
    catRow.parentNode.insertBefore(volRow, catRow);
  }

  if (!labRow && letterRow && letterRow.parentNode) {
    labRow = doc.createElement("div");
    labRow.id = "gl-labs";
    labRow.className = "wb-chips";
    labRow.setAttribute("role", "group");
    labRow.setAttribute("aria-label", L.labFilterPrefix);
    letterRow.parentNode.insertBefore(labRow, letterRow.nextSibling);
  }
  if (searchInput && !searchInput.getAttribute("data-keep-placeholder")) {
    searchInput.placeholder = L.searchPlaceholder;
  }

  var state = {
    cat: "all",
    vol: "ALL",
    letter: "ALL",
    lab: "ALL",
    q: "",
    targetId: ""
  };

  /* Serialized MathJax typesetter preventing concurrent race conditions */
  var mathTimer = null;
  var mathChain = Promise.resolve();
  var mathPendingTargets = [];
  var mathStartupBound = false;
  var mathGridEpoch = 0;

  function addMathTargets(targets) {
    for (var i = 0; i < targets.length; i++) {
      var el = targets[i];
      if (el && mathPendingTargets.indexOf(el) === -1) mathPendingTargets.push(el);
    }
  }

  function safeTypesetClear(nodes) {
    var mjx = root.MathJax;
    if (!mjx || typeof mjx.typesetClear !== "function" || !nodes || !nodes.length) return;
    try { mjx.typesetClear(nodes); } catch (_e) {}
  }

  function flushMathTypeset() {
    var mjx = root.MathJax;
    if (!mjx) return;
    if (typeof mjx.typesetPromise !== "function") {
      if (mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function") {
        if (!mathStartupBound) {
          mathStartupBound = true;
          mjx.startup.promise.then(function () {
            mathStartupBound = false;
            flushMathTypeset();
          }, function () { mathStartupBound = false; });
        }
      } else if (!mathStartupBound) {
        mathStartupBound = true;
        var tries = 0;
        var poll = setInterval(function () {
          tries += 1;
          var cur = root.MathJax;
          if (cur && typeof cur.typesetPromise === "function") {
            clearInterval(poll);
            mathStartupBound = false;
            flushMathTypeset();
          } else if (tries >= 50) {
            clearInterval(poll);
            mathStartupBound = false;
          }
        }, 80);
      }
      return;
    }

    var batch = mathPendingTargets.slice();
    mathPendingTargets = [];
    if (!batch.length) return;

    var capturedEpoch = mathGridEpoch;
    var startReady = (mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function")
      ? mjx.startup.promise
      : Promise.resolve();

    mathChain = mathChain
      .then(function () { return startReady; })
      .then(function () {
        var cur = root.MathJax;
        if (!cur || typeof cur.typesetPromise !== "function") return;
        var live = [];
        for (var j = 0; j < batch.length; j++) {
          var node = batch[j];
          if (!node || node.isConnected === false) continue;
          if (node === gridEl && capturedEpoch !== mathGridEpoch) continue;
          live.push(node);
        }
        if (!live.length) return;
        safeTypesetClear(live);
        return cur.typesetPromise(live);
      })
      .catch(function () {});
  }

  function scheduleMathTypeset(targets, debounceMs) {
    if (!targets || !targets.length) return;
    addMathTargets(targets);
    if (mathTimer) {
      clearTimeout(mathTimer);
      mathTimer = null;
    }
    var delay = typeof debounceMs === "number" ? debounceMs : 0;
    if (delay > 0) {
      mathTimer = setTimeout(function () {
        mathTimer = null;
        flushMathTypeset();
      }, delay);
    } else {
      flushMathTypeset();
    }
  }

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  var ALL_ITEMS = buildGlossaryItems(data, LANG);

  var AVAILABLE_VOLS = (function () {
    var counts = Object.create(null);
    for (var i = 0; i < ALL_ITEMS.length; i++) {
      var vk = ALL_ITEMS[i].volume;
      if (vk) counts[vk] = (counts[vk] || 0) + 1;
    }
    return Object.keys(counts)
      .sort(function (a, b) {
        return Number(a.slice(3)) - Number(b.slice(3));
      })
      .map(function (vk) {
        return { id: vk, label: formatVolumeBadge(vk), count: counts[vk] };
      });
  })();

  var AVAILABLE_LABS = (function () {
    var counts = Object.create(null);
    for (var i = 0; i < ALL_ITEMS.length; i++) {
      var rl = ALL_ITEMS[i].relatedLabs || [];
      for (var j = 0; j < rl.length; j++) {
        var meta = resolveLabMeta(rl[j], data, LANG, REPO_PREFIX);
        if (!meta) continue;
        counts[rl[j]] = (counts[rl[j]] || 0) + 1;
      }
    }
    return Object.keys(counts)
      .sort()
      .map(function (id) {
        var meta = resolveLabMeta(id, data, LANG, REPO_PREFIX);
        return {
          id: id,
          badge: meta ? meta.badge : id.toUpperCase(),
          count: counts[id]
        };
      });
  })();

  function renderRules() {
    if (!rulesEl) return;
    safeTypesetClear([rulesEl]);
    clear(rulesEl);
    var rules = Array.isArray(data.rules_n1_n9) ? data.rules_n1_n9 : [];
    for (var i = 0; i < rules.length; i++) {
      var r = rules[i];
      var tr = doc.createElement("tr");
      var cells = [r.id, r.dimension, r.convention, r.anti_collision];
      for (var j = 0; j < cells.length; j++) {
        var td = doc.createElement("td");
        td.textContent = cells[j] || "";
        tr.appendChild(td);
      }
      rulesEl.appendChild(tr);
    }
    scheduleMathTypeset([rulesEl], 16);
  }

  function renderVolumeFilters() {
    if (!volRow) return;
    clear(volRow);
    if (!AVAILABLE_VOLS.length) {
      volRow.hidden = true;
      return;
    }
    volRow.hidden = false;
    var label = doc.createElement("span");
    label.className = "gl-lab-filter-label";
    label.textContent = L.volFilterPrefix;
    volRow.appendChild(label);

    var allBtn = doc.createElement("button");
    allBtn.type = "button";
    allBtn.className = "wb-chip" + (state.vol === "ALL" ? " is-active" : "");
    allBtn.setAttribute("aria-pressed", state.vol === "ALL" ? "true" : "false");
    allBtn.textContent = L.allVols;
    allBtn.addEventListener("click", function () {
      state.vol = "ALL";
      render();
    });
    volRow.appendChild(allBtn);

    for (var i = 0; i < AVAILABLE_VOLS.length; i++) {
      (function (vItem) {
        var btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (state.vol === vItem.id ? " is-active" : "");
        btn.setAttribute("aria-pressed", state.vol === vItem.id ? "true" : "false");
        btn.textContent = vItem.label + " (" + vItem.count + ")";
        btn.addEventListener("click", function () {
          state.vol = vItem.id;
          render();
        });
        volRow.appendChild(btn);
      })(AVAILABLE_VOLS[i]);
    }
  }

  function renderCategoryButtons() {
    if (!catRow) return;
    clear(catRow);
    var cats = Array.isArray(data.categories) ? data.categories : [];
    for (var i = 0; i < cats.length; i++) {
      (function (catInfo) {
        var cnt = filterAndRankGlossary(
          ALL_ITEMS,
          { cat: catInfo.id, vol: state.vol, letter: "ALL", lab: state.lab, q: state.q },
          LANG
        ).length;
        var btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (state.cat === catInfo.id ? " is-active" : "");
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", state.cat === catInfo.id ? "true" : "false");
        var lbl = LANG === "en" ? (catInfo.label_en || catInfo.label_zh) : (catInfo.label_zh || catInfo.label_en);
        btn.textContent = lbl + " (" + cnt + ")";
        btn.addEventListener("click", function () {
          state.cat = catInfo.id;
          render();
        });
        catRow.appendChild(btn);
      })(cats[i]);
    }
  }

  function renderLetters() {
    if (!letterRow) return;
    clear(letterRow);
    var letters = ["ALL"];
    for (var code = 65; code <= 90; code++) letters.push(String.fromCharCode(code));
    letters.push("Greek", "#");
    for (var i = 0; i < letters.length; i++) {
      (function (Ltr) {
        var btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "wb-letter" + (state.letter === Ltr ? " is-active" : "");
        btn.textContent = Ltr === "ALL" ? L.all : Ltr;
        btn.addEventListener("click", function () {
          state.letter = Ltr;
          render();
        });
        letterRow.appendChild(btn);
      })(letters[i]);
    }
  }

  function renderLabFilters() {
    if (!labRow) return;
    clear(labRow);
    if (!AVAILABLE_LABS.length) {
      labRow.hidden = true;
      return;
    }
    labRow.hidden = false;
    var label = doc.createElement("span");
    label.className = "gl-lab-filter-label";
    label.textContent = L.labFilterPrefix;
    labRow.appendChild(label);

    var allBtn = doc.createElement("button");
    allBtn.type = "button";
    allBtn.className = "wb-chip" + (state.lab === "ALL" ? " is-active" : "");
    allBtn.textContent = L.allLabs;
    allBtn.addEventListener("click", function () {
      state.lab = "ALL";
      render();
    });
    labRow.appendChild(allBtn);

    for (var i = 0; i < AVAILABLE_LABS.length; i++) {
      (function (labItem) {
        var btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (state.lab === labItem.id ? " is-active" : "");
        btn.textContent = labItem.badge + " (" + labItem.count + ")";
        btn.addEventListener("click", function () {
          state.lab = labItem.id;
          render();
        });
        labRow.appendChild(btn);
      })(AVAILABLE_LABS[i]);
    }
  }

  function renderCards() {
    if (!gridEl) return;
    mathGridEpoch += 1;
    safeTypesetClear([gridEl]);
    clear(gridEl);

    var matched = filterAndRankGlossary(ALL_ITEMS, state, LANG);
    if (statusEl) {
      statusEl.textContent = L.statusFmt(matched.length, ALL_ITEMS.length, data.counts || {});
    }

    if (!matched.length) {
      var emptyWrap = doc.createElement("div");
      var emptyP = doc.createElement("p");
      emptyP.textContent = L.emptyMessage;
      emptyWrap.appendChild(emptyP);
      var resetBtn = doc.createElement("button");
      resetBtn.type = "button";
      resetBtn.className = "wb-chip is-active";
      resetBtn.textContent = L.resetFilters;
      resetBtn.addEventListener("click", function () {
        state.cat = "all";
        state.vol = "ALL";
        state.letter = "ALL";
        state.lab = "ALL";
        state.q = "";
        if (searchInput) searchInput.value = "";
        render(16);
      });
      emptyWrap.appendChild(resetBtn);
      gridEl.appendChild(emptyWrap);
      return;
    }

    for (var j = 0; j < matched.length; j++) {
      var item = matched[j];
      var card = doc.createElement("article");
      card.id = item.id;
      card.className =
        "gl-card" +
        (item.kind === "collision" ? " is-collision" : "") +
        (state.targetId === item.id ? " is-target" : "");

      var head = doc.createElement("div");
      head.className = "gl-card-head";
      var badges = doc.createElement("div");
      badges.className = "gl-badges";
      var b1 = doc.createElement("span");
      b1.className =
        "gl-badge" +
        (item.kind === "collision" ? " gl-badge--warn" : (item.kind === "symbol" ? " gl-badge--ok" : ""));
      b1.textContent = item.badge;
      badges.appendChild(b1);
      if (item.subBadge) {
        var b2 = doc.createElement("span");
        b2.className = "gl-badge";
        b2.textContent = item.subBadge;
        badges.appendChild(b2);
      }
      if (item.volume) {
        var bVol = doc.createElement("span");
        bVol.className = "gl-badge";
        bVol.textContent = formatVolumeBadge(item.volume);
        badges.appendChild(bVol);
      }
      head.appendChild(badges);

      var letterTag = doc.createElement("span");
      letterTag.className = "gl-en";
      letterTag.textContent = item.initial;
      head.appendChild(letterTag);
      card.appendChild(head);

      var titleEl = doc.createElement("div");
      titleEl.className = "gl-title";
      titleEl.textContent = item.title;
      card.appendChild(titleEl);

      if (item.sub) {
        var subEl = doc.createElement("div");
        subEl.className = "gl-en";
        subEl.textContent = item.sub;
        card.appendChild(subEl);
      }

      if (item.plain) {
        var plainBox = doc.createElement("div");
        plainBox.className = "gl-plain-box";
        var plainTag = doc.createElement("span");
        plainTag.className = "gl-plain-tag";
        plainTag.textContent = L.plainBadge;
        plainBox.appendChild(plainTag);
        plainBox.appendChild(doc.createTextNode(item.plain));
        card.appendChild(plainBox);
      }

      if (item.def) {
        var defEl = doc.createElement("p");
        defEl.className = "gl-def";
        defEl.textContent = (item.kind === "term" ? L.formalLabel : "") + item.def;
        card.appendChild(defEl);
      }

      if (item.relatedLabs && item.relatedLabs.length) {
        var labLinksRow = doc.createElement("div");
        labLinksRow.className = "gl-lab-row";
        for (var li = 0; li < item.relatedLabs.length; li++) {
          var meta = resolveLabMeta(item.relatedLabs[li], data, LANG, REPO_PREFIX);
          if (meta && isSafeHref(meta.url)) {
            var aLab = doc.createElement("a");
            aLab.className = "gl-lab-btn";
            aLab.href = meta.url;
            aLab.textContent = L.openLabPrefix + meta.badge + " →";
            aLab.title = meta.title;
            labLinksRow.appendChild(aLab);
          }
        }
        if (labLinksRow.childNodes.length) {
          card.appendChild(labLinksRow);
        }
      }

      var foot = doc.createElement("div");
      foot.className = "gl-foot";
      var refSpan = doc.createElement("span");
      refSpan.textContent = L.refPrefix + (item.ref || L.refFallback);
      foot.appendChild(refSpan);
      if (item.url && isSafeHref(item.url)) {
        var link = doc.createElement("a");
        link.href = item.url;
        link.textContent = L.gotoChapter;
        foot.appendChild(link);
      }
      card.appendChild(foot);
      gridEl.appendChild(card);
    }
  }

  function render(typesetDebounceMs) {
    renderVolumeFilters();
    renderCategoryButtons();
    renderLetters();
    renderLabFilters();
    renderCards();
    scheduleMathTypeset([gridEl], typeof typesetDebounceMs === "number" ? typesetDebounceMs : 16);
  }

  function applyHash() {
    var h = (root.location && root.location.hash ? root.location.hash : "").replace(/^#/, "");
    if (!h) return;
    state.cat = "all";
    state.vol = "ALL";
    state.letter = "ALL";
    state.lab = "ALL";
    state.q = "";
    if (searchInput) searchInput.value = "";
    state.targetId = h;
    render(16);
    var target = doc.getElementById(h);
    if (target && typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  if (searchInput) {
    searchInput.addEventListener("input", function () {
      state.q = searchInput.value || "";
      state.targetId = "";
      render(90);
    });
  }

  var rulesDetails = rulesEl && typeof rulesEl.closest === "function" ? rulesEl.closest("details") : null;
  if (rulesDetails) {
    rulesDetails.addEventListener("toggle", function () {
      if (rulesDetails.open && rulesEl && !rulesEl.querySelector("mjx-container")) {
        scheduleMathTypeset([rulesEl], 0);
      }
    });
  }

  root.addEventListener("hashchange", applyHash);
  renderRules();
  render(16);
  applyHash();
})(typeof globalThis !== "undefined" ? globalThis : window);
