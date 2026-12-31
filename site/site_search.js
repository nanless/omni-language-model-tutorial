/* Offline Site Search Engine & UI v3 (dependency-free, zero-CDN, XSS-hardened, BM25 + 2-gram + QA direct) */
(function (root) {
  "use strict";

  var UI = {"dialog_label": "站内离线搜索", "input_placeholder": "直接提问题（如“为什么听不出反讽”“怎么做语音Agent”），或搜术语、公式、习题、实验…", "close_label": "关闭搜索 (Esc)", "clear_label": "清空", "loading": "正在加载离线搜索索引…", "load_error": "离线搜索索引加载失败，请确认 search_index.js 与当前页面位于正确相对路径。", "retry": "重试", "empty_hint": "可直接用白话提问（已内置 96 条零基础高频问答直达与中英混输拆词），或点选小白高频痛点：", "no_results": "未找到与当前关键词匹配的内容，请换用更简短的核心词（如“反讽 / blank / 电流声 / 打断”）。", "result_count_prefix": "找到 ", "result_count_suffix": " 条匹配结果", "result_truncated_prefix": "（显示前 ", "result_truncated_suffix": " 条）", "keyboard_hint": "↑↓ 选择 · Enter 跳转 · Esc 关闭 · Ctrl/Cmd+K 或 / 打开", "filter_all": "全部", "filter_qa": "💡 常见疑问直达", "filter_chapter_section": "章节正文", "filter_glossary": "术语与符号", "filter_architecture": "架构图鉴", "filter_ecosystem": "生态与 API", "filter_exercise": "习题", "filter_handbook_section": "实战手册", "filter_lab": "实验室", "quick_queries": ["听不出反讽", "CTC blank", "4-bit 电流声", "全双工打断", "每分钟多少钱", "商用许可红绿灯"], "stopwords": ["为什么要有", "为什么会", "有什么用", "怎么解决", "怎么才能", "为什么有", "怎么做", "如何做", "为什么", "什么是", "会怎样", "怎么", "如何", "啥是", "为啥", "要有", "到底", "请问", "的", "了", "吗", "呢", "啊"], "synonyms": [["频谱图", "梅尔谱", "对数梅尔", "log-mel", "mel", "stft", "短时傅里叶", "spectrogram"], ["打断", "插话", "抢话", "barge-in", "bargein", "回滚", "rollback", "全双工", "duplex"], ["基频", "音高", "f0", "pitch", "声调", "四声", "共振峰"], ["词错率", "字错率", "wer", "cer", "mer", "cpwer", "归一化"], ["量化", "rvq", "fsq", "int4", "int8", "4-bit", "4bit", "w4a16", "sqnr", "异构量化", "压缩", "码本"], ["4-bit", "4bit", "int4", "w4a16"], ["电流声", "滋滋", "杂音", "爆音", "蜂鸣", "金属味", "伪影"], ["反讽", "阴阳怪气", "语气", "副语言", "情绪", "sarcasm", "prosody"], ["blank", "空白符", "空白符号"], ["agent", "语音智能体", "智能体", "voice agent"], ["每分钟多少钱", "多少钱", "每分钟成本", "价目", "定价", "计费", "划算", "盈亏平衡", "usd/min", "pricing"], ["流匹配", "ot-cfm", "cfm", "flow matching", "直线流", "扩散", "ode", "蒸馏"], ["停服", "弃用", "退市", "下线", "倒计时", "eol", "deprecated", "shutdown", "lifecycle"], ["回声", "aec", "erle", "nlms", "自打断", "回声消除"], ["延迟", "ttfa", "v2v", "rtf", "rtfx", "itl", "实时率", "首音"], ["声码器", "vocoder", "code2wav", "snake", "ola", "爆音", "hann"], ["强化学习", "grpo", "gspo", "diffro", "duplexpo", "dpo", "simpo", "rl", "奖励"], ["许可证", "许可", "商用", "商用许可", "开源协议", "license", "apache", "cc-by-nc", "gpl", "红绿灯"], ["水印", "溯源", "c2pa", "synthid", "深伪", "watermark", "deepfake"], ["位置编码", "rope", "tmrope", "旋转位置编码", "时钟"], ["感受野", "seanet", "空洞卷积", "因果卷积", "dilated"], ["吉布斯", "gibbs", "振铃"], ["窗函数", "cola", "nola", "wola", "hann"], ["撞车", "冲突", "符号冲突", "collision"]]};
  var MAX_RESULTS = 40;
  var SNIPPET_RADIUS = 72;
  var CJK_CHAR_RE = /[\u3400-\u4dbf\u4e00-\u9fff]/;
  var CJK_ONLY_RE = /^[\u3400-\u4dbf\u4e00-\u9fff]+$/;
  var FILTER_KINDS = [
    { key: "all", label: UI.filter_all },
    { key: "qa", label: UI.filter_qa || "FAQ" },
    { key: "chapter_section", label: UI.filter_chapter_section },
    { key: "glossary", label: UI.filter_glossary },
    { key: "architecture", label: UI.filter_architecture || "Architectures" },
    { key: "ecosystem", label: UI.filter_ecosystem || "Ecosystem" },
    { key: "exercise", label: UI.filter_exercise },
    { key: "handbook_section", label: UI.filter_handbook_section },
    { key: "lab", label: UI.filter_lab }
  ];

  var STOPWORDS_LIST = (function () {
    var raw = Array.isArray(UI.stopwords) ? UI.stopwords : [];
    var out = [];
    for (var i = 0; i < raw.length; i++) {
      var w = String(raw[i] || "").toLowerCase().trim();
      if (w) out.push(w);
    }
    out.sort(function (a, b) {
      return b.length - a.length;
    });
    return out;
  })();

  var STOPWORDS_ASCII = (function () {
    var set = Object.create(null);
    for (var i = 0; i < STOPWORDS_LIST.length; i++) {
      if (!CJK_CHAR_RE.test(STOPWORDS_LIST[i])) {
        set[STOPWORDS_LIST[i]] = true;
      }
    }
    return set;
  })();

  var STOPWORDS_CJK = (function () {
    var arr = [];
    for (var i = 0; i < STOPWORDS_LIST.length; i++) {
      if (CJK_CHAR_RE.test(STOPWORDS_LIST[i])) {
        arr.push(STOPWORDS_LIST[i]);
      }
    }
    return arr;
  })();

  var SYNONYM_LOOKUP = (function () {
    var map = Object.create(null);
    var groups = Array.isArray(UI.synonyms) ? UI.synonyms : [];
    for (var g = 0; g < groups.length; g++) {
      var grp = groups[g];
      if (!Array.isArray(grp)) continue;
      var normGrp = [];
      for (var i = 0; i < grp.length; i++) {
        var v = String(grp[i] || "").toLowerCase().trim();
        if (v) normGrp.push(v);
      }
      for (var j = 0; j < normGrp.length; j++) {
        var key = normGrp[j];
        if (!map[key]) map[key] = [];
        for (var k = 0; k < normGrp.length; k++) {
          if (normGrp[k] !== key && map[key].indexOf(normGrp[k]) === -1) {
            map[key].push(normGrp[k]);
          }
        }
      }
    }
    return map;
  })();

  var DOMAIN_CJK_TERMS = (function () {
    var keys = Object.keys(SYNONYM_LOOKUP);
    var out = [];
    for (var i = 0; i < keys.length; i++) {
      if (CJK_ONLY_RE.test(keys[i]) && keys[i].length >= 2) {
        out.push(keys[i]);
      }
    }
    out.sort(function (a, b) {
      return b.length - a.length;
    });
    return out;
  })();

  function expandTokenVariants(tok) {
    var alts = SYNONYM_LOOKUP[tok];
    if (!alts || !alts.length) {
      return [tok];
    }
    return [tok].concat(alts);
  }

  /* ---------------- Security & URL Helpers ---------------- */

  function hasControlChars(str) {
    for (var i = 0; i < str.length; i++) {
      var code = str.charCodeAt(i);
      if (code <= 0x1f || code === 0x7f) {
        return true;
      }
    }
    return false;
  }

  function isSafeRelativeUrl(raw) {
    if (typeof raw !== "string") {
      return false;
    }
    var url = raw.trim();
    if (!url || hasControlChars(url)) {
      return false;
    }
    if (url.charAt(0) === "/" || url.indexOf("\\") !== -1) {
      return false;
    }
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(url)) {
      return false;
    }
    var pathPart = url.split(/[?#]/)[0];
    if (pathPart.indexOf(":") !== -1 && pathPart.indexOf(":") < (pathPart.indexOf("/") === -1 ? pathPart.length : pathPart.indexOf("/"))) {
      return false;
    }
    return true;
  }

  function resolveBasePrefixFromSrc(src) {
    if (typeof src !== "string" || !src) {
      return "";
    }
    var clean = src.split(/[?#]/)[0].trim();
    var slash = clean.lastIndexOf("/");
    if (slash < 0) {
      return "";
    }
    var prefix = clean.slice(0, slash + 1);
    return isSafeRelativeUrl(prefix) ? prefix : "";
  }

  function detectBasePrefix(doc) {
    if (!doc) {
      return "";
    }
    if (doc.currentScript && typeof doc.currentScript.getAttribute === "function") {
      var curSrc = doc.currentScript.getAttribute("src") || "";
      if (/(?:^|\/)site_search\.js(?:[?#]|$)/.test(curSrc)) {
        return resolveBasePrefixFromSrc(curSrc);
      }
    }
    var scripts = doc.getElementsByTagName ? doc.getElementsByTagName("script") : [];
    for (var i = scripts.length - 1; i >= 0; i--) {
      var attr = scripts[i].getAttribute ? scripts[i].getAttribute("src") : "";
      if (attr && /(?:^|\/)site_search\.js(?:[?#]|$)/.test(attr)) {
        return resolveBasePrefixFromSrc(attr);
      }
    }
    return "";
  }

  function resolveEntryUrl(entryUrl, basePrefix) {
    if (!isSafeRelativeUrl(entryUrl)) {
      return null;
    }
    var prefix = typeof basePrefix === "string" && isSafeRelativeUrl(basePrefix) ? basePrefix : "";
    var combined = prefix + entryUrl.trim();
    return isSafeRelativeUrl(combined) ? combined : null;
  }

  /* ---------------- Normalization, Boundary Split, Stopwords & BM25 Ranking ---------------- */

  function normalizeText(value) {
    if (value === null || value === undefined) {
      return "";
    }
    var s = String(value);
    if (typeof s.normalize === "function") {
      s = s.normalize("NFKC");
    }
    return s.toLowerCase();
  }

  function splitCjkLatinBoundaries(str) {
    var s = String(str || "");
    s = s.replace(/([\u3400-\u4dbf\u4e00-\u9fff])([a-z0-9#])/g, "$1 $2");
    s = s.replace(/([a-z0-9])([\u3400-\u4dbf\u4e00-\u9fff])/g, "$1 $2");
    return s;
  }

  function cleanPunctuation(str) {
    return String(str || "")
      .replace(/[?!,;:"'()\[\]{}<>|~\u3000-\u303f\uff01-\uff0f\uff1a-\uff20\uff3b-\uff40\uff5b-\uff65\u2018-\u201f\u2026\u00b7]/g, " ")
      .replace(/(?:^|\s)[-+./]+(?:\s|$)/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function stripStopwords(normStr) {
    var s = splitCjkLatinBoundaries(cleanPunctuation(normStr));
    if (!s) {
      return "";
    }
    if (CJK_CHAR_RE.test(s) && STOPWORDS_CJK.length) {
      for (var i = 0; i < STOPWORDS_CJK.length; i++) {
        var sw = STOPWORDS_CJK[i];
        if (sw.length === 1) {
          /* Strip single-char modal/structural particles only at segment edges or surrounded by CJK */
          s = s.split(sw).join(" ");
        } else if (s.indexOf(sw) !== -1) {
          s = s.split(sw).join(" ");
        }
      }
    }
    var parts = s.split(/\s+/);
    var kept = [];
    for (var j = 0; j < parts.length; j++) {
      var p = parts[j].replace(/^[-+./]+|[-+./]+$/g, "");
      if (!p) continue;
      if (parts.length > 1 && STOPWORDS_ASCII[p]) continue;
      kept.push(p);
    }
    return kept.join(" ").trim();
  }

  function tokenize(query) {
    var norm = normalizeText(query).trim();
    if (!norm) {
      return [];
    }
    var stripped = stripStopwords(norm);
    var base = stripped || splitCjkLatinBoundaries(cleanPunctuation(norm));
    if (!base) {
      return [];
    }
    var parts = base.split(/\s+/);
    var seen = Object.create(null);
    var tokens = [];
    for (var i = 0; i < parts.length; i++) {
      var t = parts[i].replace(/^[-+./]+|[-+./]+$/g, "");
      if (t && !seen[t]) {
        seen[t] = true;
        tokens.push(t);
      }
    }
    return tokens;
  }

  function extractCjkBigrams(tok) {
    var out = [];
    if (!tok || !CJK_ONLY_RE.test(tok) || tok.length < 2) {
      return out;
    }
    var seen = Object.create(null);
    for (var i = 0; i <= tok.length - 2; i++) {
      var bg = tok.slice(i, i + 2);
      if (!seen[bg]) {
        seen[bg] = true;
        out.push(bg);
      }
    }
    return out;
  }

  function extractDomainSubterms(tok) {
    var out = [];
    if (!tok || !CJK_ONLY_RE.test(tok) || tok.length < 3) {
      return out;
    }
    var seen = Object.create(null);
    for (var i = 0; i < DOMAIN_CJK_TERMS.length; i++) {
      var term = DOMAIN_CJK_TERMS[i];
      if (term.length < tok.length && tok.indexOf(term) !== -1 && !seen[term]) {
        seen[term] = true;
        out.push(term);
      }
    }
    return out;
  }

  function extractQueryUnits(tokens) {
    var units = [];
    for (var i = 0; i < tokens.length; i++) {
      var tok = tokens[i];
      var variants = expandTokenVariants(tok);
      var subterms = extractDomainSubterms(tok);
      var bigrams = (CJK_ONLY_RE.test(tok) && tok.length >= 3) ? extractCjkBigrams(tok) : [];
      units.push({
        tok: tok,
        variants: variants,
        subterms: subterms,
        bigrams: bigrams
      });
    }
    return units;
  }

  function extractIdCodes(entry) {
    var codes = [];
    if (entry.id) {
      var idNorm = normalizeText(entry.id).trim();
      codes.push(idNorm);
      var colonIdx = idNorm.indexOf(":");
      if (colonIdx >= 0 && colonIdx + 1 < idNorm.length) {
        codes.push(idNorm.slice(colonIdx + 1));
      }
    }
    if (entry.code) {
      codes.push(normalizeText(entry.code).trim());
    }
    if (entry.badge) {
      var badgeNorm = normalizeText(entry.badge).trim();
      codes.push(badgeNorm);
      var segs = badgeNorm.split(/[\u00b7|\s,/]+/);
      for (var i = 0; i < segs.length; i++) {
        if (segs[i]) {
          codes.push(segs[i]);
        }
      }
    }
    return codes;
  }

  function hasExactWord(haystack, token) {
    if (!haystack || !token) {
      return false;
    }
    var idx = 0;
    while ((idx = haystack.indexOf(token, idx)) !== -1) {
      var beforeOk = idx === 0 || /[\s,;:()\[\]{}<>"'`/|·\u3000-\u303f\uff01-\uff20]/.test(haystack.charAt(idx - 1));
      var end = idx + token.length;
      var afterOk = end === haystack.length || /[\s,;:()\[\]{}<>"'`/|·\u3000-\u303f\uff01-\uff20]/.test(haystack.charAt(end));
      if (beforeOk && afterOk) {
        return true;
      }
      idx = end;
    }
    return false;
  }

  function countOccurrences(haystack, needle) {
    if (!haystack || !needle) {
      return 0;
    }
    var count = 0;
    var pos = 0;
    while ((pos = haystack.indexOf(needle, pos)) !== -1) {
      count += 1;
      pos += needle.length;
      if (count >= 6) break;
    }
    return count;
  }

  function prepareEntryCache(entry) {
    if (entry._normCache) {
      return entry._normCache;
    }
    var title = normalizeText(entry.title);
    var docTitle = normalizeText(entry.doc_title);
    var keywords = normalizeText(entry.keywords);
    var text = normalizeText(entry.text);
    var badge = normalizeText(entry.badge);
    var idNorm = normalizeText(entry.id);
    var combined = title + " " + docTitle + " " + keywords + " " + text + " " + badge + " " + idNorm;
    var cache = {
      title: title,
      docTitle: docTitle,
      keywords: keywords,
      text: text,
      badge: badge,
      idNorm: idNorm,
      idCodes: extractIdCodes(entry),
      combined: combined,
      docLen: Math.max(20, title.length + text.length)
    };
    entry._normCache = cache;
    return cache;
  }

  function computeIdfMap(entries, units) {
    var N = entries.length || 1;
    var idfMap = Object.create(null);
    var keysToCheck = [];
    var seen = Object.create(null);

    function register(term) {
      if (term && !seen[term]) {
        seen[term] = true;
        keysToCheck.push(term);
      }
    }

    for (var i = 0; i < units.length; i++) {
      register(units[i].tok);
      for (var s = 0; s < units[i].subterms.length; s++) {
        register(units[i].subterms[s]);
      }
      for (var b = 0; b < units[i].bigrams.length; b++) {
        register(units[i].bigrams[b]);
      }
    }

    for (var k = 0; k < keysToCheck.length; k++) {
      var term = keysToCheck[k];
      var variants = expandTokenVariants(term);
      var df = 0;
      for (var e = 0; e < entries.length; e++) {
        var c = prepareEntryCache(entries[e]);
        for (var v = 0; v < variants.length; v++) {
          if (c.combined.indexOf(variants[v]) !== -1) {
            df += 1;
            break;
          }
        }
      }
      idfMap[term] = Math.log(1 + (N - df + 0.5) / (df + 0.5));
    }
    return idfMap;
  }

  function bm25FieldScore(cache, term, avgDocLen) {
    var tfTitle = countOccurrences(cache.title, term);
    var tfKw = countOccurrences(cache.keywords, term);
    var tfBadge = countOccurrences(cache.badge, term) + countOccurrences(cache.idNorm, term);
    var tfDoc = countOccurrences(cache.docTitle, term);
    var tfText = countOccurrences(cache.text, term);
    var k1 = 1.2;
    /* BM25F: normalize title length independently and weight title field above body */
    var titleLenNorm = 1 - 0.72 + 0.72 * (Math.max(8, cache.title.length) / 22);
    var titleSat = tfTitle > 0 ? (2.8 * (tfTitle * (k1 + 1)) / (tfTitle + k1 * titleLenNorm)) : 0;
    var bodyTf = tfKw * 2.4 + tfBadge * 1.8 + tfDoc * 1.1 + tfText * 1.0;
    var bodyLenNorm = 1 - 0.45 + 0.45 * (cache.docLen / (avgDocLen || 220));
    var bodySat = bodyTf > 0 ? ((bodyTf * (k1 + 1)) / (bodyTf + k1 * bodyLenNorm)) : 0;
    var total = titleSat + bodySat;
    if (total <= 0) {
      return 0;
    }
    var bonus = 0;
    if (tfTitle > 0) {
      bonus += (cache.title.indexOf(term) === 0 ? 1.8 : 1.0);
      if (hasExactWord(cache.title, term)) bonus += 1.2;
    } else if (tfKw > 0 && hasExactWord(cache.keywords, term)) {
      bonus += 0.7;
    }
    return total + bonus;
  }

  function scoreEntry(entry, tokens, fullQueryNorm, idfMap, avgDocLen) {
    if (!entry || !tokens || !tokens.length) {
      return 0;
    }
    var cache = prepareEntryCache(entry);
    var kind = entry.kind || "";
    var units = extractQueryUnits(tokens);
    var idf = idfMap || Object.create(null);
    var avgDl = avgDocLen || 220;
    var cleanedFull = stripStopwords(fullQueryNorm || "");

    var score = 0;
    var exactIdHit = false;

    /* 1. Exact ID / code / full-query phrase boosts */
    var rawFullClean = cleanPunctuation(fullQueryNorm || "");
    if (rawFullClean) {
      for (var c = 0; c < cache.idCodes.length; c++) {
        if (cache.idCodes[c] === rawFullClean || (cleanedFull && cache.idCodes[c] === cleanedFull)) {
          score += 280;
          exactIdHit = true;
          break;
        }
      }
      if (cache.title.indexOf(rawFullClean) !== -1) {
        score += (cache.title.indexOf(rawFullClean) === 0 ? 140 : 105);
      } else if (cleanedFull && cleanedFull.length >= 2 && cache.title.indexOf(cleanedFull) !== -1) {
        score += (cache.title.indexOf(cleanedFull) === 0 ? 120 : 95);
      }
      if (cleanedFull && cleanedFull.length >= 2 && cache.keywords.indexOf(cleanedFull) !== -1) {
        score += 72;
      }
      if (cleanedFull && cleanedFull.length >= 2 && cache.text.indexOf(cleanedFull) !== -1) {
        score += 36;
      }
    }

    /* 2. Per-token relaxed BM25 + 2-gram + domain subterm scoring */
    var matchedPrimary = 0;
    var directPrimary = 0;
    var titleHitPrimary = 0;

    for (var u = 0; u < units.length; u++) {
      var unit = units[u];
      var tok = unit.tok;
      var unitIdf = typeof idf[tok] === "number" ? Math.max(0.6, idf[tok]) : 2.0;

      /* Exact ID code hit per token */
      for (var jc = 0; jc < cache.idCodes.length; jc++) {
        if (cache.idCodes[jc] === tok) {
          score += 240;
          exactIdHit = true;
          break;
        }
      }

      var bestVarScore = 0;
      var matchedDirect = false;
      for (var v = 0; v < unit.variants.length; v++) {
        var variant = unit.variants[v];
        if (cache.combined.indexOf(variant) === -1) continue;
        var fs = bm25FieldScore(cache, variant, avgDl);
        var mult = (v === 0 ? 1.0 : 0.76);
        var candScore = fs * unitIdf * 18.0 * mult;
        if (candScore > bestVarScore) {
          bestVarScore = candScore;
          matchedDirect = (v === 0);
        }
      }

      if (bestVarScore > 0) {
        score += bestVarScore;
        matchedPrimary += 1;
        if (matchedDirect) directPrimary += 1;
        if (cache.title.indexOf(tok) !== -1) titleHitPrimary += 1;
        if ((kind === "glossary" || kind === "exercise" || kind === "ecosystem" || kind === "qa") &&
            (cache.title === tok || hasExactWord(cache.title, tok) || hasExactWord(cache.keywords, tok))) {
          score += 26;
        }
        continue;
      }

      /* Fallback for compound CJK queries: domain subterms + Chinese 2-grams */
      var subScore = 0;
      var subHits = 0;
      for (var si = 0; si < unit.subterms.length; si++) {
        var st = unit.subterms[si];
        var stVars = expandTokenVariants(st);
        var stIdf = typeof idf[st] === "number" ? Math.max(0.8, idf[st]) : 2.2;
        for (var sv = 0; sv < stVars.length; sv++) {
          if (cache.combined.indexOf(stVars[sv]) !== -1) {
            subScore += bm25FieldScore(cache, stVars[sv], avgDl) * stIdf * 15.0 * (sv === 0 ? 1.0 : 0.78);
            subHits += 1;
            break;
          }
        }
      }

      var bgScore = 0;
      var bgHits = 0;
      var bgMaxIdf = 0;
      for (var bi = 0; bi < unit.bigrams.length; bi++) {
        var bg = unit.bigrams[bi];
        if (cache.combined.indexOf(bg) !== -1) {
          var bgIdf = typeof idf[bg] === "number" ? Math.max(0.5, idf[bg]) : 1.6;
          if (bgIdf > bgMaxIdf) bgMaxIdf = bgIdf;
          bgScore += bm25FieldScore(cache, bg, avgDl) * bgIdf * 7.5;
          bgHits += 1;
        }
      }

      var bgRatio = unit.bigrams.length ? (bgHits / unit.bigrams.length) : 0;
      if (subHits > 0 || bgRatio >= 0.34 || (bgHits >= 1 && bgMaxIdf >= 3.0)) {
        score += subScore + bgScore;
        matchedPrimary += (subHits > 0 || bgRatio >= 0.5) ? 1.0 : 0.65;
        if (subHits > 0 && cache.title.indexOf(unit.subterms[0]) !== -1) {
          titleHitPrimary += 0.7;
        }
      }
    }

    if (matchedPrimary <= 0 && !exactIdHit) {
      return 0;
    }

    var coverage = Math.min(1.0, matchedPrimary / units.length);
    if (!exactIdHit && units.length >= 3 && coverage < 0.34) {
      return 0;
    }

    /* Smooth relaxed coverage curve: rewards full coverage strongly without hard 0-hit cliff */
    var covFactor = 0.32 + 0.68 * coverage * coverage;
    if (coverage >= 0.99 && units.length >= 2) {
      covFactor *= 1.48;
    }
    score *= covFactor;

    if (titleHitPrimary >= units.length && units.length >= 2) {
      score += 48;
      /* Title proximity & conciseness bonus: reward titles where query terms sit close together */
      var firstPos = cache.title.indexOf(units[0].tok);
      var lastPos = cache.title.indexOf(units[units.length - 1].tok);
      if (firstPos !== -1 && lastPos !== -1) {
        var span = Math.abs(lastPos - firstPos);
        if (span <= 14) {
          score += 55;
        }
      }
      /* Soft intent alignment: if raw query prefix (e.g. interrogative lead) also starts title */
      if (rawFullClean && rawFullClean.length >= 3 && cache.title.indexOf(rawFullClean.slice(0, 3)) === 0) {
        score += 48;
      }
    }

    /* High-priority boost for curated beginner QA direct answers (when not overridden by exact ID) */
    if (kind === "qa") {
      if (!exactIdHit) {
        if (coverage >= 0.8 || directPrimary >= 1) {
          score = score * 1.38 + 40;
        } else {
          score += 18;
        }
      }
    } else if (kind === "glossary" || kind === "chapter_section") {
      score += 2;
    } else if (kind === "architecture" || kind === "ecosystem" || kind === "lab" || kind === "handbook_section") {
      score += 1;
    }

    return Math.round(score * 10) / 10;
  }

  function searchIndex(indexData, query, activeKind) {
    var tokens = tokenize(query);
    var fullQueryNorm = normalizeText(query).trim();
    var entries = indexData && Array.isArray(indexData.entries) ? indexData.entries : [];
    var counts = {
      all: 0,
      qa: 0,
      chapter_section: 0,
      glossary: 0,
      architecture: 0,
      ecosystem: 0,
      exercise: 0,
      handbook_section: 0,
      lab: 0
    };
    var matchedAll = [];

    if (!tokens.length) {
      return {
        tokens: tokens,
        counts: counts,
        totalForKind: 0,
        results: []
      };
    }

    var units = extractQueryUnits(tokens);
    var idfMap = computeIdfMap(entries, units);
    var totalLen = 0;
    for (var l = 0; l < entries.length; l++) {
      totalLen += prepareEntryCache(entries[l]).docLen;
    }
    var avgDocLen = entries.length ? (totalLen / entries.length) : 220;

    var highlightTokens = [];
    function pushHl(t) {
      if (t && highlightTokens.indexOf(t) === -1) {
        highlightTokens.push(t);
      }
    }
    for (var ti = 0; ti < units.length; ti++) {
      for (var vi = 0; vi < units[ti].variants.length; vi++) {
        pushHl(units[ti].variants[vi]);
      }
      for (var si = 0; si < units[ti].subterms.length; si++) {
        pushHl(units[ti].subterms[si]);
      }
      for (var bi = 0; bi < units[ti].bigrams.length; bi++) {
        pushHl(units[ti].bigrams[bi]);
      }
    }

    for (var i = 0; i < entries.length; i++) {
      var entry = entries[i];
      var s = scoreEntry(entry, tokens, fullQueryNorm, idfMap, avgDocLen);
      if (s > 0) {
        counts.all += 1;
        if (Object.prototype.hasOwnProperty.call(counts, entry.kind)) {
          counts[entry.kind] += 1;
        }
        if (!activeKind || activeKind === "all" || entry.kind === activeKind) {
          matchedAll.push({ entry: entry, score: s, order: i });
        }
      }
    }

    matchedAll.sort(function (a, b) {
      if (b.score !== a.score) {
        return b.score - a.score;
      }
      return a.order - b.order;
    });

    return {
      tokens: tokens,
      highlightTokens: highlightTokens,
      counts: counts,
      totalForKind: matchedAll.length,
      results: matchedAll.slice(0, MAX_RESULTS)
    };
  }

  /* ---------------- Safe Highlighting & Snippet Extraction ---------------- */

  function buildNormalizedCharMap(raw) {
    var lower = "";
    var map = [];
    for (var i = 0; i < raw.length; i++) {
      var ch = raw.charAt(i);
      var code = raw.charCodeAt(i);
      if (code >= 0xd800 && code <= 0xdbff && i + 1 < raw.length) {
        var next = raw.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          ch = raw.slice(i, i + 2);
        }
      }
      var normCh = normalizeText(ch);
      for (var j = 0; j < normCh.length; j++) {
        lower += normCh.charAt(j);
        map.push({ start: i, end: i + ch.length });
      }
      if (ch.length === 2) {
        i += 1;
      }
    }
    return { norm: lower, map: map };
  }

  function findHighlightIntervals(rawText, tokens) {
    if (!rawText || !tokens || !tokens.length) {
      return [];
    }
    var mapped = buildNormalizedCharMap(rawText);
    var norm = mapped.norm;
    var map = mapped.map;
    var intervals = [];

    for (var i = 0; i < tokens.length; i++) {
      var tok = tokens[i];
      if (!tok) {
        continue;
      }
      var pos = 0;
      while ((pos = norm.indexOf(tok, pos)) !== -1) {
        var startInfo = map[pos];
        var endInfo = map[pos + tok.length - 1];
        if (startInfo && endInfo) {
          intervals.push([startInfo.start, endInfo.end]);
        }
        pos += tok.length;
      }
    }

    if (!intervals.length) {
      return [];
    }
    intervals.sort(function (a, b) {
      return a[0] - b[0] || a[1] - b[1];
    });
    var merged = [intervals[0]];
    for (var m = 1; m < intervals.length; m++) {
      var prev = merged[merged.length - 1];
      var cur = intervals[m];
      if (cur[0] <= prev[1]) {
        if (cur[1] > prev[1]) {
          prev[1] = cur[1];
        }
      } else {
        merged.push(cur);
      }
    }
    return merged;
  }

  function buildHighlightParts(rawText, tokens) {
    var text = rawText ? String(rawText) : "";
    if (!text) {
      return [];
    }
    var merged = findHighlightIntervals(text, tokens);
    if (!merged.length) {
      return [{ text: text, mark: false }];
    }
    var parts = [];
    var cursor = 0;
    for (var i = 0; i < merged.length; i++) {
      var seg = merged[i];
      if (seg[0] > cursor) {
        parts.push({ text: text.slice(cursor, seg[0]), mark: false });
      }
      parts.push({ text: text.slice(seg[0], seg[1]), mark: true });
      cursor = seg[1];
    }
    if (cursor < text.length) {
      parts.push({ text: text.slice(cursor), mark: false });
    }
    return parts;
  }

  var LATEX_SYMBOL_MAP = {
    alpha: "\u03b1", beta: "\u03b2", gamma: "\u03b3", delta: "\u03b4",
    epsilon: "\u03b5", varepsilon: "\u03b5", zeta: "\u03b6", eta: "\u03b7",
    theta: "\u03b8", vartheta: "\u03b8", iota: "\u03b9", kappa: "\u03ba",
    lambda: "\u03bb", mu: "\u03bc", nu: "\u03bd", xi: "\u03be",
    pi: "\u03c0", rho: "\u03c1", sigma: "\u03c3", tau: "\u03c4",
    upsilon: "\u03c5", phi: "\u03c6", varphi: "\u03c6", chi: "\u03c7",
    psi: "\u03c8", omega: "\u03c9",
    Gamma: "\u0393", Delta: "\u0394", Theta: "\u0398", Lambda: "\u039b",
    Xi: "\u039e", Pi: "\u03a0", Sigma: "\u03a3", Phi: "\u03a6",
    Psi: "\u03a8", Omega: "\u03a9",
    times: "\u00d7", cdot: "\u00b7", pm: "\u00b1", mp: "\u2213", div: "\u00f7",
    to: "\u2192", rightarrow: "\u2192", leftarrow: "\u2190", leftrightarrow: "\u2194",
    longrightarrow: "\u2192", xrightarrow: "\u2192",
    Rightarrow: "\u21d2", implies: "\u21d2", Longrightarrow: "\u21d2",
    Leftrightarrow: "\u21d4", iff: "\u21d4", Longleftrightarrow: "\u21d4", mapsto: "\u21a6",
    approx: "\u2248", equiv: "\u2261", sim: "\u223c", simeq: "\u2243", triangleq: "\u225c",
    neq: "\u2260", ne: "\u2260", le: "\u2264", leq: "\u2264", ge: "\u2265", geq: "\u2265",
    lt: "<", gt: ">", ll: "\u226a", gg: "\u226b",
    prec: "\u227a", succ: "\u227b", preceq: "\u227c", succeq: "\u227d",
    infty: "\u221e", partial: "\u2202", nabla: "\u2207",
    sum: "\u2211", prod: "\u220f", int: "\u222b", in: "\u2208", notin: "\u2209",
    subset: "\u2282", subseteq: "\u2286", subsetneq: "\u228a", cup: "\u222a", bigcup: "\u22c3", cap: "\u2229",
    forall: "\u2200", exists: "\u2203", propto: "\u221d",
    wedge: "\u2227", land: "\u2227", vee: "\u2228", lor: "\u2228", neg: "\u00ac", models: "\u22a8",
    dots: "\u2026", ldots: "\u2026", cdots: "\u22ef", ell: "\u2113",
    varnothing: "\u2205", emptyset: "\u2205",
    uparrow: "\u2191", downarrow: "\u2193",
    quad: " ", qquad: " ",
    top: "\u1d40", circ: "\u00b0", perp: "\u22a5", odot: "\u2299", oplus: "\u2295", star: "*", angle: "\u2220",
    langle: "\u27e8", rangle: "\u27e9",
    Vert: "\u2016", lVert: "\u2016", rVert: "\u2016", parallel: "\u2016",
    lvert: "|", rvert: "|", vert: "|", mid: "|", middle: "", colon: ":",
    lfloor: "\u230a", rfloor: "\u230b", lceil: "\u2308", rceil: "\u2309"
  };

  function readBalancedBrace(str, pos) {
    var n = str.length;
    while (pos < n && /\s/.test(str.charAt(pos))) {
      pos += 1;
    }
    if (pos >= n || str.charAt(pos) !== "{") {
      return null;
    }
    var depth = 0;
    var start = pos + 1;
    for (var i = pos; i < n; i++) {
      var ch = str.charAt(i);
      if (ch === "\\" && i + 1 < n) {
        i += 1;
        continue;
      }
      if (ch === "{") {
        depth += 1;
      } else if (ch === "}") {
        depth -= 1;
        if (depth === 0) {
          return { body: str.slice(start, i), next: i + 1 };
        }
      }
    }
    return null;
  }

  function replaceBalancedFracs(str) {
    var out = "";
    var i = 0;
    var n = str.length;
    var headRe = /^\\(?:d|t)?frac(?![A-Za-z])/;
    while (i < n) {
      if (str.charAt(i) === "\\") {
        var m = headRe.exec(str.slice(i));
        if (m) {
          var numRes = readBalancedBrace(str, i + m[0].length);
          if (numRes) {
            var denRes = readBalancedBrace(str, numRes.next);
            if (denRes) {
              out += "(" + replaceBalancedFracs(numRes.body) + ")/(" + replaceBalancedFracs(denRes.body) + ")";
              i = denRes.next;
              continue;
            }
          }
          i += m[0].length;
          continue;
        }
      }
      out += str.charAt(i);
      i += 1;
    }
    return out;
  }

  function replaceBalancedSqrt(str) {
    var out = "";
    var i = 0;
    var n = str.length;
    var headRe = /^\\sqrt(?:\[[^\]]*\])?(?![A-Za-z])/;
    while (i < n) {
      if (str.charAt(i) === "\\") {
        var m = headRe.exec(str.slice(i));
        if (m) {
          var argRes = readBalancedBrace(str, i + m[0].length);
          if (argRes) {
            out += "\u221a(" + replaceBalancedSqrt(argRes.body) + ")";
            i = argRes.next;
            continue;
          }
          i += m[0].length;
          continue;
        }
      }
      out += str.charAt(i);
      i += 1;
    }
    return out;
  }

  function flattenTexMath(inner) {
    var s = String(inner || "");
    s = s.replace(/\\tag\*?\s*\{[^{}]*\}/g, "");
    s = s.replace(/\\begin\{bmatrix\}/g, "[").replace(/\\end\{bmatrix\}/g, "]");
    s = s.replace(/\\begin\{pmatrix\}/g, "(").replace(/\\end\{pmatrix\}/g, ")");
    s = s.replace(/\\begin\{vmatrix\}/g, "|").replace(/\\end\{vmatrix\}/g, "|");
    s = s.replace(/\\begin\{[A-Za-z*]+\}(?:\{[^}]*\})?(?:\[[^\]]*\])?/g, " ");
    s = s.replace(/\\end\{[A-Za-z*]+\}/g, " ");
    s = s.replace(/\\\\(?:\s*\[[^\]]*\])?/g, "; ");
    s = s.replace(/(^|[^A-Za-z])&(?![A-Za-z]*;)/g, "$1 ");
    s = s.replace(/(\\[A-Za-z]+)(?=\\)/g, "$1 ");
    s = s.replace(/\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|bigg|Bigg|big|Big|middle|displaystyle)\b/g, "");
    s = s.replace(/\\(?:,|;|:|!|\s)/g, " ");
    s = s.replace(/\\%/g, "%").replace(/\\\|/g, "\u2016").replace(/\\\{/g, "{").replace(/\\\}/g, "}");
    for (var pass = 0; pass < 4; pass++) {
      s = s.replace(/\\(?:mathrm|text|textbf|textit|mathbf|boldsymbol|mathit|mathcal|mathbb|mathsf|mathtt|mathfrak|mathscr|operatorname|widehat|widetilde|hat|bar|tilde|vec|dot|ddot|overline|underline|underbrace|mathrel)\s*\{([^{}]*)\}/g, "$1");
      s = replaceBalancedSqrt(s);
    }
    s = replaceBalancedFracs(s);
    for (var pass2 = 0; pass2 < 2; pass2++) {
      s = s.replace(/\\(?:mathrm|text|textbf|textit|mathbf|boldsymbol|mathit|mathcal|mathbb|mathsf|mathtt|mathfrak|mathscr|operatorname|widehat|widetilde|hat|bar|tilde|vec|dot|ddot|overline|underline|underbrace|mathrel)\s*\{([^{}]*)\}/g, "$1");
      s = replaceBalancedSqrt(s);
    }
    s = s.replace(/\\(?:mathrm|text|textbf|textit|mathbf|boldsymbol|mathit|mathcal|mathbb|mathsf|mathtt|mathfrak|mathscr|operatorname|widehat|widetilde|hat|bar|tilde|vec|dot|ddot|overline|underline|underbrace|mathrel)\s*\{/g, "");
    s = s.replace(/\\([A-Za-z]+)/g, function (_m, cmd) {
      if (Object.prototype.hasOwnProperty.call(LATEX_SYMBOL_MAP, cmd)) {
        return LATEX_SYMBOL_MAP[cmd];
      }
      return cmd;
    });
    s = s.replace(/[_^]\{([^{}]{1,12})\}/g, function (m, body) {
      return m.charAt(0) + body;
    });
    s = s.replace(/[{}]/g, "");
    s = s.replace(/\^\s*\u1d40/g, "\u1d40");
    s = s.replace(/\^\s*\u00b0/g, "\u00b0");
    s = s.replace(/\s*;\s*(?=[\]\)])/g, "").replace(/,\s*;\s*/g, "; ").replace(/\[\s+/g, "[").replace(/\s+\]/g, "]");
    return s.replace(/\s+/g, " ").trim();
  }

  var CURRENCY_TOKEN_RE = /(^|[^\\])(\$[0-9]+(?:[.,][0-9]+)*(?:[kKMB](?![A-Za-z_(])(?:\s*(?:USD|CNY|RMB|ARR))?|\s*(?:\/(?:(?:1[Mm]|1[Kk]|M|K|k|min|hr|sec|mo|yr|day|token|tokens|tok|char|chars|req|call|GB|MB)\b|[\u66f2\u6b21\u5206\u6708\u5e74\u5343\u4e07]|\u5206\u949f|\u5c0f\u65f6|\u767e\u4e07)|USD|CNY|RMB|ARR|\u4e07|\u4ebf|\u7f8e\u5143|\u5143|\u6bcf))?)(?![0-9A-Za-z_\\^{\u0370-\u03ff\u2200-\u22ff$]|[.,:][0-9]|\/(?!\$|\s)|\s*[\\+\-*=<>\u2264\u2265\u2260\u2248\u00d7\u00b7]|\s+\/\s+(?!\$|1[MmKk]\b|min\b|hr\b|mo\b|yr\b|token|\u6bcf|\u767e\u4e07)[0-9A-Za-z\\]|\s*\/\s*\(|\s+[A-Z](?:[_^\s\u00d7(]|$)|[A-Z]\(|\s+[a-z][_^])/g;

  function cleanLatexForDisplay(raw) {
    if (raw === null || raw === undefined) {
      return "";
    }
    var s = String(raw);
    if (s.indexOf("$") === -1 && s.indexOf("\\") === -1) {
      return s.replace(/\s+/g, " ").trim();
    }
    s = s.replace(/\$\$([\s\S]*?)\$\$/g, function (_m, inner) {
      return " " + flattenTexMath(inner) + " ";
    });
    s = s.replace(/\\\[([\s\S]*?)\\\]/g, function (_m, inner) {
      return " " + flattenTexMath(inner) + " ";
    });
    s = s.replace(/\\\(([\s\S]*?)\\\)/g, function (_m, inner) {
      return flattenTexMath(inner);
    });
    var protectedCurrencies = [];
    s = s.replace(CURRENCY_TOKEN_RE, function (_full, lead, tok) {
      var idx = protectedCurrencies.length;
      protectedCurrencies.push(tok);
      return lead + "\uE000CUR" + idx + "\uE001";
    });
    s = s.replace(/(^|[^\\])\$(?!\s)([^$\n]{0,359}[^\s$\\])\$/g, function (_full, lead, inner) {
      return lead + flattenTexMath(inner);
    });
    if (/\\(?:begin|end|tag|mathrm|text|mathbf|boldsymbol|frac|dfrac|tfrac|sigma|alpha|beta|gamma|delta|Delta|eta|theta|lambda|mu|pi|omega|top|langle|rangle|lVert|rVert|lvert|rvert|lfloor|rfloor|lceil|rceil|odot|middle|mid|varnothing|emptyset|times|cdot|to|approx|le|leq|ge|geq|neq|sum|sqrt|log|ln|exp|sin|cos|tan|left|right|uparrow|downarrow|%|,|\s)/.test(s)) {
      s = flattenTexMath(s);
    }
    s = s.replace(/\$(?=[\\A-Za-z_^{(\[\u0370-\u03ff\u2200-\u22ff])/g, "");
    s = s.replace(/\$(?=[0-9][0-9.,]*\/[\\A-Za-z\u0370-\u03ff\u2200-\u22ff0-9])/g, "");
    s = s.replace(/([A-Za-z0-9)\u0370-\u03ff\u2200-\u22ff])\$/g, "$1");
    s = s.replace(/([=<>\u2264\u2265\u2260\u2248])\s*\$(?=\s|$)/g, "$1");
    s = s.replace(/\\[A-Za-z]{0,16}\s*(?:\.{3}|\u2026)?$/g, "");
    if (protectedCurrencies.length) {
      s = s.replace(/\uE000CUR(\d+)\uE001/g, function (_m, idxStr) {
        return protectedCurrencies[Number(idxStr)] || "";
      });
    }
    s = s.replace(/\s+/g, " ").trim();
    return s;
  }

  function extractSnippet(rawText, tokens) {
    var text = cleanLatexForDisplay(rawText);
    if (!text) {
      return "";
    }
    if (text.length <= SNIPPET_RADIUS * 2 + 24) {
      return text;
    }
    var intervals = findHighlightIntervals(text, tokens);
    if (!intervals.length) {
      return text.slice(0, SNIPPET_RADIUS * 2) + "...";
    }
    var first = intervals[0][0];
    var start = Math.max(0, first - SNIPPET_RADIUS);
    var end = Math.min(text.length, start + SNIPPET_RADIUS * 2 + 24);
    if (end - start < SNIPPET_RADIUS * 2 && start > 0) {
      start = Math.max(0, end - SNIPPET_RADIUS * 2);
    }
    var prefix = start > 0 ? "..." : "";
    var suffix = end < text.length ? "..." : "";
    return prefix + text.slice(start, end) + suffix;
  }

  function appendHighlightedText(doc, container, rawText, tokens) {
    var parts = buildHighlightParts(rawText, tokens);
    for (var i = 0; i < parts.length; i++) {
      if (parts[i].mark) {
        var mark = doc.createElement("mark");
        mark.className = "omni-search-mark";
        mark.textContent = parts[i].text;
        container.appendChild(mark);
      } else {
        container.appendChild(doc.createTextNode(parts[i].text));
      }
    }
  }

  /* Export pure helpers when loaded inside Node.js for unit testing */
  if (typeof module !== "undefined" && module && module.exports) {
    module.exports = {
      isSafeRelativeUrl: isSafeRelativeUrl,
      resolveBasePrefixFromSrc: resolveBasePrefixFromSrc,
      resolveEntryUrl: resolveEntryUrl,
      normalizeText: normalizeText,
      splitCjkLatinBoundaries: splitCjkLatinBoundaries,
      stripStopwords: stripStopwords,
      tokenize: tokenize,
      extractCjkBigrams: extractCjkBigrams,
      extractQueryUnits: extractQueryUnits,
      expandTokenVariants: expandTokenVariants,
      computeIdfMap: computeIdfMap,
      scoreEntry: scoreEntry,
      searchIndex: searchIndex,
      cleanLatexForDisplay: cleanLatexForDisplay,
      extractSnippet: extractSnippet,
      buildHighlightParts: buildHighlightParts
    };
  }

  /* ---------------- Browser UI Controller ---------------- */

  var doc = root && root.document;
  if (!doc || typeof doc.createElement !== "function") {
    return;
  }

  var basePrefix = detectBasePrefix(doc);
  var indexPromise = null;
  var loadedIndex = null;
  var loadError = false;
  var activeKind = "all";
  var activeIndex = -1;
  var lastTrigger = null;
  var currentResults = [];
  var isOpen = false;
  var dom = null;

  function loadIndex() {
    if (loadedIndex) {
      return Promise.resolve(loadedIndex);
    }
    if (root.OMNI_SITE_SEARCH_INDEX && Array.isArray(root.OMNI_SITE_SEARCH_INDEX.entries)) {
      loadedIndex = root.OMNI_SITE_SEARCH_INDEX;
      loadError = false;
      return Promise.resolve(loadedIndex);
    }
    if (indexPromise) {
      return indexPromise;
    }
    var scriptUrl = resolveEntryUrl("search_index.js", basePrefix);
    if (!scriptUrl) {
      loadError = true;
      return Promise.reject(new Error("Invalid search index path"));
    }
    indexPromise = new Promise(function (resolve, reject) {
      var script = doc.createElement("script");
      script.src = scriptUrl;
      script.async = true;
      script.onload = function () {
        if (root.OMNI_SITE_SEARCH_INDEX && Array.isArray(root.OMNI_SITE_SEARCH_INDEX.entries)) {
          loadedIndex = root.OMNI_SITE_SEARCH_INDEX;
          loadError = false;
          resolve(loadedIndex);
        } else {
          loadError = true;
          indexPromise = null;
          reject(new Error("Invalid search index payload"));
        }
      };
      script.onerror = function () {
        loadError = true;
        indexPromise = null;
        reject(new Error("Failed to load search_index.js"));
      };
      (doc.head || doc.body || doc.documentElement).appendChild(script);
    });
    return indexPromise;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function isEditableTarget(el) {
    if (!el || !el.tagName) {
      return false;
    }
    var tag = el.tagName.toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") {
      return true;
    }
    if (el.isContentEditable) {
      return true;
    }
    if (typeof el.getAttribute === "function" && el.getAttribute("contenteditable") !== null && el.getAttribute("contenteditable") !== "false") {
      return true;
    }
    return false;
  }

  function openEnclosingDetails(hash) {
    if (!hash || hash.charAt(0) !== "#") {
      return;
    }
    var id;
    try {
      id = decodeURIComponent(hash.slice(1));
    } catch (_err) {
      id = hash.slice(1);
    }
    if (!id) {
      return;
    }
    var target = doc.getElementById(id);
    if (!target) {
      return;
    }
    if (typeof root.ensureArchiveOpenForTarget === "function") {
      root.ensureArchiveOpenForTarget(target);
    } else {
      var node = target;
      while (node && node !== doc.body) {
        if (node.tagName && node.tagName.toLowerCase() === "details" && !node.open) {
          node.open = true;
        }
        node = node.parentNode;
      }
    }
    if (typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function isSamePageUrl(href) {
    if (!href) {
      return false;
    }
    var hashPos = href.indexOf("#");
    if (hashPos === -1) {
      return false;
    }
    var pathPart = href.slice(0, hashPos);
    if (!pathPart) {
      return true;
    }
    try {
      var target = new URL(href, root.location.href);
      var current = new URL(root.location.href);
      return target.origin === current.origin && target.pathname === current.pathname && Boolean(target.hash);
    } catch (_err) {
      return false;
    }
  }

  function navigateToResult(entry) {
    if (!entry || !entry.url) {
      return;
    }
    var safeUrl = resolveEntryUrl(entry.url, basePrefix);
    if (!safeUrl) {
      return;
    }
    var samePage = isSamePageUrl(safeUrl);
    var hashPos = safeUrl.indexOf("#");
    var hash = hashPos >= 0 ? safeUrl.slice(hashPos) : "";
    closeDialog();
    if (samePage && hash) {
      if (root.location.hash !== hash) {
        root.location.hash = hash;
      }
      setTimeout(function () {
        openEnclosingDetails(hash);
      }, 0);
    } else {
      root.location.href = safeUrl;
    }
  }

  function ensureDom() {
    if (dom) {
      return dom;
    }
    var backdrop = doc.createElement("div");
    backdrop.className = "omni-search-backdrop";
    backdrop.hidden = true;
    backdrop.setAttribute("role", "presentation");

    var dialog = doc.createElement("div");
    dialog.className = "omni-search-dialog";
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-label", UI.dialog_label);

    var header = doc.createElement("div");
    header.className = "omni-search-header";

    var input = doc.createElement("input");
    input.type = "search";
    input.className = "omni-search-input";
    input.placeholder = UI.input_placeholder;
    input.autocomplete = "off";
    input.spellcheck = false;
    input.setAttribute("aria-label", UI.dialog_label);
    input.setAttribute("aria-controls", "omni-search-results");
    input.setAttribute("aria-autocomplete", "list");

    var clearBtn = doc.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "omni-search-clear";
    clearBtn.textContent = UI.clear_label;
    clearBtn.hidden = true;

    var closeBtn = doc.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "omni-search-close";
    closeBtn.setAttribute("aria-label", UI.close_label);
    closeBtn.textContent = "Esc";

    header.appendChild(input);
    header.appendChild(clearBtn);
    header.appendChild(closeBtn);

    var chips = doc.createElement("div");
    chips.className = "omni-search-chips";
    chips.setAttribute("role", "tablist");

    var status = doc.createElement("div");
    status.className = "omni-search-status";
    status.setAttribute("aria-live", "polite");

    var results = doc.createElement("div");
    results.id = "omni-search-results";
    results.className = "omni-search-results";
    results.setAttribute("role", "listbox");

    var footer = doc.createElement("div");
    footer.className = "omni-search-footer";
    footer.textContent = UI.keyboard_hint;

    dialog.appendChild(header);
    dialog.appendChild(chips);
    dialog.appendChild(status);
    dialog.appendChild(results);
    dialog.appendChild(footer);
    backdrop.appendChild(dialog);
    doc.body.appendChild(backdrop);

    dom = {
      backdrop: backdrop,
      dialog: dialog,
      input: input,
      clearBtn: clearBtn,
      closeBtn: closeBtn,
      chips: chips,
      status: status,
      results: results
    };

    backdrop.addEventListener("click", function (e) {
      if (e.target === backdrop) {
        closeDialog();
      }
    });

    closeBtn.addEventListener("click", function () {
      closeDialog();
    });

    clearBtn.addEventListener("click", function () {
      dom.input.value = "";
      activeIndex = -1;
      render();
      dom.input.focus();
    });

    input.addEventListener("input", function () {
      activeIndex = -1;
      render();
    });

    dialog.addEventListener("keydown", function (e) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        moveActive(1);
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        moveActive(-1);
        return;
      }
      if (e.key === "Enter" && doc.activeElement === dom.input) {
        if (activeIndex >= 0 && activeIndex < currentResults.length) {
          e.preventDefault();
          navigateToResult(currentResults[activeIndex].entry);
        }
        return;
      }
      if (e.key === "Tab") {
        var focusable = dialog.querySelectorAll(
          'button:not([disabled]):not([hidden]), input:not([disabled]), a[href]:not([hidden])'
        );
        if (!focusable.length) {
          return;
        }
        var first = focusable[0];
        var last = focusable[focusable.length - 1];
        if (e.shiftKey && doc.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && doc.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    });

    return dom;
  }

  function moveActive(delta) {
    if (!dom || !currentResults.length) {
      return;
    }
    if (activeIndex === -1) {
      activeIndex = delta > 0 ? 0 : currentResults.length - 1;
    } else {
      activeIndex = (activeIndex + delta + currentResults.length) % currentResults.length;
    }
    updateActiveHighlight();
  }

  function updateActiveHighlight() {
    if (!dom) {
      return;
    }
    var items = dom.results.querySelectorAll(".omni-search-item");
    for (var i = 0; i < items.length; i++) {
      var selected = i === activeIndex;
      items[i].classList.toggle("is-active", selected);
      items[i].setAttribute("aria-selected", selected ? "true" : "false");
      if (selected) {
        dom.input.setAttribute("aria-activedescendant", items[i].id);
        if (typeof items[i].scrollIntoView === "function") {
          items[i].scrollIntoView({ block: "nearest" });
        }
      }
    }
    if (activeIndex < 0 || activeIndex >= items.length) {
      dom.input.removeAttribute("aria-activedescendant");
    }
  }

  function getLoadedKindTotal(kindKey) {
    var idx = loadedIndex || (root.OMNI_SITE_SEARCH_INDEX && Array.isArray(root.OMNI_SITE_SEARCH_INDEX.entries) ? root.OMNI_SITE_SEARCH_INDEX : null);
    if (!idx || kindKey === "all") {
      return -1;
    }
    if (idx.counts && typeof idx.counts[kindKey] === "number") {
      return idx.counts[kindKey];
    }
    if (Array.isArray(idx.entries)) {
      var total = 0;
      for (var j = 0; j < idx.entries.length; j++) {
        if (idx.entries[j] && idx.entries[j].kind === kindKey) {
          total += 1;
        }
      }
      return total;
    }
    return -1;
  }

  function renderFilterChips(counts) {
    clearNode(dom.chips);
    if (activeKind !== "all" && getLoadedKindTotal(activeKind) === 0) {
      activeKind = "all";
    }
    for (var i = 0; i < FILTER_KINDS.length; i++) {
      (function (kindInfo) {
        if (kindInfo.key !== "all" && getLoadedKindTotal(kindInfo.key) === 0) {
          return;
        }
        var btn = doc.createElement("button");
        btn.type = "button";
        btn.className = "omni-search-chip" + (activeKind === kindInfo.key ? " is-active" : "");
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", activeKind === kindInfo.key ? "true" : "false");
        var countText = counts && typeof counts[kindInfo.key] === "number" ? " (" + counts[kindInfo.key] + ")" : "";
        btn.textContent = kindInfo.label + countText;
        btn.addEventListener("click", function () {
          activeKind = kindInfo.key;
          activeIndex = -1;
          render();
          dom.input.focus();
        });
        dom.chips.appendChild(btn);
      })(FILTER_KINDS[i]);
    }
  }

  function renderQuickQueries() {
    var wrap = doc.createElement("div");
    wrap.className = "omni-search-empty";

    var hint = doc.createElement("p");
    hint.className = "omni-search-hint";
    hint.textContent = UI.empty_hint;
    wrap.appendChild(hint);

    var quickRow = doc.createElement("div");
    quickRow.className = "omni-search-quick";
    for (var i = 0; i < UI.quick_queries.length; i++) {
      (function (qText) {
        var chip = doc.createElement("button");
        chip.type = "button";
        chip.className = "omni-search-quick-btn";
        chip.textContent = qText;
        chip.addEventListener("click", function () {
          dom.input.value = qText;
          activeKind = "all";
          activeIndex = -1;
          render();
          dom.input.focus();
        });
        quickRow.appendChild(chip);
      })(UI.quick_queries[i]);
    }
    wrap.appendChild(quickRow);
    dom.results.appendChild(wrap);
  }

  function formatResultCount(total, shown) {
    var suffix = UI.result_count_suffix;
    if (total === 1 && UI.result_count_singular) {
      suffix = UI.result_count_singular;
    }
    var msg = UI.result_count_prefix + total + suffix;
    if (total > shown) {
      msg += UI.result_truncated_prefix + shown + UI.result_truncated_suffix;
    }
    return msg;
  }

  function render() {
    if (!dom) {
      return;
    }
    var query = dom.input.value || "";
    dom.clearBtn.hidden = !query.trim();
    clearNode(dom.results);

    if (loadError) {
      renderFilterChips(null);
      dom.status.textContent = UI.load_error;
      var retryWrap = doc.createElement("div");
      retryWrap.className = "omni-search-empty";
      var retryBtn = doc.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "omni-search-quick-btn";
      retryBtn.textContent = UI.retry;
      retryBtn.addEventListener("click", function () {
        loadError = false;
        dom.status.textContent = UI.loading;
        loadIndex().then(render, render);
      });
      retryWrap.appendChild(retryBtn);
      dom.results.appendChild(retryWrap);
      return;
    }

    if (!loadedIndex) {
      renderFilterChips(null);
      dom.status.textContent = UI.loading;
      currentResults = [];
      return;
    }

    var searchOut = searchIndex(loadedIndex, query, activeKind);
    var hlTokens = searchOut.highlightTokens || searchOut.tokens;
    renderFilterChips(searchOut.tokens.length ? searchOut.counts : null);

    if (!searchOut.tokens.length) {
      currentResults = [];
      dom.status.textContent = "";
      renderQuickQueries();
      return;
    }

    currentResults = searchOut.results;
    dom.status.textContent = formatResultCount(searchOut.totalForKind, currentResults.length);

    if (!currentResults.length) {
      var noRes = doc.createElement("div");
      noRes.className = "omni-search-empty";
      noRes.textContent = UI.no_results;
      dom.results.appendChild(noRes);
      return;
    }

    if (activeIndex < 0) {
      activeIndex = 0;
    } else if (activeIndex >= currentResults.length) {
      activeIndex = currentResults.length - 1;
    }

    for (var i = 0; i < currentResults.length; i++) {
      (function (idx, item) {
        var entry = item.entry;
        var safeHref = resolveEntryUrl(entry.url, basePrefix);
        var link = doc.createElement("a");
        link.id = "omni-search-opt-" + idx;
        link.className = "omni-search-item" + (entry.kind === "qa" ? " omni-search-item--qa" : "") + (idx === activeIndex ? " is-active" : "");
        link.setAttribute("role", "option");
        link.setAttribute("aria-selected", idx === activeIndex ? "true" : "false");
        if (safeHref) {
          link.setAttribute("href", safeHref);
        }
        link.addEventListener("click", function (e) {
          if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) {
            e.preventDefault();
            navigateToResult(entry);
          }
        });
        link.addEventListener("mouseenter", function () {
          activeIndex = idx;
          updateActiveHighlight();
        });

        var meta = doc.createElement("div");
        meta.className = "omni-search-meta";

        if (entry.badge) {
          var badge = doc.createElement("span");
          badge.className = "omni-search-badge" + (entry.kind === "qa" ? " omni-search-badge--qa" : "");
          badge.textContent = String(entry.badge);
          meta.appendChild(badge);
        }
        if (entry.doc_title) {
          var docTitle = doc.createElement("span");
          docTitle.className = "omni-search-doc";
          docTitle.textContent = String(entry.doc_title);
          meta.appendChild(docTitle);
        }
        link.appendChild(meta);

        var title = doc.createElement("div");
        title.className = "omni-search-title";
        appendHighlightedText(doc, title, cleanLatexForDisplay(entry.title || entry.id || ""), hlTokens);
        link.appendChild(title);

        var snippetText = extractSnippet(entry.text || entry.keywords || "", hlTokens);
        if (snippetText) {
          var snippet = doc.createElement("div");
          snippet.className = "omni-search-snippet";
          appendHighlightedText(doc, snippet, snippetText, hlTokens);
          link.appendChild(snippet);
        }

        dom.results.appendChild(link);
      })(i, currentResults[i]);
    }
    updateActiveHighlight();
  }

  function openDialog(initialQuery, triggerEl) {
    ensureDom();
    if (triggerEl) {
      lastTrigger = triggerEl;
    } else if (!lastTrigger && doc.activeElement && doc.activeElement !== doc.body) {
      lastTrigger = doc.activeElement;
    }
    if (typeof initialQuery === "string") {
      dom.input.value = initialQuery;
    }
    dom.backdrop.hidden = false;
    dom.dialog.setAttribute("aria-modal", "true");
    isOpen = true;
    doc.documentElement.classList.add("omni-search-open");
    render();
    dom.input.focus();
    loadIndex().then(
      function () {
        if (isOpen) {
          render();
        }
      },
      function () {
        if (isOpen) {
          render();
        }
      }
    );
  }

  function closeDialog() {
    if (!dom || !isOpen) {
      return;
    }
    dom.backdrop.hidden = true;
    dom.dialog.removeAttribute("aria-modal");
    isOpen = false;
    doc.documentElement.classList.remove("omni-search-open");
    if (lastTrigger && typeof lastTrigger.focus === "function") {
      try {
        lastTrigger.focus();
      } catch (_err) {
        /* ignore detached trigger */
      }
    }
    lastTrigger = null;
  }

  function bindEvents() {
    doc.addEventListener("click", function (e) {
      var target = e.target;
      if (target && typeof target.closest === "function") {
        var trigger = target.closest("[data-open-omni-search]");
        if (trigger) {
          e.preventDefault();
          openDialog(undefined, trigger);
        }
      }
    });

    doc.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && isOpen) {
        e.preventDefault();
        closeDialog();
        return;
      }
      var key = e.key ? e.key.toLowerCase() : "";
      if ((e.ctrlKey || e.metaKey) && !e.altKey && key === "k") {
        e.preventDefault();
        if (isOpen) {
          dom.input.focus();
        } else {
          openDialog(undefined, doc.activeElement);
        }
        return;
      }
      if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !isOpen && !isEditableTarget(e.target)) {
        e.preventDefault();
        openDialog(undefined, e.target);
      }
    });

    try {
      var search = root.location && root.location.search ? root.location.search : "";
      if (search && search.indexOf("q=") !== -1) {
        var params = new URLSearchParams(search);
        var q = params.get("q");
        if (q !== null && q.trim() !== "") {
          var launch = function () {
            openDialog(q, null);
          };
          if (doc.readyState === "loading") {
            doc.addEventListener("DOMContentLoaded", launch, { once: true });
          } else {
            launch();
          }
        }
      }
    } catch (_err) {
      /* ignore malformed search string */
    }
  }

  bindEvents();
})(typeof globalThis !== "undefined" ? globalThis : window);
