/* Interactive English Glossary & Symbol Collision App (pure DOM API, zero innerHTML, zero CJK) */
(function () {
  "use strict";
  var data = window.OMNI_GLOSSARY_DATA;
  if (!data) return;

  var rootEl = document.getElementById("glossary-app");
  if (!rootEl) return;

  var searchInput = document.getElementById("gl-search");
  var catRow = document.getElementById("gl-cats");
  var letterRow = document.getElementById("gl-letters");
  var statusEl = document.getElementById("gl-status");
  var gridEl = document.getElementById("gl-grid");
  var rulesEl = document.getElementById("gl-rules-body");

  var state = {
    cat: "all",
    letter: "ALL",
    q: "",
    targetId: ""
  };

  var mathTimer = null;
  var mathChain = Promise.resolve();
  var mathPendingTargets = [];
  var mathStartupBound = false;
  var mathGridEpoch = 0;

  function addMathTargets(targets) {
    for (var i = 0; i < targets.length; i++) {
      var el = targets[i];
      if (el && mathPendingTargets.indexOf(el) === -1) {
        mathPendingTargets.push(el);
      }
    }
  }

  function safeTypesetClear(nodes) {
    var mjx = window.MathJax;
    if (!mjx || typeof mjx.typesetClear !== "function" || !nodes || !nodes.length) return;
    try {
      mjx.typesetClear(nodes);
    } catch (_e) {}
  }

  function flushMathTypeset() {
    var mjx = window.MathJax;
    if (!mjx) return;
    if (typeof mjx.typesetPromise !== "function") {
      if (mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function") {
        if (!mathStartupBound) {
          mathStartupBound = true;
          mjx.startup.promise.then(function () {
            mathStartupBound = false;
            flushMathTypeset();
          }, function () {
            mathStartupBound = false;
          });
        }
      } else if (!mathStartupBound) {
        mathStartupBound = true;
        var tries = 0;
        var poll = setInterval(function () {
          tries += 1;
          var cur = window.MathJax;
          if (cur && typeof cur.typesetPromise === "function") {
            clearInterval(poll);
            mathStartupBound = false;
            flushMathTypeset();
          } else if (cur && cur.startup && cur.startup.promise && typeof cur.startup.promise.then === "function") {
            clearInterval(poll);
            cur.startup.promise.then(function () {
              mathStartupBound = false;
              flushMathTypeset();
            }, function () {
              mathStartupBound = false;
            });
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
        var cur = window.MathJax;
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
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function norm(s) {
    return String(s || "").toLowerCase().trim();
  }

  function buildAllItems() {
    var items = [];
    var terms = Array.isArray(data.terms) ? data.terms : [];
    for (var i = 0; i < terms.length; i++) {
      var t = terms[i];
      items.push({
        kind: "term",
        id: t.id,
        badge: "#" + t.num,
        subBadge: t.abbr || "",
        title: t.en || t.term || "",
        sub: t.abbr ? ("Abbreviation: " + t.abbr) : "",
        def: t.def_en || t.plain || "",
        ref: t.ref,
        url: t.url,
        cat: t.cat,
        initial: t.initial || "#",
        searchBlob: norm(t.num + " " + t.en + " " + t.abbr + " " + t.def_en + " " + (t.plain || "") + " " + t.ref)
      });
    }
    var cols = Array.isArray(data.collisions) ? data.collisions : [];
    for (var c = 0; c < cols.length; c++) {
      var col = cols[c];
      items.push({
        kind: "collision",
        id: col.id,
        badge: "Collision Alert",
        subBadge: col.symbol,
        title: "High-Collision Symbol: " + (col.symbol_tex || col.symbol),
        sub: "Literature Conflict: " + col.conflict,
        def: "Unified Book Disambiguation: " + col.canonical,
        ref: col.chapters,
        url: col.url,
        cat: "symbols",
        initial: col.initial || "#",
        searchBlob: norm(col.symbol + " " + col.conflict + " " + col.canonical + " " + (col.plain || "") + " " + col.chapters + " collision symbol")
      });
    }
    var syms = Array.isArray(data.symbols) ? data.symbols : [];
    for (var s = 0; s < syms.length; s++) {
      var sym = syms[s];
      var defText = "Units & Anchor: " + (sym.anchor || "See Appendix A");
      if (sym.intuition) defText += " — " + sym.intuition;
      items.push({
        kind: "symbol",
        id: sym.id,
        badge: "Core Symbol",
        subBadge: sym.symbol,
        title: (sym.symbol_tex || sym.symbol) + " — " + sym.meaning,
        sub: sym.domain || "",
        def: defText,
        ref: sym.ref,
        url: sym.url,
        cat: "symbols",
        initial: sym.initial || "#",
        searchBlob: norm(sym.symbol + " " + sym.meaning + " " + sym.anchor + " " + (sym.intuition || "") + " " + (sym.plain || "") + " " + sym.ref + " " + sym.domain)
      });
    }
    return items;
  }

  var ALL_ITEMS = buildAllItems();

  function renderRules() {
    if (!rulesEl) return;
    safeTypesetClear([rulesEl]);
    clear(rulesEl);
    var rules = Array.isArray(data.rules_n1_n9) ? data.rules_n1_n9 : [];
    for (var i = 0; i < rules.length; i++) {
      var r = rules[i];
      var tr = document.createElement("tr");
      var cells = [r.id, r.dimension, r.convention, r.anti_collision];
      for (var j = 0; j < cells.length; j++) {
        var td = document.createElement("td");
        td.textContent = cells[j] || "";
        tr.appendChild(td);
      }
      rulesEl.appendChild(tr);
    }
    scheduleMathTypeset([rulesEl], 16);
  }

  function renderCategoryButtons() {
    clear(catRow);
    var cats = Array.isArray(data.categories) ? data.categories : [];
    var q = norm(state.q);
    for (var i = 0; i < cats.length; i++) {
      (function (catInfo) {
        var cnt = 0;
        for (var k = 0; k < ALL_ITEMS.length; k++) {
          var it = ALL_ITEMS[k];
          if (q && it.searchBlob.indexOf(q) === -1) continue;
          if (catInfo.id === "all" || it.cat === catInfo.id) cnt += 1;
        }
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (state.cat === catInfo.id ? " is-active" : "");
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", state.cat === catInfo.id ? "true" : "false");
        btn.textContent = catInfo.label_en + " (" + cnt + ")";
        btn.addEventListener("click", function () {
          state.cat = catInfo.id;
          render();
        });
        catRow.appendChild(btn);
      })(cats[i]);
    }
  }

  function renderLetters() {
    clear(letterRow);
    var letters = ["ALL"];
    for (var code = 65; code <= 90; code++) letters.push(String.fromCharCode(code));
    letters.push("Greek", "#");
    for (var i = 0; i < letters.length; i++) {
      (function (L) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-letter" + (state.letter === L ? " is-active" : "");
        btn.textContent = L === "ALL" ? "All" : L;
        btn.addEventListener("click", function () {
          state.letter = L;
          render();
        });
        letterRow.appendChild(btn);
      })(letters[i]);
    }
  }

  function renderCards() {
    mathGridEpoch += 1;
    safeTypesetClear([gridEl]);
    clear(gridEl);
    var q = norm(state.q);
    var matched = [];
    for (var i = 0; i < ALL_ITEMS.length; i++) {
      var it = ALL_ITEMS[i];
      if (state.cat !== "all" && it.cat !== state.cat) continue;
      if (state.letter !== "ALL" && it.initial !== state.letter) continue;
      if (q && it.searchBlob.indexOf(q) === -1) continue;
      matched.push(it);
    }

    statusEl.textContent =
      "Showing " + matched.length + " / " + ALL_ITEMS.length + " entries (" +
      (data.counts ? data.counts.terms : 0) + " terms + " +
      (data.counts ? data.counts.symbols : 0) + " core symbols + " +
      (data.counts ? data.counts.collisions : 0) + " collision alerts)";

    if (!matched.length) {
      var empty = document.createElement("p");
      empty.textContent = "No matching entries found. Clear filters or try an acronym (e.g., RVQ, OT-CFM, GRPO, FOA).";
      gridEl.appendChild(empty);
      return;
    }

    for (var j = 0; j < matched.length; j++) {
      var item = matched[j];
      var card = document.createElement("article");
      card.id = item.id;
      card.className = "gl-card" + (item.kind === "collision" ? " is-collision" : "") + (state.targetId === item.id ? " is-target" : "");

      var head = document.createElement("div");
      head.className = "gl-card-head";
      var badges = document.createElement("div");
      badges.className = "gl-badges";
      var b1 = document.createElement("span");
      b1.className = "gl-badge" + (item.kind === "collision" ? " gl-badge--warn" : (item.kind === "symbol" ? " gl-badge--ok" : ""));
      b1.textContent = item.badge;
      badges.appendChild(b1);
      if (item.subBadge) {
        var b2 = document.createElement("span");
        b2.className = "gl-badge";
        b2.textContent = item.subBadge;
        badges.appendChild(b2);
      }
      head.appendChild(badges);

      var letterTag = document.createElement("span");
      letterTag.className = "gl-en";
      letterTag.textContent = item.initial;
      head.appendChild(letterTag);
      card.appendChild(head);

      var titleEl = document.createElement("div");
      titleEl.className = "gl-title";
      titleEl.textContent = item.title;
      card.appendChild(titleEl);

      if (item.sub) {
        var subEl = document.createElement("div");
        subEl.className = "gl-en";
        subEl.textContent = item.sub;
        card.appendChild(subEl);
      }

      var defEl = document.createElement("p");
      defEl.className = "gl-def";
      defEl.textContent = item.def;
      card.appendChild(defEl);

      var foot = document.createElement("div");
      foot.className = "gl-foot";
      var refSpan = document.createElement("span");
      refSpan.textContent = "Home: " + (item.ref || "Monograph");
      foot.appendChild(refSpan);
      if (item.url) {
        var link = document.createElement("a");
        link.href = item.url;
        link.textContent = "Go to chapter →";
        foot.appendChild(link);
      }
      card.appendChild(foot);
      gridEl.appendChild(card);
    }
  }

  function render(typesetDebounceMs) {
    renderCategoryButtons();
    renderLetters();
    renderCards();
    scheduleMathTypeset([gridEl], typeof typesetDebounceMs === "number" ? typesetDebounceMs : 16);
  }

  function applyHash() {
    var h = (window.location.hash || "").replace(/^#/, "");
    if (!h) return;
    state.cat = "all";
    state.letter = "ALL";
    state.q = "";
    if (searchInput) searchInput.value = "";
    state.targetId = h;
    render(16);
    var target = document.getElementById(h);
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
  var rulesDetails = rulesEl ? rulesEl.closest("details") : null;
  if (rulesDetails) {
    rulesDetails.addEventListener("toggle", function () {
      if (rulesDetails.open && rulesEl && !rulesEl.querySelector("mjx-container")) {
        scheduleMathTypeset([rulesEl], 0);
      }
    });
  }
  window.addEventListener("hashchange", applyHash);
  renderRules();
  render(16);
  applyHash();
})();
