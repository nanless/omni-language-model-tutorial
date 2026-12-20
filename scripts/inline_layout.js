/* Shared publication layout. TeX, code, links and attributes remain intact. */
(function () {
  "use strict";
  const mathClass = "tutorial-math-tail";
  const idClass = "tutorial-exercise-id";
  const ignored = "pre,code,a,script,style,textarea,mjx-container";
  const idIgnored = "pre,code,script,style,textarea,mjx-container";
  const canonicalHashRe = /^#(?:sec-|e\d{2}[a-z]?-\d{2}$|eq-|fig-|course-|main-content$)/i;
  const hintSummaryRe = /💡|思路提示|常见误区|解题提示|提示(?=[：:（(\s]|与常见误区|$)|\b(?:intuition\s+hint|common\s+pitfalls?|hints?)\b/i;
  const solutionSummaryRe = /✅|参考答案|参考解答|完整解答|解答(?=[：:（(\s]|$)|答案(?=[：:（(\s]|$)|\b(?:reference\s+(?:answer|solution)|worked\s+solution|solutions?|answers?)\b/i;
  const suffix = /^[ \t\u00a0]*(?:(mV\/Pa|m\/s|rad\/s|rad\/m|deg\/s|μs|µs|ns|ms|s(?!\.\s*t\.)|dB\(A\)|dBFS|dBSPL|dB SPL|dBA|dBC|dB|kHz|MHz|Hz|ppm|rad|cm|mm|m|μPa|µPa|Pa|V|deg|°|%|％)(?:[²³])?(?=$|[\s，。；、：！？（）—,!?;:()\]\u4e00-\u9fff]|\.(?![A-Za-z]))(?:[ \t\u00a0]*[，。；、：！？）,.;:!?\]]+)?|[，。；、：！？）,.;:!?\]]+)/;
  let ready = false;
  let scheduled = false;
  let printing = false;

  function isNavDisclosure(el) {
    return !!(el && el.classList && (el.classList.contains("sidebar-drawer") || el.classList.contains("topnav-dropdown")));
  }

  function roots() {
    const candidates = Array.from(document.querySelectorAll(".main,.chap"));
    return candidates.filter(root => !candidates.some(other => other !== root && other.contains(root)));
  }

  function unwrapMath(root) {
    for (const wrapper of root.querySelectorAll("." + mathClass)) {
      const children = Array.from(wrapper.childNodes);
      wrapper.replaceWith(...children);
      // Merge only our adjacent ordinary text, never normalize a MathJax subtree.
      for (const node of children) {
        if (node.nodeType !== Node.TEXT_NODE) continue;
        while (node.nextSibling && node.nextSibling.nodeType === Node.TEXT_NODE) {
          node.data += node.nextSibling.data;
          node.nextSibling.remove();
        }
      }
    }
  }

  function protectExerciseIds(root) {
    let count = 0;
    {
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      const nodes = [];
      let node;
      while ((node = walker.nextNode())) {
        if (!node.parentElement.closest(idIgnored + ",." + idClass)) nodes.push(node);
      }
      for (const text of nodes) {
        // A filename/path or a longer identifier is not a stable exercise ID.
        const pattern = /(^|[^\p{L}\p{N}\p{M}_/\\.-])(E\d{2}[a-z]?-\d{2})(?![\p{L}\p{N}\p{M}_/\\-]|\.[\p{L}\p{N}\p{M}])/gu;
        const matches = Array.from(text.data.matchAll(pattern));
        for (const match of matches.reverse()) {
          const start = match.index + match[1].length;
          text.splitText(start + match[2].length);
          const middle = text.splitText(start);
          const span = document.createElement("span");
          span.className = idClass;
          middle.before(span);
          span.append(middle);
          count++;
        }
      }
      // Protect plain/linked handbook IDs (e.g. HB-03, HB-07) from mid-token line breaks
      // without changing their visual typography or link color.
      const hbNodes = [];
      const hbWalker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      while ((node = hbWalker.nextNode())) {
        if (!node.parentElement.closest(idIgnored + ",." + idClass + ",.tutorial-nowrap-id")) {
          if (/\bHB-\d{2}\b/.test(node.data)) hbNodes.push(node);
        }
      }
      for (const text of hbNodes) {
        const hbPattern = /(^|[^\p{L}\p{N}\p{M}_/\\.-])(HB-\d{2})(?![\p{L}\p{N}\p{M}_/\\-]|\.[\p{L}\p{N}\p{M}])/gu;
        const matches = Array.from(text.data.matchAll(hbPattern));
        for (const match of matches.reverse()) {
          const start = match.index + match[1].length;
          text.splitText(start + match[2].length);
          const middle = text.splitText(start);
          const span = document.createElement("span");
          span.className = "tutorial-nowrap-id";
          span.style.whiteSpace = "nowrap";
          span.style.wordBreak = "keep-all";
          span.style.overflowWrap = "normal";
          middle.before(span);
          span.append(middle);
          count++;
        }
      }
      // Protect backticked inline exercise/handbook IDs (e.g. `E11-02`, `E20-01–06`, `HB-03`, `HB-06 §3`, `HB-00–07`)
      // from splitting mid-token across lines while leaving fenced <pre><code> untouched.
      const codeIdRe = /^(?:E\d{2}[a-z]?-\d{2}(?:\s*[–/-]\s*(?:E\d{2}[a-z]?-\d{2}|\d{2}))?|HB-\d{2}(?:\s*[–/-]\s*(?:HB-\d{2}|\d{2})|\s+§[\d.]+)?)$/;
      for (const codeEl of root.querySelectorAll("code")) {
        if (codeEl.closest("pre")) continue;
        if (codeIdRe.test((codeEl.textContent || "").trim())) {
          codeEl.classList.add("tutorial-ex-id");
          codeEl.style.whiteSpace = "nowrap";
          codeEl.style.wordBreak = "keep-all";
          codeEl.style.overflowWrap = "normal";
        }
      }
    }
    return count;
  }

  function markShortLeads(root) {
    let count = 0;
    for (const paragraph of root.querySelectorAll("p")) {
      if (paragraph.closest("pre,code,a,script,style,textarea")) continue;
      const significant = Array.from(paragraph.childNodes).filter(node =>
        node.nodeType !== Node.TEXT_NODE || node.data.trim());
      const next = paragraph.nextElementSibling;
      const isEmptyAnchor = node =>
        node.nodeType === Node.ELEMENT_NODE &&
        node.tagName === "A" && node.id &&
        !node.hasAttribute("href") &&
        Array.from(node.childNodes).every(child =>
          child.nodeType === Node.TEXT_NODE && !child.data.trim());
      const isAnchorAlias = node =>
        node.nodeType === Node.ELEMENT_NODE &&
        node.tagName === "SPAN" && node.id &&
        node.classList.contains("anchor-alias") &&
        Array.from(node.childNodes).every(child =>
          child.nodeType === Node.TEXT_NODE && !child.data.trim());
      const anchorOnly = significant.length >= 1 &&
        significant.some(isEmptyAnchor) &&
        significant.every(node => isEmptyAnchor(node) || isAnchorAlias(node));
      paragraph.classList.toggle("tutorial-anchor-only", !!anchorOnly);
      const labelOnly = significant.length === 1 || (
        significant.length === 2 &&
        significant[1].nodeType === Node.TEXT_NODE &&
        /^[：:.。]$/.test(significant[1].data.trim()) &&
        significant[0].textContent.trim().length > 0);
      const nextIsDisplayMath = !!(next && next.tagName === "P" && (
        next.querySelector('mjx-container[display="true"]') ||
        /^\$\$/.test(next.textContent.trim())
      ));
      const trimmedPara = paragraph.textContent.trim();
      const shortColonToMath = trimmedPara.length > 0 && trimmedPara.length <= 90 &&
        /[：:]$/.test(trimmedPara) && nextIsDisplayMath;
      const short = (labelOnly &&
        significant[0].nodeType === Node.ELEMENT_NODE &&
        significant[0].tagName === "STRONG" &&
        trimmedPara.length <= 60 &&
        next && /^(P|UL|OL|BLOCKQUOTE)$/.test(next.tagName) &&
        next.textContent.trim().length > 0) || shortColonToMath;
      paragraph.classList.toggle("tutorial-short-lead", !!short);
      if (short) count++;

      const firstSig = significant[0];
      const firstStrong = firstSig && firstSig.nodeType === Node.ELEMENT_NODE &&
        firstSig.tagName === "STRONG" ? firstSig : null;
      const strongText = firstStrong ? firstStrong.textContent.trim() : "";
      const isExLead = !!(firstStrong && firstStrong.querySelector("." + idClass) &&
        /^E\d{2}[a-z]?-\d{2}\b/.test(strongText));
      const isSolutionLead = !isExLead &&
        /^(参考答案|解答|答案|解(?=[：:。.\s]|$)|(?:Reference\s+(?:Answer|Solution)|Solution|Answer)(?=\s*[：:.\s]|$))/i.test(strongText);
      const isProblemLead = !isExLead && !isSolutionLead &&
        /^(题目|问题|思考题|(?:Problem|Question|Exercise)(?=\s*[：:.\s\d]|$))/i.test(strongText);
      paragraph.classList.toggle("tutorial-exercise-lead", isExLead);
      paragraph.classList.toggle("tutorial-solution-lead", isSolutionLead);
      paragraph.classList.toggle("tutorial-problem-lead", isProblemLead);
    }
    for (const heading of root.querySelectorAll("h3,h4")) {
      const text = heading.textContent.trim();
      const isExerciseHeading = heading.tagName === "H4" &&
        /^(?:(?:练习|Exercise)\s+)?E\d{2}[a-z]?-\d{2}(?=$|[\s：:（(—–-])/i.test(text);
      const isWorked = !isExerciseHeading && heading.tagName === "H3" &&
        (/^(算例\s*\d|例\s*\d|Worked\s+Example\b)/i.test(text) || /完整手算|\bWorked\s+Example\b/i.test(text));
      heading.classList.toggle("tutorial-exercise-heading", isExerciseHeading);
      heading.classList.toggle("tutorial-worked-heading", isWorked);
    }
    for (const heading of root.querySelectorAll("h2,h3")) {
      const text = heading.textContent.trim();
      if (/参考文献|原始资料|延伸阅读|核心文献|References|Further Reading|Primary Sources/i.test(text)) {
        let sib = heading.nextElementSibling;
        while (sib && !/^H[1-6]$/.test(sib.tagName) && sib.tagName !== "HR") {
          if (sib.tagName === "OL" || sib.tagName === "UL") sib.classList.add("tutorial-bib-list");
          sib = sib.nextElementSibling;
        }
      }
    }
    for (const item of root.querySelectorAll("ol > li")) {
      const existingCard = item.querySelector(":scope > .tutorial-exercise-card");
      const scopeRoot = existingCard || item;
      const hasSolution = !!scopeRoot.querySelector(":scope > p.tutorial-solution-lead, :scope > details.tutorial-solution, :scope > details.tutorial-hint");
      const startsQuestion = /^(?:思考题|Question|Problem)\s*[：:]/i.test(scopeRoot.textContent.trim());
      if ((hasSolution || startsQuestion) && !existingCard) {
        const card = document.createElement("article");
        card.className = "tutorial-exercise-card";
        card.append(...Array.from(item.childNodes));
        item.append(card);
      }
      item.classList.toggle("tutorial-exercise-item", hasSolution || startsQuestion);
    }
    return count;
  }

  function classifyDisclosures(root, isPrintA4) {
    let count = 0;
    for (const details of root.querySelectorAll("details")) {
      if (isNavDisclosure(details)) continue;
      details.classList.add("tutorial-disclosure");
      const summary = details.querySelector(":scope > summary");
      const summaryText = summary ? summary.textContent.trim() : "";
      let isHint = details.classList.contains("tutorial-hint") || details.classList.contains("tutorial-hint-box");
      let isSolution = details.classList.contains("tutorial-solution") || details.classList.contains("tutorial-solution-box");
      if (!isHint && !isSolution) {
        const matchHint = hintSummaryRe.test(summaryText);
        const matchSol = solutionSummaryRe.test(summaryText);
        if (matchHint && !matchSol) isHint = true;
        else if (matchSol) isSolution = true;
        else if (matchHint) isHint = true;
      }
      if (isHint) {
        details.classList.add("tutorial-hint");
        if (isPrintA4) details.classList.add("tutorial-hint-box");
      } else if (isSolution) {
        details.classList.add("tutorial-solution");
        if (isPrintA4) details.classList.add("tutorial-solution-box");
      }
      if (isPrintA4) {
        if (!details.hasAttribute("open")) details.setAttribute("open", "");
      } else if (details.dataset.tutorialToggleBound !== "1") {
        details.dataset.tutorialToggleBound = "1";
        details.addEventListener("toggle", () => {
          syncDisclosureToolbars(root);
          if (details.open) {
            schedule();
            if (typeof window.fitWideDisplayMath === "function") {
              requestAnimationFrame(() => window.fitWideDisplayMath());
            }
          }
        });
      }
      count++;
    }
    return count;
  }

  function syncDisclosureToolbars(root) {
    const english = /^en(?:-|$)/i.test(document.documentElement.lang);
    for (const bar of root.querySelectorAll(".tutorial-disclosure-toolbar")) {
      for (const btn of bar.querySelectorAll("button.tutorial-disclosure-btn")) {
        const kind = btn.dataset.kind || "all";
        const selector = kind === "hint" ? "details.tutorial-hint"
          : (kind === "solution" ? "details.tutorial-solution" : "details.tutorial-disclosure");
        const targets = Array.from(root.querySelectorAll(selector));
        const allOpen = targets.length > 0 && targets.every(d => d.open);
        btn.setAttribute("aria-pressed", allOpen ? "true" : "false");
        if (kind === "hint") {
          btn.textContent = english
            ? (allOpen ? `💡 Collapse All Hints (${targets.length})` : `💡 Expand All Hints (${targets.length})`)
            : (allOpen ? `💡 收起全部提示 (${targets.length})` : `💡 展开全部提示 (${targets.length})`);
        } else if (kind === "solution") {
          btn.textContent = english
            ? (allOpen ? `✅ Collapse All Solutions (${targets.length})` : `✅ Expand All Solutions (${targets.length})`)
            : (allOpen ? `✅ 收起全部解答 (${targets.length})` : `✅ 展开全部解答 (${targets.length})`);
        } else {
          btn.textContent = english
            ? (allOpen ? `Collapse All Disclosures (${targets.length})` : `Expand All Disclosures (${targets.length})`)
            : (allOpen ? `收起全部折叠区 (${targets.length})` : `展开全部折叠区 (${targets.length})`);
        }
      }
    }
  }

  function initDisclosureToolbar(root, english) {
    const allDisclosures = Array.from(root.querySelectorAll("details.tutorial-disclosure"));
    if (!allDisclosures.length) return;
    if (root.querySelector(".tutorial-disclosure-toolbar")) {
      syncDisclosureToolbars(root);
      return;
    }
    const hints = allDisclosures.filter(d => d.classList.contains("tutorial-hint"));
    const solutions = allDisclosures.filter(d => d.classList.contains("tutorial-solution"));
    const kinds = [];
    if (hints.length > 0) kinds.push("hint");
    if (solutions.length > 0) kinds.push("solution");
    if (!kinds.length) kinds.push("all");

    const bar = document.createElement("div");
    bar.className = "tutorial-disclosure-toolbar";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", english ? "Exercise Hints and Solutions Controls" : "练习提示与解答展开控制");

    for (const kind of kinds) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tutorial-disclosure-btn";
      btn.dataset.kind = kind;
      btn.addEventListener("click", () => {
        const selector = kind === "hint" ? "details.tutorial-hint"
          : (kind === "solution" ? "details.tutorial-solution" : "details.tutorial-disclosure");
        const targets = Array.from(root.querySelectorAll(selector));
        const shouldOpen = !targets.every(d => d.open);
        for (const d of targets) d.open = shouldOpen;
        syncDisclosureToolbars(root);
        if (shouldOpen) {
          schedule();
          if (typeof window.fitWideDisplayMath === "function") {
            requestAnimationFrame(() => window.fitWideDisplayMath());
          }
        }
      });
      bar.append(btn);
    }

    // Place toolbar right above the first exercise heading that owns disclosures, or before the first disclosure.
    let anchor = allDisclosures.find(d =>
      d.classList.contains("tutorial-hint") || d.classList.contains("tutorial-solution")) || allDisclosures[0];
    let probe = anchor.previousElementSibling;
    let firstExHeading = null;
    while (probe) {
      if (probe.tagName === "H4" && probe.classList.contains("tutorial-exercise-heading")) {
        firstExHeading = probe;
      } else if (/^H[1-3]$/.test(probe.tagName) || probe.tagName === "HR") {
        break;
      }
      probe = probe.previousElementSibling;
    }
    if (firstExHeading) {
      anchor = firstExHeading;
      if (anchor.previousElementSibling && anchor.previousElementSibling.classList.contains("tutorial-anchor-only")) {
        anchor = anchor.previousElementSibling;
      }
    }
    anchor.before(bar);
    syncDisclosureToolbars(root);
  }

  function groupExerciseBoxes(root) {
    let count = 0;
    for (const heading of root.querySelectorAll("h4.tutorial-exercise-heading")) {
      if (heading.dataset.tutorialExerciseGrouped === "1") continue;
      const firstNext = heading.nextElementSibling;
      if (firstNext && (firstNext.classList.contains("tutorial-problem-box") ||
          firstNext.classList.contains("tutorial-solution-box"))) {
        heading.dataset.tutorialExerciseGrouped = "1";
        continue;
      }
      const sibs = [];
      let el = firstNext;
      while (el) {
        if (/^H[1-6]$/.test(el.tagName) ||
            el.tagName === "HR" || el.tagName === "SECTION" ||
            el.tagName === "NAV" || el.tagName === "FOOTER" ||
            el.classList.contains("tutorial-anchor-only") ||
            el.classList.contains("tutorial-problem-box") ||
            el.classList.contains("tutorial-solution-box") ||
            el.classList.contains("tutorial-disclosure-toolbar") ||
            el.classList.contains("book-ending") ||
            el.classList.contains("book-end")) {
          break;
        }
        if (el.tagName === "P" &&
            /^(?:下表汇总全部|The (?:summary )?table below (?:gathers|summarizes) all\b)/i.test(el.textContent.trim())) {
          break;
        }
        sibs.push(el);
        el = el.nextElementSibling;
      }
      const firstDetailsIdx = sibs.findIndex(node =>
        node.tagName === "DETAILS" && !isNavDisclosure(node));
      const solIdx = sibs.findIndex(node =>
        node.tagName === "P" && node.classList.contains("tutorial-solution-lead"));
      if (firstDetailsIdx === -1 && solIdx === -1) continue;

      if (firstDetailsIdx === -1) {
        const problemNodes = sibs.slice(0, solIdx);
        const solutionNodes = sibs.slice(solIdx);
        if (problemNodes.length > 0) {
          const pBox = document.createElement("div");
          pBox.className = "tutorial-problem-box";
          problemNodes[0].before(pBox);
          pBox.append(...problemNodes);
          count++;
        }
        if (solutionNodes.length > 0) {
          const sBox = document.createElement("div");
          sBox.className = "tutorial-solution-box";
          solutionNodes[0].before(sBox);
          sBox.append(...solutionNodes);
          count++;
        }
      } else {
        const problemEnd = solIdx !== -1 ? Math.min(firstDetailsIdx, solIdx) : firstDetailsIdx;
        const problemNodes = sibs.slice(0, problemEnd);
        if (problemNodes.length > 0) {
          const pBox = document.createElement("div");
          pBox.className = "tutorial-problem-box";
          problemNodes[0].before(pBox);
          pBox.append(...problemNodes);
          count++;
        }
        if (solIdx !== -1) {
          const trailingDetailsOffset = sibs.slice(solIdx).findIndex(node =>
            node.tagName === "DETAILS" && !isNavDisclosure(node));
          const solEnd = trailingDetailsOffset === -1 ? sibs.length : solIdx + trailingDetailsOffset;
          const solutionNodes = sibs.slice(solIdx, solEnd);
          if (solutionNodes.length > 0) {
            const sBox = document.createElement("div");
            sBox.className = "tutorial-solution-box";
            solutionNodes[0].before(sBox);
            sBox.append(...solutionNodes);
            count++;
          }
        }
      }
      heading.dataset.tutorialExerciseGrouped = "1";
    }
    return count;
  }

  function apply() {
    const content = roots();
    const english = /^en(?:-|$)/i.test(document.documentElement.lang);
    const isPrintA4 = document.documentElement.dataset.tutorialPrintLayout === "a4";
    for (const root of content) unwrapMath(root);
    const plans = [];
    const hosts = new Map();
    let skippedWide = 0;
    let idCount = 0;
    let leadCount = 0;
    let boxCount = 0;
    let disclosureCount = 0;
    for (const root of content) {
      idCount += protectExerciseIds(root);
      disclosureCount += classifyDisclosures(root, isPrintA4);
      leadCount += markShortLeads(root);
      boxCount += groupExerciseBoxes(root);
      if (!isPrintA4) initDisclosureToolbar(root, english);
      // Read every width before any math wrapper is inserted, to avoid repeated
      // synchronous layout across thousands of formulas in the combined book.
      for (const math of root.querySelectorAll('mjx-container:not([display="true"])')) {
        if (math.closest("pre,code,a,script,style,textarea")) continue;
        if (math.closest("details:not([open])") && !math.closest("summary")) continue;
        const text = math.nextSibling;
        if (!text || text.nodeType !== Node.TEXT_NODE) continue;
        const match = text.data.match(suffix);
        if (!match || match[0].length > 16) continue;
        // English prose can reuse short unit spellings as variables or words.
        if (english && /^(s|m|V|deg)$/.test(match[1]) && !/\d[)\]}]*\s*$/.test(math.textContent)) continue;
        const host = math.closest("p,li,td,th,h1,h2,h3,h4,summary");
        if (!host) continue;
        if (!hosts.has(host)) {
          const style = getComputedStyle(host);
          hosts.set(host, host.clientWidth - parseFloat(style.paddingLeft || 0) -
            parseFloat(style.paddingRight || 0));
        }
        const range = document.createRange();
        range.setStart(text, 0);
        range.setEnd(text, match[0].length);
        const style = getComputedStyle(math);
        const width = math.getBoundingClientRect().width + range.getBoundingClientRect().width +
          parseFloat(style.marginLeft || 0) + parseFloat(style.marginRight || 0);
        if (width > hosts.get(host) - 8) {
          skippedWide++;
          continue;
        }
        plans.push({math, text, length: match[0].length});
      }
    }
    for (const {math, text, length} of plans) {
      const wrapper = document.createElement("span");
      wrapper.className = mathClass;
      math.before(wrapper);
      wrapper.append(math);
      text.splitText(length);
      wrapper.append(text);
    }
    ready = true;
    const result = {grouped: plans.length, skippedWide, newExerciseIds: idCount, shortLeads: leadCount, exerciseBoxes: boxCount, disclosures: disclosureCount};
    window.OmniTutorialLayout.lastRun = result;
    return result;
  }

  function schedule() {
    if (!ready || scheduled || printing) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      if (printing) return;
      apply();
    });
  }

  window.OmniTutorialLayout = {apply, lastRun: null};
  window.addEventListener("resize", schedule);

  // Global <audio> play-mutex: pause all other <audio> elements whenever one starts.
  document.addEventListener("play", (event) => {
    const target = event.target;
    if (!target || target.tagName !== "AUDIO") return;
    for (const audio of document.querySelectorAll("audio")) {
      if (audio !== target && !audio.paused) audio.pause();
    }
  }, true);

  // Keep mobile sidebar drawer collapsed at <=920px and expanded on desktop.
  (function initSidebarDrawer() {
    const drawer = document.querySelector(".sidebar-drawer");
    if (!drawer || !window.matchMedia) return;
    const mq = window.matchMedia("(max-width: 920px)");
    const sync = () => {
      if (mq.matches) drawer.removeAttribute("open");
      else drawer.setAttribute("open", "");
    };
    sync();
    if (typeof mq.addEventListener === "function") mq.addEventListener("change", sync);
    else if (typeof mq.addListener === "function") mq.addListener(sync);
  })();

  // Preserve canonical cross-language section/exercise/equation/figure hash across .lang-pill switches.
  function canonicalCrossLangHash() {
    const h = location.hash || "";
    return canonicalHashRe.test(h) ? h : "";
  }
  function syncLangPillHash() {
    const safeHash = canonicalCrossLangHash();
    for (const link of document.querySelectorAll(".lang-pill a[hreflang], a.course-lang[hreflang], a.topnav-lang[hreflang]")) {
      const base = link.dataset.baseHref || (link.getAttribute("href") || "").split("#", 1)[0];
      if (!base) continue;
      link.dataset.baseHref = base;
      link.setAttribute("href", safeHash ? base + safeHash : base);
    }
  }
  function openDetailsForHash() {
    if (document.documentElement.dataset.tutorialPrintLayout === "a4") return;
    const raw = (location.hash || "").replace(/^#/, "");
    if (!raw) return;
    let target = document.getElementById(raw);
    if (!target) {
      try { target = document.getElementById(decodeURIComponent(raw)); } catch (_) {}
    }
    if (!target) return;
    let opened = false;
    let parent = target.parentElement;
    while (parent) {
      if (parent.tagName === "DETAILS" && !isNavDisclosure(parent) && !parent.open) {
        parent.open = true;
        opened = true;
      }
      parent = parent.parentElement;
    }
    if (opened && typeof target.scrollIntoView === "function") {
      requestAnimationFrame(() => target.scrollIntoView());
    }
  }
  (function initTopnavDropdowns() {
    const dropdowns = Array.from(document.querySelectorAll("details.topnav-dropdown"));
    if (!dropdowns.length) return;
    function clearMenuTop(dd) {
      const menu = dd.querySelector(".topnav-menu");
      if (menu) menu.style.top = "";
    }
    function clampMenuOnMobile(dd) {
      const menu = dd.querySelector(".topnav-menu");
      const summary = dd.querySelector("summary");
      if (!menu || !summary) return;
      if (window.innerWidth <= 920) {
        const rect = summary.getBoundingClientRect();
        menu.style.top = Math.max(8, Math.round(rect.bottom + 6)) + "px";
      } else {
        menu.style.top = "";
      }
    }
    function closeAll(except) {
      for (const dd of dropdowns) {
        if (dd !== except && dd.open) {
          dd.open = false;
          clearMenuTop(dd);
        }
      }
    }
    for (const dd of dropdowns) {
      dd.addEventListener("toggle", () => {
        if (dd.open) {
          closeAll(dd);
          clampMenuOnMobile(dd);
        } else {
          clearMenuTop(dd);
        }
      });
    }
    document.addEventListener("click", (ev) => {
      if (!ev.target || !(ev.target instanceof Element)) return;
      if (ev.target.closest("details.topnav-dropdown")) return;
      closeAll(null);
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key !== "Escape") return;
      const openDd = dropdowns.find((dd) => dd.open);
      if (!openDd) return;
      openDd.open = false;
      clearMenuTop(openDd);
      const summary = openDd.querySelector("summary");
      if (summary) summary.focus();
    });
    window.addEventListener("resize", () => {
      for (const dd of dropdowns) {
        if (dd.open) clampMenuOnMobile(dd);
      }
    });
  })();
  syncLangPillHash();
  openDetailsForHash();
  window.addEventListener("hashchange", () => {
    syncLangPillHash();
    openDetailsForHash();
  });
  document.addEventListener("click", (event) => {
    const link = event.target && event.target.closest ? event.target.closest(".lang-pill a[hreflang], a.course-lang[hreflang], a.topnav-lang[hreflang]") : null;
    const safeHash = canonicalCrossLangHash();
    if (link && safeHash && !link.hash) link.hash = safeHash;
  });

  // Fallback invocation for site pages if MathJax pageReady hook did not run.
  if (document.documentElement.dataset.tutorialPrintLayout !== "a4") {
    const runSiteFallback = () => {
      if (window.OmniTutorialLayout && window.OmniTutorialLayout.lastRun) return;
      const mjx = window.MathJax;
      if (mjx && mjx.startup && mjx.startup.promise && typeof mjx.startup.promise.then === "function") {
        mjx.startup.promise.then(
          () => { if (!window.OmniTutorialLayout.lastRun) apply(); },
          () => { if (!window.OmniTutorialLayout.lastRun) apply(); }
        );
      } else {
        apply();
      }
    };
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", runSiteFallback, {once: true});
    } else {
      runSiteFallback();
    }
  }
  // Chrome fires beforeprint while screen styles still apply. Remove screen
  // groups before they can enlarge the print layout. The combined book is
  // measured at its fixed A4 geometry during pageReady instead. Do not mutate
  // thousands of nodes after the browser has begun its print snapshot: this
  // can truncate the final pages even when a small fixture prints correctly.
  // A synthetic beforeprint event is not a print test.
  window.addEventListener("beforeprint", () => {
    printing = true;
    if (document.documentElement.dataset.tutorialPrintLayout !== "a4") {
      for (const root of roots()) {
        if (ready) unwrapMath(root);
        for (const details of root.querySelectorAll("details.tutorial-disclosure:not([open])")) {
          details.dataset.tutorialPrintOpened = "1";
          details.setAttribute("open", "");
        }
      }
    }
  });
  window.addEventListener("afterprint", () => {
    printing = false;
    if (document.documentElement.dataset.tutorialPrintLayout !== "a4") {
      for (const root of roots()) {
        for (const details of root.querySelectorAll('details[data-tutorial-print-opened="1"]')) {
          details.removeAttribute("open");
          delete details.dataset.tutorialPrintOpened;
        }
        syncDisclosureToolbars(root);
      }
      schedule();
    }
  });
  if (document.fonts) document.fonts.addEventListener("loadingdone", schedule);
})();
