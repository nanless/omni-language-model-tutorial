/* Interactive 5-Tab Ecosystem Workbench & 3-Track Live Cost Calculator (pure DOM API) */
(function () {
  "use strict";
  var data = window.OMNI_ECOSYSTEM_DATA;
  if (!data) return;

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }
  function norm(s) {
    return String(s || "").toLowerCase().trim();
  }
  function fmtUsd(v) {
    return "$" + Number(v || 0).toFixed(4);
  }
  function fmtMoney(v) {
    return "$" + Math.round(Number(v || 0)).toLocaleString("en-US");
  }

  /* ---- Tab Controller ---- */
  var tabButtons = Array.prototype.slice.call(document.querySelectorAll("[data-eco-tab]"));
  var tabPanels = Array.prototype.slice.call(document.querySelectorAll("[data-eco-panel]"));

  function activateTab(tabId, updateHash) {
    var matched = false;
    for (var i = 0; i < tabButtons.length; i++) {
      var id = tabButtons[i].getAttribute("data-eco-tab");
      var active = id === tabId;
      if (active) matched = true;
      tabButtons[i].classList.toggle("is-active", active);
      tabButtons[i].setAttribute("aria-selected", active ? "true" : "false");
    }
    if (!matched && tabButtons.length) {
      tabId = tabButtons[0].getAttribute("data-eco-tab");
      tabButtons[0].classList.add("is-active");
      tabButtons[0].setAttribute("aria-selected", "true");
    }
    for (var p = 0; p < tabPanels.length; p++) {
      var pid = tabPanels[p].getAttribute("data-eco-panel");
      tabPanels[p].hidden = pid !== tabId;
    }
    if (updateHash && window.history && window.history.replaceState) {
      window.history.replaceState(null, "", "#" + tabId);
    }
  }

  for (var tb = 0; tb < tabButtons.length; tb++) {
    (function (btn) {
      btn.addEventListener("click", function () {
        activateTab(btn.getAttribute("data-eco-tab"), true);
      });
    })(tabButtons[tb]);
  }

  /* ---- Tab 1: Open-Source Repo Library ---- */
  var repoQ = document.getElementById("repo-q");
  var repoCat = document.getElementById("repo-cat");
  var repoTier = document.getElementById("repo-tier");
  var repoStatus = document.getElementById("repo-status");
  var repoBody = document.getElementById("repo-body");

  var TIER_META = {
    permissive: { label: "宽松商用", cls: "eco-pill--green" },
    weak_copyleft: { label: "弱著佐权", cls: "eco-pill--yellow" },
    community_threshold: { label: "营收门槛", cls: "eco-pill--yellow" },
    strong_copyleft: { label: "强著佐权 GPL/AGPL", cls: "eco-pill--red" },
    non_commercial_research: { label: "仅限非商研究", cls: "eco-pill--red" }
  };

  function initRepoFilters() {
    if (!repoCat) return;
    var cats = Array.isArray(data.repo_categories) ? data.repo_categories : [];
    for (var i = 0; i < cats.length; i++) {
      var opt = document.createElement("option");
      opt.value = cats[i].label;
      opt.textContent = cats[i].label + " (" + cats[i].count + ")";
      repoCat.appendChild(opt);
    }
  }

  function renderRepos() {
    if (!repoBody) return;
    clear(repoBody);
    var repos = Array.isArray(data.repos) ? data.repos : [];
    var q = norm(repoQ ? repoQ.value : "");
    var cat = repoCat ? repoCat.value : "ALL";
    var tier = repoTier ? repoTier.value : "ALL";
    var hits = [];
    for (var i = 0; i < repos.length; i++) {
      var r = repos[i];
      if (cat !== "ALL" && r.cat_label !== cat) continue;
      if (tier !== "ALL" && r.license_tier !== tier) continue;
      if (q) {
        var blob = norm(r.id + " " + r.name + " " + r.org + " " + r.cat_label + " " + r.code_license + " " + r.weight_license + " " + r.capabilities + " " + r.notes);
        if (blob.indexOf(q) === -1) continue;
      }
      hits.push(r);
    }
    if (repoStatus) {
      repoStatus.textContent = "命中 " + hits.length + " / " + repos.length + " 个上游锁定仓库（信息截止 " + data.cutoff_date + "）";
    }
    for (var k = 0; k < hits.length; k++) {
      var item = hits[k];
      var tr = document.createElement("tr");

      var tdId = document.createElement("td");
      var codeId = document.createElement("code");
      codeId.textContent = item.id;
      tdId.appendChild(codeId);
      tr.appendChild(tdId);

      var tdName = document.createElement("td");
      if (item.url && /^https?:\/\//i.test(item.url)) {
        var a = document.createElement("a");
        a.href = item.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = item.name;
        tdName.appendChild(a);
      } else {
        tdName.textContent = item.name;
      }
      if (item.org) {
        var orgDiv = document.createElement("div");
        orgDiv.className = "gl-en";
        orgDiv.textContent = item.org + " · " + item.cat_code;
        tdName.appendChild(orgDiv);
      }
      tr.appendChild(tdName);

      var tdLic = document.createElement("td");
      var tm = TIER_META[item.license_tier] || { label: item.license_tier, cls: "eco-pill--blue" };
      var pill = document.createElement("span");
      pill.className = "eco-pill " + tm.cls;
      pill.textContent = tm.label;
      tdLic.appendChild(pill);
      var licText = document.createElement("div");
      licText.className = "gl-en";
      licText.textContent = "代码: " + item.code_license + " | 权重: " + item.weight_license;
      tdLic.appendChild(licText);
      tr.appendChild(tdLic);

      var tdCap = document.createElement("td");
      tdCap.textContent = item.capabilities + (item.notes ? "（备注：" + item.notes + "）" : "");
      tr.appendChild(tdCap);

      var tdSha = document.createElement("td");
      var shaCode = document.createElement("code");
      shaCode.textContent = item.sha_short || "—";
      tdSha.appendChild(shaCode);
      tr.appendChild(tdSha);

      repoBody.appendChild(tr);
    }
  }

  /* ---- Tab 2: 7 SOTA Matrices ---- */
  var sotaChips = document.getElementById("sota-chips");
  var sotaProto = document.getElementById("sota-proto");
  var sotaSubChips = document.getElementById("sota-subchips");
  var sotaFilter = document.getElementById("sota-filter");
  var sotaHead = document.getElementById("sota-thead");
  var sotaBody = document.getElementById("sota-tbody");
  var sotaState = { mIdx: 0, tIdx: 0 };

  function renderSota() {
    var mats = Array.isArray(data.sota_matrices) ? data.sota_matrices : [];
    if (!mats.length || !sotaChips) return;
    if (sotaState.mIdx >= mats.length) sotaState.mIdx = 0;
    var mat = mats[sotaState.mIdx];

    clear(sotaChips);
    for (var i = 0; i < mats.length; i++) {
      (function (idx, m) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (idx === sotaState.mIdx ? " is-active" : "");
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", idx === sotaState.mIdx ? "true" : "false");
        btn.textContent = (idx + 1) + ". " + m.title + " (" + m.total_rows + ")";
        btn.addEventListener("click", function () {
          sotaState.mIdx = idx;
          sotaState.tIdx = 0;
          renderSota();
        });
        sotaChips.appendChild(btn);
      })(i, mats[i]);
    }

    if (sotaProto) {
      clear(sotaProto);
      var p1 = document.createElement("p");
      p1.textContent = "归属章节：" + mat.chapter_ref + " ｜ 数据集与划分：" + (mat.protocol.dataset || "见原表");
      var p2 = document.createElement("p");
      p2.textContent = "指标口径：" + (mat.protocol.metric || "—") + " ｜ 基线：" + (mat.protocol.baseline || "—");
      var p3 = document.createElement("p");
      p3.textContent = "同口径警示：" + (mat.protocol.caveat || "仅在相同测试集与推理条件下对比。");
      sotaProto.appendChild(p1);
      sotaProto.appendChild(p2);
      sotaProto.appendChild(p3);
    }

    var tables = Array.isArray(mat.tables) ? mat.tables : [];
    if (sotaState.tIdx >= tables.length) sotaState.tIdx = 0;
    if (sotaSubChips) {
      clear(sotaSubChips);
      for (var t = 0; t < tables.length; t++) {
        (function (tidx, tbl) {
          var b = document.createElement("button");
          b.type = "button";
          b.className = "wb-chip" + (tidx === sotaState.tIdx ? " is-active" : "");
          b.setAttribute("role", "tab");
          b.setAttribute("aria-selected", tidx === sotaState.tIdx ? "true" : "false");
          b.textContent = tbl.label + " (" + tbl.rows.length + ")";
          b.addEventListener("click", function () {
            sotaState.tIdx = tidx;
            renderSota();
          });
          sotaSubChips.appendChild(b);
        })(t, tables[t]);
      }
    }

    clear(sotaHead);
    clear(sotaBody);
    if (!tables.length) return;
    var tbl = tables[sotaState.tIdx];
    var cols = tbl.columns || [];
    var trH = document.createElement("tr");
    for (var c = 0; c < cols.length; c++) {
      var th = document.createElement("th");
      th.scope = "col";
      th.textContent = cols[c];
      trH.appendChild(th);
    }
    sotaHead.appendChild(trH);

    var q = norm(sotaFilter ? sotaFilter.value : "");
    for (var r = 0; r < tbl.rows.length; r++) {
      var row = tbl.rows[r];
      if (q) {
        var rowBlob = "";
        for (var ci = 0; ci < cols.length; ci++) rowBlob += " " + String(row[cols[ci]] || "");
        if (norm(rowBlob).indexOf(q) === -1) continue;
      }
      var tr = document.createElement("tr");
      for (var cj = 0; cj < cols.length; cj++) {
        var td = document.createElement("td");
        var val = row[cols[cj]];
        td.textContent = val === null || val === undefined ? "—" : String(val);
        tr.appendChild(td);
      }
      sotaBody.appendChild(tr);
    }
  }

  /* ---- Tab 3: Four-Layer License Traffic Light ---- */
  var licLight = "ALL";
  var licLayer = "ALL";
  var licQ = document.getElementById("lic-q");
  var licLightRow = document.getElementById("lic-lights");
  var licLayerRow = document.getElementById("lic-layers");
  var licBody = document.getElementById("lic-body");
  var licStatus = document.getElementById("lic-status");

  var LIGHT_LABEL = {
    ALL: "全部红绿灯",
    red: "红灯 · 禁商/强传染",
    yellow: "黄灯 · 门槛/条款约束",
    green: "绿灯 · 商用友好"
  };

  function renderLicenses() {
    if (!licBody) return;
    var items = Array.isArray(data.license_gotchas) ? data.license_gotchas : [];
    if (licLightRow && !licLightRow.children.length) {
      ["ALL", "red", "yellow", "green"].forEach(function (lk) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (licLight === lk ? " is-active" : "");
        btn.textContent = LIGHT_LABEL[lk];
        btn.addEventListener("click", function () {
          licLight = lk;
          Array.prototype.forEach.call(licLightRow.children, function (b, idx) {
            b.classList.toggle("is-active", ["ALL", "red", "yellow", "green"][idx] === licLight);
          });
          renderLicenses();
        });
        licLightRow.appendChild(btn);
      });
    }
    if (licLayerRow && !licLayerRow.children.length) {
      ["ALL", "代码层", "权重层", "数据层", "依赖层"].forEach(function (ly) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wb-chip" + (licLayer === ly ? " is-active" : "");
        btn.textContent = ly === "ALL" ? "全部四层" : ly;
        btn.addEventListener("click", function () {
          licLayer = ly;
          Array.prototype.forEach.call(licLayerRow.children, function (b, idx) {
            b.classList.toggle("is-active", ["ALL", "代码层", "权重层", "数据层", "依赖层"][idx] === licLayer);
          });
          renderLicenses();
        });
        licLayerRow.appendChild(btn);
      });
    }

    clear(licBody);
    var q = norm(licQ ? licQ.value : "");
    var shown = 0;
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (licLight !== "ALL" && it.light !== licLight) continue;
      if (licLayer !== "ALL" && (!Array.isArray(it.layers) || it.layers.indexOf(licLayer) === -1)) continue;
      if (q && norm(it.id + " " + it.project + " " + it.code + " " + it.trap).indexOf(q) === -1) continue;
      shown += 1;

      var tr = document.createElement("tr");
      var td0 = document.createElement("td");
      var c0 = document.createElement("code");
      c0.textContent = it.id;
      td0.appendChild(c0);
      tr.appendChild(td0);

      var td1 = document.createElement("td");
      var pill = document.createElement("span");
      pill.className = "eco-pill eco-pill--" + (it.light === "red" ? "red" : (it.light === "yellow" ? "yellow" : "green"));
      pill.textContent = it.light === "red" ? "红灯" : (it.light === "yellow" ? "黄灯" : "绿灯");
      td1.appendChild(pill);
      tr.appendChild(td1);

      var td2 = document.createElement("td");
      td2.textContent = it.project;
      var lyDiv = document.createElement("div");
      lyDiv.className = "gl-en";
      lyDiv.textContent = "触发层：" + (it.layers || []).join(" / ") + " · 代码：" + it.code;
      td2.appendChild(lyDiv);
      tr.appendChild(td2);

      var td3 = document.createElement("td");
      td3.textContent = it.trap;
      tr.appendChild(td3);

      licBody.appendChild(tr);
    }
    if (licStatus) licStatus.textContent = "当前展示 " + shown + " / " + items.length + " 条四层许可红绿灯排查规则";
  }

  /* ---- Tab 4: API Sunset Countdown & Three-Track Live Cost Calculator ---- */
  var lifeBody = document.getElementById("life-body");
  var calcBars = document.getElementById("calc-bars");
  var calcBeBody = document.getElementById("calc-be-body");

  var inTurns = document.getElementById("calc-turns");
  var inTurnSec = document.getElementById("calc-turnsec");
  var inCache = document.getElementById("calc-cache");
  var inVideo = document.getElementById("calc-video");
  var inStandby = document.getElementById("calc-standby");
  var inMonthly = document.getElementById("calc-monthly");
  var inHa = document.getElementById("calc-ha");

  function renderLifecycle() {
    if (!lifeBody) return;
    clear(lifeBody);
    var items = Array.isArray(data.api_lifecycle) ? data.api_lifecycle : [];
    var badgeText = {
      shutdown: { txt: "已硬停服", cls: "eco-pill--red" },
      critical: { txt: "高危倒计时", cls: "eco-pill--red" },
      warn: { txt: "退市预警", cls: "eco-pill--yellow" },
      caution: { txt: "边界提醒", cls: "eco-pill--yellow" },
      active: { txt: "现役主力", cls: "eco-pill--green" }
    };
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var tr = document.createElement("tr");

      var tdSt = document.createElement("td");
      var bm = badgeText[it.urgency] || badgeText.active;
      var sp = document.createElement("span");
      sp.className = "eco-pill " + bm.cls;
      if (typeof it.days_left === "number") {
        sp.textContent = bm.txt + " · 剩 " + it.days_left + " 天";
      } else {
        sp.textContent = bm.txt;
      }
      tdSt.appendChild(sp);
      tr.appendChild(tdSt);

      var tdApi = document.createElement("td");
      var strong = document.createElement("strong");
      strong.textContent = it.provider + " · " + (it.apis || []).join(" / ");
      tdApi.appendChild(strong);
      tr.appendChild(tdApi);

      var tdDate = document.createElement("td");
      tdDate.textContent = it.target_date || "—";
      tr.appendChild(tdDate);

      var tdNote = document.createElement("td");
      tdNote.textContent = (it.note || "") + (it.replacement ? " 【建议替代：" + it.replacement + "】" : "");
      tr.appendChild(tdNote);

      lifeBody.appendChild(tr);
    }
  }

  function updateCalculator() {
    if (!calcBars || !data.pricing_tracks) return;
    var K = Number(inTurns ? inTurns.value : 10);
    var turnSec = Number(inTurnSec ? inTurnSec.value : 30);
    var cachePct = Number(inCache ? inCache.value : 95);
    var videoOn = Boolean(inVideo && inVideo.checked);
    var standbyPct = Number(inStandby ? inStandby.value : 15);
    var monthlyMins = Number(inMonthly ? inMonthly.value : 300000);
    var dualHa = Boolean(!inHa || inHa.checked);

    var lblMap = {
      "val-turns": K + " 轮",
      "val-turnsec": turnSec + " 秒/轮（总计 " + ((K * turnSec) / 60).toFixed(1) + " 分钟）",
      "val-cache": cachePct + "%",
      "val-standby": standbyPct + "%",
      "val-monthly": Math.round(monthlyMins / 10000) + " 万分钟/月"
    };
    Object.keys(lblMap).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.textContent = lblMap[id];
    });

    var callMins = Math.max(0.5, (K * turnSec) / 60.0);
    var activeFrac = Math.max(0.2, 1.0 - standbyPct / 100.0);
    var standbyFrac = 1.0 - activeFrac;

    /* Track A: gemini-live-1 token + implicit context cache model */
    var tokPerSec = 32.0;
    var userTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysTokPerTurn = turnSec * 0.45 * tokPerSec;
    var sysPromptTok = 1000.0;
    /* Cumulative context replay across K turns: O(K^2) prefix growth mitigated by cachePct */
    var uncachedFactor = 1.0 - (cachePct / 100.0) * 0.90;
    var replayInTok = 0.0;
    for (var t = 1; t <= K; t++) {
      var historyTok = sysPromptTok + (t - 1) * (userTokPerTurn + sysTokPerTurn);
      replayInTok += historyTok * uncachedFactor + userTokPerTurn;
    }
    var totalOutTok = K * sysTokPerTurn;
    var geminiLive1PerMin =
      ((replayInTok / 1e6) * 3.0 + (totalOutTok / 1e6) * 12.0) / callMins +
      (videoOn ? 0.015 : 0.0);

    var geminiLive1NoCache = 0.0;
    var rawReplay = 0.0;
    for (var t2 = 1; t2 <= K; t2++) {
      rawReplay += sysPromptTok + (t2 - 1) * (userTokPerTurn + sysTokPerTurn) + userTokPerTurn;
    }
    geminiLive1NoCache = ((rawReplay / 1e6) * 3.0 + (totalOutTok / 1e6) * 12.0) / callMins + (videoOn ? 0.015 : 0.0);

    /* Track B: per-second linear full-duplex APIs */
    var geminiDuplex1 = activeFrac * (videoOn ? 0.105 : 0.09) + standbyFrac * 0.02;
    var gptLive12 = activeFrac * (videoOn ? 0.07 : 0.05) + standbyFrac * 0.02 + 0.008;
    var metaMuse = activeFrac * 0.02 + standbyFrac * 0.008;
    var xaiGrok = activeFrac * 0.08 + standbyFrac * 0.02;

    /* Track C: self-hosted GPU (Dual-GPU HA vs single floor) */
    var sh = data.pricing_tracks.self_hosted || {};
    var fixedMonth = (sh.mlops_fte_usd_per_month || 15000) + (dualHa ? (sh.dual_gpu_ha_fixed_usd_per_month || 3600) : 0);
    var marginal = sh.marginal_compute_transport_usd_per_min || 0.006;
    var selfHostPerMin = fixedMonth / Math.max(1000, monthlyMins) + marginal;

    var rows = [
      {
        name: "Meta Muse Realtime Voice（纯语音按秒）",
        cost: metaMuse,
        detail: videoOn ? "仅支持纯语音全双工（不含原生视频输入）· $0.02/min + 异步委派" : "按秒线性 $0.02/min，不随轮次 K 膨胀",
        noteVideoNA: videoOn
      },
      {
        name: "Google gemini-live-1（Token + " + cachePct + "% 隐式缓存）",
        cost: geminiLive1PerMin,
        detail: "若关缓存（0%）同参数将涨至 " + fmtUsd(geminiLive1NoCache) + "/min" + (videoOn ? "（含 1 FPS 视频 $0.015/min）" : "")
      },
      {
        name: "OpenAI gpt-live-1.2（" + (videoOn ? "音视频 $0.07/min" : "纯音频 $0.05/min") + " + 后端 LLM）",
        cost: gptLive12,
        detail: "前端按秒 + 待机 $0.02/min + 后端缓存 LLM 约 $0.008/min"
      },
      {
        name: "xAI Grok Voice 3.0（按秒 $0.08/min）",
        cost: xaiGrok,
        detail: "含 ZDR 零留存 / DTMF / 远程 MCP" + (videoOn ? "（纯语音，不含视频）" : "")
      },
      {
        name: "Google gemini-live-duplex-1（" + (videoOn ? "音视频 $0.105/min" : "纯音频 $0.09/min") + "）",
        cost: geminiDuplex1,
        detail: "真全双工按秒线性计费 + 待机 $0.02/min（不含后台思考 token）"
      },
      {
        name: "自建开源全模态（" + (dualHa ? "双卡 HA 固定 " : "理论单卡下限 ") + fmtMoney(fixedMonth) + "/月）",
        cost: selfHostPerMin,
        detail: "按月通话 " + Math.round(monthlyMins / 10000) + " 万分钟摊薄 + 边际算力传输 " + fmtUsd(marginal) + "/min"
      }
    ];

    var maxCost = 0.01;
    var minCost = 999;
    for (var r = 0; r < rows.length; r++) {
      if (rows[r].cost > maxCost) maxCost = rows[r].cost;
      if (rows[r].cost < minCost) minCost = rows[r].cost;
    }

    clear(calcBars);
    for (var j = 0; j < rows.length; j++) {
      var item = rows[j];
      var wrap = document.createElement("div");
      wrap.className = "calc-bar-row";

      var top = document.createElement("div");
      top.className = "calc-bar-top";
      var nm = document.createElement("span");
      nm.textContent = item.name;
      var val = document.createElement("span");
      val.textContent = fmtUsd(item.cost) + " / 分钟（月账单约 " + fmtMoney(item.cost * monthlyMins) + "）";
      top.appendChild(nm);
      top.appendChild(val);
      wrap.appendChild(top);

      var track = document.createElement("div");
      track.className = "calc-bar-track";
      var fill = document.createElement("div");
      var pct = Math.max(4, Math.min(100, (item.cost / maxCost) * 100));
      var cls = "calc-bar-fill";
      if (item.cost <= minCost * 1.15) cls += " calc-bar-fill--best";
      else if (item.cost >= 0.08) cls += " calc-bar-fill--high";
      else if (item.cost >= 0.05) cls += " calc-bar-fill--warn";
      fill.className = cls;
      fill.style.width = pct.toFixed(1) + "%";
      track.appendChild(fill);
      wrap.appendChild(track);

      var sub = document.createElement("div");
      sub.className = "calc-bar-sub";
      sub.textContent = item.detail;
      wrap.appendChild(sub);

      calcBars.appendChild(wrap);
    }

    if (calcBeBody) {
      clear(calcBeBody);
      for (var b = 0; b < rows.length - 1; b++) {
        var apiRow = rows[b];
        var tr = document.createElement("tr");
        var td1 = document.createElement("td");
        td1.textContent = apiRow.name;
        var td2 = document.createElement("td");
        td2.textContent = fmtUsd(apiRow.cost) + "/min";
        var td3 = document.createElement("td");
        var diff = apiRow.cost - marginal;
        if (diff <= 0.0005) {
          td3.textContent = "自建永不回本（API 低于边际成本）";
        } else {
          var mStar = Math.ceil(fixedMonth / diff);
          var verdict = monthlyMins >= mStar ? "当前规模：自建更省" : "当前规模：用 API 更省";
          td3.textContent = Math.round(mStar).toLocaleString("en-US") + " 分钟/月（" + verdict + "）";
        }
        tr.appendChild(td1);
        tr.appendChild(td2);
        tr.appendChild(td3);
        calcBeBody.appendChild(tr);
      }
    }
  }

  /* ---- Tab 5: Evaluation Metric Rulers ---- */
  function renderMetricRulers() {
    var box = document.getElementById("metric-rulers");
    if (!box) return;
    clear(box);
    var list = Array.isArray(data.metric_rulers) ? data.metric_rulers : [];
    for (var i = 0; i < list.length; i++) {
      var m = list[i];
      var card = document.createElement("article");
      card.className = "ruler-card";

      var head = document.createElement("div");
      head.className = "ruler-head";
      var h3 = document.createElement("h3");
      h3.textContent = m.name;
      var dir = document.createElement("span");
      dir.className = "gl-badge";
      dir.textContent = m.direction + " · 单位：" + m.unit;
      head.appendChild(h3);
      head.appendChild(dir);
      card.appendChild(head);

      var tiers = document.createElement("div");
      tiers.className = "ruler-tiers";
      for (var t = 0; t < (m.tiers || []).length; t++) {
        var trItem = m.tiers[t];
        var tdv = document.createElement("div");
        tdv.className = "ruler-tier ruler-tier--" + trItem.level;
        var st = document.createElement("strong");
        st.textContent = trItem.label + " · " + trItem.range;
        var desc = document.createElement("div");
        desc.textContent = trItem.feel;
        tdv.appendChild(st);
        tdv.appendChild(desc);
        tiers.appendChild(tdv);
      }
      card.appendChild(tiers);

      var rl = document.createElement("p");
      rl.className = "ruler-redline";
      rl.textContent = "评测红线：" + m.redline + " ";
      if (m.chapter_url) {
        var a = document.createElement("a");
        a.href = m.chapter_url;
        a.textContent = "查看对应章节 →";
        rl.appendChild(a);
      }
      card.appendChild(rl);
      box.appendChild(card);
    }
  }

  /* Bind events */
  initRepoFilters();
  renderRepos();
  renderSota();
  renderLicenses();
  renderLifecycle();
  updateCalculator();
  renderMetricRulers();

  if (repoQ) repoQ.addEventListener("input", renderRepos);
  if (repoCat) repoCat.addEventListener("change", renderRepos);
  if (repoTier) repoTier.addEventListener("change", renderRepos);
  if (sotaFilter) sotaFilter.addEventListener("input", renderSota);
  if (licQ) licQ.addEventListener("input", renderLicenses);

  [inTurns, inTurnSec, inCache, inVideo, inStandby, inMonthly, inHa].forEach(function (ctrl) {
    if (!ctrl) return;
    ctrl.addEventListener("input", updateCalculator);
    ctrl.addEventListener("change", updateCalculator);
  });

  function syncTabFromHash() {
    var h = (window.location.hash || "").replace(/^#/, "");
    if (h && /^tab-/.test(h)) {
      activateTab(h, false);
    } else {
      activateTab("tab-repos", false);
    }
  }
  window.addEventListener("hashchange", syncTabFromHash);
  syncTabFromHash();
})();
