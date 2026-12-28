/* PDF-only source-bound SVG mathematics. Fixed MathJax 3.2.2 / SRE 4.0.6. */
// SRE 4.0.6 supplies English structural speech. Translate authored Chinese
// annotations inside TeX formulas so every SVG carries clean English speech.
const englishLabels = {
  "帧": "frames", "重叠": "overlap", "样本": "samples", "采样": "samples",
  "采样点": "samples", "样本点": "samples",
  "秒": "seconds", "毫秒": "milliseconds", "满足": "satisfies",
  "万": "times ten thousand", "亿": "times one hundred million",
  "个参数": "parameters", "常数": "constant", "或": "or",
  "通过": "pass", "失败": "fail", "证据不足": "insufficient evidence",
  "平均": "mean", "反例": "counterexample", "倍": "times",
  "见式": "see equation", "存在": "there exists", "其他情形": "otherwise",
  "对每个": "for each", "使": "such that", "线性": "linear",
  "文本": "text", "音频": "audio", "语音": "speech", "视频": "video",
  "码本": "codebook", "延迟": "delay", "输入": "input", "输出": "output",
  "目标": "target", "残差": "residual", "噪声": "noise", "干净": "clean",
  "级联": "cascaded", "全双工": "full duplex", "用户": "user", "系统": "system",
  "思考": "thinker", "发声": "talker", "显存": "memory", "带宽": "bandwidth",
  "奖励": "reward", "优势": "advantage", "量化": "quantization",
  "恰好": "exactly", "词": "words", "词元": "tokens", "字": "characters",
  "音节": "syllables", "男": "male", "女": "female",
  "比特": "bits", "字节": "bytes", "千字节": "kilobytes", "兆字节": "megabytes",
  "吉字节": "gigabytes", "分贝": "decibels", "赫兹": "hertz", "千赫": "kilohertz",
  "总": "total", "均值": "mean", "方差": "variance", "约": "approximately",
  "即": "that is", "若": "if", "否则": "otherwise", "其他": "otherwise",
  "其中": "where", "且": "and", "次": "times", "层": "layers",
  "路": "channels", "通道": "channels", "声道": "channels", "帧率": "frame rate",
  "比特率": "bitrate", "频点": "frequency bins", "头": "heads", "步": "steps",
  "轮": "turns", "人": "speakers", "说话人": "speaker", "模型": "model",
  "编码器": "encoder", "解码器": "decoder", "声码器": "vocoder",
  "首包": "first packet", "首字": "first token", "端到端": "end to end",
  "实时": "real time", "离线": "offline", "流式": "streaming",
  "因果": "causal", "非因果": "non causal",
  "正": "positive", "负": "negative", "高": "high", "低": "low",
  "大": "large", "小": "small", "左": "left", "右": "right",
  "前": "front", "后": "back", "上": "upper", "下": "lower",
  "内": "inner", "外": "outer", "无": "none", "有": "with", "非": "not",
  "真": "true", "假": "false", "单": "single", "双": "dual", "多": "multi",
  "全": "full", "半": "half", "实": "real", "虚": "imaginary",
  "零": "zero", "一": "one", "二": "two", "三": "three", "四": "four",
  "主干": "backbone", "保留率": "retention rate", "信任域比率": "trust region ratio",
  "信用与奖励来源": "credit and reward source", "八度": "octave",
  "单帧总耗时": "single frame total time", "单靠方差凭空虚高": "inflated purely by variance",
  "卷积": "convolution", "原始波形": "raw waveform",
  "参考策略锚定": "reference policy anchoring", "因果编码器": "causal encoder",
  "因果解码器": "causal decoder", "垂线长": "perpendicular length",
  "声带细锯齿": "vocal fold fine harmonics", "声道大包络": "vocal tract coarse envelope",
  "复制重建梯度": "copy reconstruction gradient", "大包络": "coarse envelope",
  "帧拼接": "frame stacking", "帧跨度": "frame stride", "影长": "projection length",
  "总卡时": "total GPU hours", "情感": "emotion",
  "掩码粒度与可微通道": "mask granularity and differentiable path",
  "查字典": "codebook lookup", "每帧比特数": "bits per frame",
  "每秒槽位数": "slots per second", "细锯齿": "fine harmonics",
  "编码": "encode", "解码": "decode", "词义": "lexical meaning",
  "语料小时": "corpus hours", "轴转置": "axis transpose", "适配器": "adapter",
  "门控": "gating", "隐式格点": "implicit grid",
  "稀疏专家": "sparse MoE", "残余回声": "residual echo", "附和": "backchannel",
  "插话": "barge in", "帧移": "frame shift", "音素": "phoneme",
  "共振峰": "formant", "混响": "reverberation", "伪造": "spoof",
  "水印": "watermark", "方言": "dialect", "熵": "entropy",
  "先验": "prior", "后验": "posterior", "去噪": "denoising",
  "掩码": "mask", "置信度": "confidence", "对齐": "alignment",
  "增益": "gain", "基频": "fundamental frequency", "语速": "speaking rate",
  "情绪": "emotion", "停顿": "pause", "抢话": "interruption",
  "静默": "silence", "信噪比": "signal to noise ratio", "吞吐": "throughput",
  "并发": "concurrency", "路由": "routing", "策略": "policy",
  "参考": "reference", "旧策略": "old policy", "新策略": "new policy",
  "参考策略": "reference policy", "回声": "echo", "打断": "barge in",
  "轮次": "turn", "话轮": "turn", "帧长": "frame length",
  "窗长": "window length", "步长": "step size", "频带": "frequency band",
  "梅尔": "mel", "梅尔谱": "mel spectrogram", "声谱": "spectrogram",
  "语谱": "spectrogram", "能量": "energy", "功率": "power",
  "相位": "phase", "幅度": "magnitude", "幅值": "amplitude",
  "时延": "latency", "首字延迟": "time to first token", "首包延迟": "time to first audio",
  "吞吐量": "throughput", "词错率": "word error rate", "字错率": "character error rate",
  "等错率": "equal error rate", "阈值": "threshold", "惩罚": "penalty",
  "正则": "regularization", "损失": "loss", "梯度": "gradient",
  "权重": "weight", "偏置": "bias", "缩放": "scaling",
  "归一化": "normalization", "注意力": "attention", "投影": "projection",
  "融合": "fusion", "多模态": "multimodal", "视觉": "vision",
  "图像": "image", "语义": "semantic", "声学": "acoustic",
  "副语言": "paralinguistic", "韵律": "prosody", "音高": "pitch",
  "音色": "timbre", "口音": "accent", "人声": "vocal",
  "背景": "background", "音乐": "music", "音效": "sound effect",
  "空间": "spatial", "方位": "azimuth", "距离": "distance",
  "阵列": "array", "波束": "beam", "降噪": "noise suppression",
  "分离": "separation", "增强": "enhancement", "重建": "reconstruction",
  "合成": "synthesis", "克隆": "cloning", "伪造检测": "spoofing detection",
  "隐私": "privacy", "匿名化": "anonymization", "护栏": "guardrail",
  "拒绝": "refusal", "合规": "compliance", "安全": "safety",
  "对抗": "adversarial", "扰动": "perturbation", "专家": "expert",
  "稀疏": "sparse", "激活": "activation", "剪枝": "pruning",
  "蒸馏": "distillation", "微调": "fine tuning", "预训练": "pretraining",
  "后训练": "post training", "偏好": "preference", "基线": "baseline",
  "温度": "temperature", "剪裁": "clipping", "交叉熵": "cross entropy",
  "散度": "divergence", "互信息": "mutual information", "似然": "likelihood",
  "期望": "expectation", "标准差": "standard deviation", "中位数": "median",
  "分位数": "quantile", "余弦": "cosine", "边界": "boundary",
  "约束": "constraint", "条件": "condition", "联合": "joint",
  "边缘": "marginal", "最优": "optimal", "近似": "approximate",
  "精确": "exact", "理论": "theoretical", "实测": "measured",
  "最大": "maximum", "最小": "minimum", "上限": "upper bound",
  "下限": "lower bound", "批次": "batch", "批大小": "batch size",
  "检测": "detection", "分类": "classification"
};

function englishFormulaSpeech(rawSpeech, identity) {
  const text = rawSpeech.replace(/\s+/g, " ").trim();
  const hanPhrase = /(?:normal )?\p{Script=Han}(?:(?: (?:normal )?)?\p{Script=Han})*/gu;
  return text.replace(hanPhrase, phrase => {
    const label = phrase.replace(/normal | /g, "");
    if (!Object.hasOwn(englishLabels, label))
      throw Error("Untranslated Chinese formula annotation in " + identity + ": " + label);
    return englishLabels[label];
  });
}

(function () {
  "use strict";
  function resolveMathJaxBase() {
    const meta = typeof document !== "undefined"
      ? document.querySelector('meta[name="omni-repo-root"]')
      : null;
    const raw = meta ? (meta.getAttribute("content") || "").trim() : "";
    if (!raw) return "../scripts/vendor/mathjax-3.2.2/";
    if (/^\/+$/.test(raw)) return "/scripts/vendor/mathjax-3.2.2/";
    return raw.replace(/\/+$/, "") + "/scripts/vendor/mathjax-3.2.2/";
  }
  async function verifyAssetBytes(hashes) {
    const mathjaxBase = resolveMathJaxBase();
    for (const [name, expected] of Object.entries(hashes)) {
      const url = new URL(mathjaxBase + name, location.href);
      const bytes = await new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open("GET", url.href); request.responseType = "arraybuffer";
        request.onload = () => {
          if ((request.status !== 200 && !(url.protocol === "file:" && request.status === 0))
              || !request.response || !request.response.byteLength)
            reject(Error("Missing fixed mathematical resource: " + name));
          else resolve(request.response);
        };
        request.onerror = () => reject(Error("Cannot read fixed mathematical resource: " + name));
        request.send();
      });
      const digest = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)))
        .map(value => value.toString(16).padStart(2, "0")).join("");
      if (digest !== expected) throw Error("Mismatched fixed mathematical resource: " + name);
    }
  }
  async function loadMetricsFont() {
    await verifyAssetBytes({
      "output/chtml/fonts/woff-v2/MathJax_Math-Regular.woff":
        "c01d3321e89b403c4b811aa153c4e618eda3421f92d8a072a02c8d190782a191"
    });
    const loaded = await document.fonts.load('16px "OMNI TeX Metrics"', "x");
    if (loaded.length !== 1 || loaded[0].status !== "loaded"
        || !document.fonts.check('16px "OMNI TeX Metrics"', "x"))
      throw Error("Missing fixed SVG unit metrics font");
  }
  async function repeatTableHeaderMath(staged) {
    const serializer = new XMLSerializer();
    // Phase 1 (Read): collect header math nodes and computed styles in one read batch.
    const candidates = [];
    for (const {root, svg} of staged) {
      if (!root.closest("thead th")) continue;
      const textFonts = [...svg.querySelectorAll("text")].map(label => getComputedStyle(label).fontFamily);
      const color = getComputedStyle(svg).color;
      candidates.push({svg, textFonts, color});
    }
    if (!candidates.length) return;
    // Phase 2 (Write): serialize SVGs and swap into <img> in one write batch.
    const loads = [];
    for (const {svg, textFonts, color} of candidates) {
      const math = svg.cloneNode(true);
      const clonedTexts = math.querySelectorAll("text");
      for (let index = 0; index < textFonts.length; index++) {
        if (clonedTexts[index]) clonedTexts[index].style.fontFamily = textFonts[index];
      }
      math.style.color = color;
      const image = document.createElement("img");
      image.alt = svg.getAttribute("aria-label");
      image.lang = svg.getAttribute("lang");
      image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(serializer.serializeToString(math));
      image.className = "pdf-table-header-math";
      image.style.width = svg.style.width || svg.getAttribute("width");
      image.style.maxWidth = "100%";
      image.style.height = "auto";
      image.style.verticalAlign = svg.style.verticalAlign;
      svg.replaceWith(image);
      loads.push(image.decode());
    }
    await Promise.all(loads);
  }
  async function prepare() {
    if (MathJax.version !== "3.2.2" || MathJax.startup.output.name !== "SVG")
      throw Error("Unexpected MathJax version or output");
    const sources = JSON.parse(document.getElementById("pdf-math-sources").textContent);
    const expected = new Map(sources.map(source => [source.id, source]));
    if (expected.size !== sources.length) throw Error("Duplicate math source identity");
    await verifyAssetBytes({
      "sre/mathmaps/base.json": "83311887b069476a6a4d0c6afe7f8e55075c85b44b029588739c0d835fc912b8",
      "sre/mathmaps/en.json": "19d9b309dc0d25d2bde2d3130bd3772b6d7c3f8316ebbd85306bef55ac89b2a7"
    });
    const wrappers = document.querySelectorAll("span[data-pdf-math-id]");
    if (wrappers.length !== sources.length) throw Error("Incomplete live mathematical sources");
    const engine = MathJax._.a11y.sre.Sre;
    await engine.setupEngine({locale: "en", domain: "mathspeak", style: "default"});
    await engine.sreReady();
    const setup = engine.engineSetup();
    if (setup.locale !== "en" || setup.domain !== "mathspeak")
      throw Error("Unexpected speech language or rule domain");
    const probe = '<math xmlns="http://www.w3.org/1998/Math/MathML"><mfrac><mrow><mi>a</mi><mo>+</mo><mi>b</mi></mrow><mi>c</mi></mfrac></math>';
    if (engine.toSpeech(probe).replace(/\s+/g, " ").trim() !== "StartFraction a plus b Over c EndFraction")
      throw Error("Mathematical speech rules did not initialize correctly");
    const staged = [], seen = new Set();
    for (const item of MathJax.startup.document.math) {
      const root = item.typesetRoot;
      const wrapper = root && root.closest("[data-pdf-math-id]");
      if (!wrapper || !root.isConnected || !wrapper.isConnected)
        throw Error("Unbound or detached mathematical content");
      const source = expected.get(wrapper.dataset.pdfMathId);
      if (!source || seen.has(source.id) || source.sha256 !== wrapper.dataset.pdfMathSha)
        throw Error("Unknown, repeated or mismatched mathematical source");
      const mml = MathJax.startup.toMML(item.root);
      if (/<merror(?:\s|>)/.test(mml)) {
        const errMatch = mml.match(/data-mjx-error="([^"]*)"/);
        throw Error("Unknown or invalid TeX: " + source.id + (errMatch ? " (" + errMatch[1] + ")" : ""));
      }
      const rawSpeech = engine.toSpeech(mml);
      const speech = englishFormulaSpeech(rawSpeech, source.id);
      const svgs = root.querySelectorAll(":scope > svg");
      if (!speech || svgs.length !== 1 || !svgs[0].querySelector("path,text,rect,line,polygon"))
        throw Error("Missing speech or actual SVG paint: " + source.id);
      const decoder = document.createElement("textarea");
      decoder.innerHTML = source.tex.replace(/</g, "\\lt ");
      const tex = decoder.value.replace(/^\\*(\$\$?)/, "").replace(/\$\$?$/, "");
      if (item.math !== tex) throw Error("MathJax source differs from authored TeX: " + source.id);
      staged.push({source, root, wrapper, svg: svgs[0], mml, rawSpeech, speech});
      seen.add(source.id);
    }
    if (seen.size !== expected.size) throw Error("Incomplete mathematical rendering");
    for (const {source, root, wrapper, svg, speech} of staged) {
      root.removeAttribute("aria-hidden");
      svg.removeAttribute("aria-hidden");
      svg.setAttribute("role", "img");
      svg.setAttribute("lang", "en");
      svg.setAttribute("aria-label", "OMNI-MATH:" + source.id + ":" + source.sha256 + ":" + speech);
      for (const assistive of root.querySelectorAll("mjx-assistive-mml")) assistive.remove();
      wrapper.replaceWith(...wrapper.childNodes);
    }
    window.OmniPdfMath = staged.map(({source, mml, rawSpeech, speech}) => ({...source, mml, rawSpeech, speech}));
    await document.fonts.ready;
    if (window.OmniTutorialLayout) window.OmniTutorialLayout.apply();
    // Respect the active A4 content measure (e.g. 174mm ≈ 657px at 18mm side margins, or <=680px).
    const bodyW = document.body.clientWidth || 657;
    const maxW = Math.min(bodyW, 680);
    // Helper: measure formula-body vs right-aligned \tag label inside MathJax 3.2.2 tagged SVGs.
    // MathJax 3.2.2 renders \tag equations as sibling <svg data-table="true"> (centered body) and
    // <svg data-labels="true"> (right-aligned tag) inside an outer <svg width="100%">; fall back
    // to direct <g data-mml-node="mtd"> children of <g data-mml-node="mlabeledtr"> if present.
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
    // Helper: gently shift <svg data-table="true"> viewBox minX right (moves formula left on screen)
    // when a tagged equation hits the 75% font-size floor with tight right-tag clearance but spare left margin.
    function nudgeLabeledTableLeft(tblSvg, outerRect, shiftPx) {
      if (!tblSvg || shiftPx <= 0 || outerRect.height <= 0) return false;
      const vbAttr = tblSvg.getAttribute("viewBox");
      if (!vbAttr) return false;
      const parts = vbAttr.trim().split(/[\s,]+/).map(Number);
      if (parts.length !== 4 || parts.some(v => !Number.isFinite(v)) || parts[3] <= 0) return false;
      if (!tblSvg.dataset.origViewBox) tblSvg.dataset.origViewBox = vbAttr;
      const unitsPerPx = parts[3] / outerRect.height;
      parts[0] = +(parts[0] + shiftPx * unitsPerPx).toFixed(2);
      tblSvg.setAttribute("viewBox", parts.join(" "));
      return true;
    }
    // Helper: insert <wbr> after '_', '/', and '.' (before >=4-letter tokens) in long table
    // code/link text nodes so filenames, fault enums, and dotted APIs (e.g. conversation.item.truncate)
    // wrap cleanly at semantic boundaries while preserving short extensions like '.wav'/'.py'.
    const NOWRAP_SEL = ".tutorial-nowrap-ref, .tutorial-ex-id, a.eq-ref, a.fig-ref";
    function lockNowrapElements(scope) {
      for (const nw of scope.querySelectorAll(NOWRAP_SEL)) {
        for (const el of [nw, ...nw.querySelectorAll("code, a, span, strong, em")]) {
          el.style.whiteSpace = "nowrap";
          el.style.overflowWrap = "normal";
          el.style.wordBreak = "keep-all";
        }
      }
    }
    function insertIdentifierBreakHints(el) {
      if (el.dataset.pdfWbrApplied === "1") return;
      const raw = (el.textContent || "").trim();
      if (raw.length < 16 || !(/[_/]|\.(?=[A-Za-z]{4,})/.test(raw))) return;
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      const textNodes = [];
      let node;
      while ((node = walker.nextNode())) {
        if (node.parentElement && node.parentElement.closest("mjx-container, " + NOWRAP_SEL)) continue;
        if (/[_/]|\.(?=[A-Za-z]{4,})/.test(node.data)) textNodes.push(node);
      }
      for (const textNode of textNodes) {
        const parts = textNode.data.split(/([_/]+|\.(?=[A-Za-z]{4,}))/);
        if (parts.length <= 1) continue;
        const frag = document.createDocumentFragment();
        for (let i = 0; i < parts.length; i++) {
          const part = parts[i];
          if (!part) continue;
          frag.append(document.createTextNode(part));
          if (/^(?:[_/]+|\.)$/.test(part)) {
            const nextPart = parts[i + 1] || "";
            if (nextPart && !/^\s/.test(nextPart)) {
              frag.append(document.createElement("wbr"));
            }
          }
        }
        textNode.replaceWith(frag);
      }
      el.dataset.pdfWbrApplied = "1";
    }
    // 1. Batched Read-Write pipeline to clear MathJax min-width and proportionally scale oversized math SVGs.
    //    Eliminates per-equation forced synchronous layouts across multi-thousand-formula documents.
    const TARGET_TAG_GAP_PX = 16;
    const MIN_TAG_GAP_PX = 14;
    const SAFE_TAG_FLOOR_PCT = 75;

    // Phase 1A (Pure Write): clear min-width on all math containers and SVGs.
    for (const {root, svg} of staged) {
      root.style.minWidth = "0";
      svg.style.minWidth = "0";
    }
    // Phase 1B (Pure Read): batch-measure every equation's container limit and bounding rects.
    const mathMeasurements = [];
    for (const entry of staged) {
      const {root, svg} = entry;
      const parentBox = root.closest("td, th") || root.parentElement;
      const parentW = parentBox ? parentBox.clientWidth : 0;
      const limit = parentW > 40 ? Math.min(parentW - 4, maxW) : maxW;
      const labeled = measureLabeledEquation(svg);
      if (labeled) {
        const outerR = svg.getBoundingClientRect();
        mathMeasurements.push({kind: "labeled", entry, limit, labeled, outerR});
      } else {
        let paintW = svg.getBoundingClientRect().width;
        for (const child of svg.children) {
          const cw = child.getBoundingClientRect().width;
          if (cw > paintW) paintW = cw;
        }
        mathMeasurements.push({kind: "plain", entry, limit, paintW});
      }
    }
    // Phase 1C (Pure Write): apply initial font-size scaling in one batch.
    let activeLabeled = [];
    const scaledPlain = [];
    for (const m of mathMeasurements) {
      const {root} = m.entry;
      if (m.kind === "labeled") {
        const availW = m.outerR.width > 40 ? Math.min(m.outerR.width, maxW) : m.limit;
        const leftGap0 = m.labeled.bodyRect.left - m.outerR.left;
        if (m.labeled.gap < TARGET_TAG_GAP_PX || leftGap0 < -0.5 || m.labeled.bodyRect.width > availW) {
          const neededW = m.labeled.bodyRect.width + 2 * (m.labeled.labelRect.width + TARGET_TAG_GAP_PX);
          const pct = Math.max(SAFE_TAG_FLOOR_PCT, Math.min(100, Math.floor((availW / Math.max(neededW, 1)) * 100)));
          root.style.setProperty("font-size", pct + "%", "important");
          activeLabeled.push({entry: m.entry, availW, pct});
        }
      } else if (m.paintW > m.limit + 1) {
        const pct = Math.max(45, Math.floor((m.limit / m.paintW) * 97));
        root.style.setProperty("font-size", pct + "%", "important");
        scaledPlain.push({entry: m.entry, limit: m.limit});
      }
    }
    // Phase 1D (Batched Refinement): up to 2 batched read->write passes on the small scaled subset.
    for (let pass = 0; pass < 2 && activeLabeled.length > 0; pass++) {
      // Read batch
      const reads = activeLabeled.map(item => ({
        item,
        afterOuter: item.entry.svg.getBoundingClientRect(),
        after: measureLabeledEquation(item.entry.svg),
      }));
      // Write batch
      const nextActive = [];
      for (const {item, afterOuter, after} of reads) {
        if (!after) continue;
        const afterLeftGap = after.bodyRect.left - afterOuter.left;
        if (after.gap >= MIN_TAG_GAP_PX && afterLeftGap >= -0.5) continue;
        if (item.pct > SAFE_TAG_FLOOR_PCT) {
          const afterAvail = Math.min(afterOuter.width || item.availW, maxW);
          const denom = Math.max(after.bodyRect.width + 2 * after.labelRect.width, 1);
          const ratio = (afterAvail - 2 * TARGET_TAG_GAP_PX) / denom;
          const nextPct = Math.max(SAFE_TAG_FLOOR_PCT, Math.min(item.pct - 1, Math.floor(item.pct * ratio)));
          if (nextPct < item.pct) {
            item.pct = nextPct;
            item.entry.root.style.setProperty("font-size", nextPct + "%", "important");
            nextActive.push(item);
          }
        }
      }
      activeLabeled = nextActive;
    }
    // Phase 1E (Batched Floor Nudge & Plain Fallback):
    // Read all scaled tagged equations and scaled plain equations in a single layout flush.
    const labeledCandidatesForNudge = mathMeasurements
      .filter(m => m.kind === "labeled")
      .map(m => {
        const pctMatch = (m.entry.root.style.fontSize || "").match(/^(\d+)%$/);
        return pctMatch ? {entry: m.entry, availW: m.outerR.width > 40 ? Math.min(m.outerR.width, maxW) : m.limit, pct: Number(pctMatch[1])} : null;
      })
      .filter(Boolean);
    if (labeledCandidatesForNudge.length || scaledPlain.length) {
      const floorReads = labeledCandidatesForNudge.map(item => ({
        item,
        floorOuter: item.entry.svg.getBoundingClientRect(),
        floorPair: measureLabeledEquation(item.entry.svg),
      }));
      const plainReads = scaledPlain.map(item => ({
        item,
        after: item.entry.svg.getBoundingClientRect(),
      }));
      // Write batch: nudge tight tagged equations left + clamp remaining oversized plain SVGs.
      const nudgedItems = [];
      for (const {item, floorOuter, floorPair} of floorReads) {
        if (floorPair && floorPair.gap < MIN_TAG_GAP_PX && floorPair.tblSvg) {
          const leftSlack = floorPair.bodyRect.left - floorOuter.left;
          const shiftPx = Math.min(TARGET_TAG_GAP_PX - floorPair.gap, Math.max(0, leftSlack - 6));
          if (shiftPx > 0.5) {
            nudgeLabeledTableLeft(floorPair.tblSvg, floorOuter, shiftPx);
          }
        }
        if (floorPair && floorPair.gap < MIN_TAG_GAP_PX) {
          nudgedItems.push(item);
        }
      }
      for (const {item, after} of plainReads) {
        if (after.width > item.limit + 1) {
          const ratio = item.limit / after.width;
          item.entry.svg.style.width = (after.width * ratio).toFixed(2) + "px";
          item.entry.svg.style.height = (after.height * ratio).toFixed(2) + "px";
        }
      }
      // Emergency last-resort guard (only if extreme formulas still collide after left-nudge).
      if (nudgedItems.length) {
        const finalReads = nudgedItems.map(item => ({
          item,
          finalPair: measureLabeledEquation(item.entry.svg),
          finalOuter: item.entry.svg.getBoundingClientRect(),
        }));
        for (const {item, finalPair, finalOuter} of finalReads) {
          if (finalPair && finalPair.gap < 12) {
            const finalAvail = Math.min(finalOuter.width || item.availW, maxW);
            const asymNeeded = finalPair.bodyRect.width + finalPair.labelRect.width + TARGET_TAG_GAP_PX + 8;
            if (asymNeeded > finalAvail) {
              const emergencyPct = Math.max(58, Math.floor(item.pct * (finalAvail / asymNeeded)));
              if (emergencyPct < item.pct) {
                item.entry.root.style.setProperty("font-size", emergencyPct + "%", "important");
              }
            }
          }
        }
      }
    }

    // 2. Batched Read-Write pipeline for wide multi-column tables.
    //    Keep tableLayout="auto" during stepwise font-size shrinking so tiny numeric columns pack
    //    naturally while wide arXiv/model columns keep space; fall back to proportional <colgroup>
    //    weights only if a table still exceeds maxW after scaling down to 8.2px.
    const tableItems = [];
    for (const table of document.querySelectorAll("table")) {
      const headerCells = Array.from(table.querySelectorAll("thead tr:first-child > *"));
      const firstRowCells = Array.from(table.querySelectorAll("tr:first-child > *"));
      const cols = headerCells.length || firstRowCells.length;
      if (!cols) continue;
      tableItems.push({table, headerCells, cols});
    }
    // Phase 2A (Pure DOM/Style Write): insert identifier break hints and lock nowrap tokens across all tables.
    for (const {table} of tableItems) {
      for (const token of table.querySelectorAll("td code, th code, td a, th a")) {
        if (
          token.matches(NOWRAP_SEL) ||
          token.closest(NOWRAP_SEL) ||
          token.querySelector(NOWRAP_SEL)
        ) continue;
        const txt = (token.textContent || "").trim();
        if (txt.length >= 16 && /[_/]|\.(?=[A-Za-z]{4,})/.test(txt)) {
          insertIdentifierBreakHints(token);
        }
        const longestUnbroken = txt.split(/[\s_/-]+|\.(?=[A-Za-z]{4,})/).reduce((m, s) => Math.max(m, s.length), 0);
        if (longestUnbroken >= 22) {
          token.style.overflowWrap = "anywhere";
          token.style.wordBreak = "break-word";
        }
      }
      lockNowrapElements(table);
    }
    // Phase 2B (Pure Read): batch-measure all table widths in one layout pass.
    const wideTables = [];
    for (const item of tableItems) {
      if (item.table.getBoundingClientRect().width > maxW + 1 || item.cols >= 8) {
        const steps = item.cols >= 10 ? [9.8, 9.2, 8.6, 8.2]
          : (item.cols >= 8 ? [10.8, 10.0, 9.2, 8.6, 8.2] : [11.4, 10.6, 9.8, 9.0, 8.2]);
        wideTables.push({...item, steps, stepIdx: 0});
      }
    }
    // Phase 2C (Pure Write): apply compact auto-layout styling and initial font-size step to all wide tables.
    for (const item of wideTables) {
      const {table, cols, steps} = item;
      table.style.tableLayout = "auto";
      table.style.width = "100%";
      table.style.maxWidth = maxW + "px";
      const pad = cols >= 10 ? "2.5px 3.5px" : (cols >= 8 ? "3px 4px" : "4px 5px");
      for (const cell of table.querySelectorAll("th, td")) {
        cell.style.padding = pad;
        cell.style.whiteSpace = "normal";
        cell.style.wordBreak = "normal";
        cell.style.overflowWrap = "break-word";
      }
      for (const inner of table.querySelectorAll(".tutorial-table-label, .tutorial-math-tail")) {
        inner.style.whiteSpace = "normal";
      }
      lockNowrapElements(table);
      table.style.fontSize = steps[0] + "px";
      item.stepIdx = 1;
    }
    // Phase 2D (Stepwise Batched Read -> Write): shrink remaining overflowing tables together per step.
    let activeTables = wideTables;
    const stillWideTables = [];
    while (activeTables.length > 0) {
      // Read batch
      const overflowing = activeTables.filter(item => item.table.getBoundingClientRect().width > maxW + 1);
      // Write batch
      const nextActive = [];
      for (const item of overflowing) {
        if (item.stepIdx < item.steps.length) {
          item.table.style.fontSize = item.steps[item.stepIdx] + "px";
          item.stepIdx += 1;
          nextActive.push(item);
        } else {
          stillWideTables.push(item);
        }
      }
      activeTables = nextActive;
    }
    // Phase 2E (Batched Fixed-Layout Fallback): measure all still-overflowing tables first, then write <colgroup>.
    if (stillWideTables.length > 0) {
      const minNowrapCap = Math.min(130, maxW * 0.24);
      // Read batch
      const fixedPlans = [];
      for (const item of stillWideTables) {
        const {table, headerCells, cols} = item;
        const minNowrapWidths = new Array(cols).fill(28);
        for (const tr of table.querySelectorAll("tr")) {
          const cells = Array.from(tr.children);
          if (cells.length !== cols || !cells.every(c => (c.colSpan || 1) === 1)) continue;
          cells.forEach((c, idx) => {
            const nwNodes = c.querySelectorAll(NOWRAP_SEL);
            if (!nwNodes.length) return;
            const cs = getComputedStyle(c);
            const hPad = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0) + 6;
            for (const nw of nwNodes) {
              const need = Math.min(minNowrapCap, nw.getBoundingClientRect().width + hPad);
              if (need > minNowrapWidths[idx]) minNowrapWidths[idx] = need;
            }
          });
        }
        let sumMin = minNowrapWidths.reduce((a, b) => a + b, 0);
        if (sumMin > maxW) {
          const scale = maxW / sumMin;
          for (let i = 0; i < cols; i++) {
            minNowrapWidths[i] = Math.max(20, Math.floor(minNowrapWidths[i] * scale));
          }
          sumMin = minNowrapWidths.reduce((a, b) => a + b, 0);
        }
        let sampleRow = headerCells.length === cols ? headerCells : null;
        if (!sampleRow) {
          for (const tr of table.querySelectorAll("tr")) {
            const cells = Array.from(tr.children);
            if (cells.length === cols && cells.every(c => (c.colSpan || 1) === 1)) {
              sampleRow = cells;
              break;
            }
          }
        }
        const natWidths = (sampleRow && sampleRow.length === cols)
          ? sampleRow.map(c => Math.max(c.getBoundingClientRect().width, 28))
          : null;
        fixedPlans.push({table, cols, minNowrapWidths, sumMin, natWidths});
      }
      // Write batch
      for (const {table, cols, minNowrapWidths, sumMin, natWidths} of fixedPlans) {
        if (natWidths) {
          let allocWidths;
          if (sumMin > 0 && sumMin <= maxW) {
            const flex = natWidths.map((w, idx) => Math.max(0, w - minNowrapWidths[idx]));
            const sumFlex = flex.reduce((a, b) => a + b, 0);
            const freeBudget = Math.max(0, maxW - sumMin);
            allocWidths = minNowrapWidths.map((mw, idx) => (
              sumFlex > 0 ? mw + (freeBudget * flex[idx]) / sumFlex : mw + freeBudget / cols
            ));
          } else {
            allocWidths = natWidths.map((w, idx) => Math.max(w, minNowrapWidths[idx]));
          }
          const totalW = allocWidths.reduce((a, b) => a + b, 0) || cols;
          for (const oldCg of table.querySelectorAll(":scope > colgroup")) oldCg.remove();
          const cg = document.createElement("colgroup");
          let pctAcc = 0;
          allocWidths.forEach((w, idx) => {
            const col = document.createElement("col");
            const pct = idx === cols - 1
              ? Math.max(1, 100 - pctAcc)
              : Number(((w / totalW) * 100).toFixed(2));
            pctAcc += pct;
            col.style.width = pct.toFixed(2) + "%";
            cg.append(col);
          });
          table.prepend(cg);
        }
        table.style.tableLayout = "fixed";
        table.style.width = "100%";
        table.style.maxWidth = maxW + "px";
        for (const cell of table.querySelectorAll("th, td")) {
          cell.style.overflowWrap = "anywhere";
          cell.style.wordBreak = "break-word";
        }
        lockNowrapElements(table);
      }
    }
    // 3. Batched Read-Write re-check for any remaining math SVG inside narrowed fixed tables.
    const cellMathReads = [];
    for (const {root, svg} of staged) {
      const cell = root.closest("td, th");
      if (!cell) continue;
      const cW = Math.max(cell.clientWidth - 6, 28);
      const rect = svg.getBoundingClientRect();
      if (rect.width > cW + 1) {
        cellMathReads.push({svg, cW, rect});
      }
    }
    for (const {svg, cW, rect} of cellMathReads) {
      const ratio = cW / rect.width;
      svg.style.width = (rect.width * ratio).toFixed(2) + "px";
      svg.style.height = (rect.height * ratio).toFixed(2) + "px";
    }
    await repeatTableHeaderMath(staged);
    // 4. Lightweight read-only overflow observation scan (does not mutate layout).
    const bodyRect = document.body.getBoundingClientRect();
    const overflowLimit = bodyRect.right + 1.5;
    const overflowElements = [];
    const overflowSel = 'table, pre, img, svg, mjx-container[display="true"], .vol-glossary-card-page';
    for (const el of document.querySelectorAll(overflowSel)) {
      const tag = el.tagName.toLowerCase();
      if (tag === "svg" && el.parentElement && el.parentElement.closest('svg, mjx-container[display="true"]')) {
        continue;
      }
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) continue;
      if (rect.right > overflowLimit) {
        overflowElements.push({
          tag,
          id: el.id || "",
          className: typeof el.className === "string" ? el.className : (el.getAttribute("class") || ""),
          right: +rect.right.toFixed(2),
          bodyRight: +bodyRect.right.toFixed(2),
          overflowPx: +(rect.right - bodyRect.right).toFixed(2),
          width: +rect.width.toFixed(2),
        });
      }
    }
    window.__pdfOverflowElements = overflowElements;
    document.documentElement.dataset.pdfOverflowCount = String(overflowElements.length);
    window.__pdfMathReady = seen.size;
    document.documentElement.dataset.pdfMathReady = String(seen.size);
    return seen.size;
  }
  window.MathJax = {
    loader: {paths: {sre: resolveMathJaxBase() + "sre/mathmaps"},
      load: ["a11y/sre", "[tex]/boldsymbol"]},
    tex: {inlineMath: [["$", "$"], ["\\(", "\\)"]], displayMath: [["$$", "$$"]],
      packages: {"[+]": ["boldsymbol"], "[-]": ["noundefined"]}},
    svg: {fontCache: "none"},
    startup: {pageReady: () => loadMetricsFont().then(() => MathJax.startup.defaultPageReady()).then(prepare)}
  };
})();
