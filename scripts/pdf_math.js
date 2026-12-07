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
  "零": "zero", "一": "one", "二": "two", "三": "three", "四": "four"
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
  async function verifyAssetBytes(hashes) {
    for (const [name, expected] of Object.entries(hashes)) {
      const url = new URL("../scripts/vendor/mathjax-3.2.2/" + name, location.href);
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
    const loads = [];
    for (const {root, svg} of staged) {
      if (!root.closest("thead th")) continue;
      const math = svg.cloneNode(true);
      for (const [index, label] of [...svg.querySelectorAll("text")].entries()) {
        math.querySelectorAll("text")[index].style.fontFamily = getComputedStyle(label).fontFamily;
      }
      math.style.color = getComputedStyle(svg).color;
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
      if (/<merror(?:\s|>)/.test(mml)) throw Error("Unknown or invalid TeX: " + source.id);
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
    const maxW = Math.min(document.body.clientWidth || 680, 680);
    // 1. Clear MathJax min-width and proportionally scale any oversized math SVG (incl. nested tagged SVG) into A4 width.
    for (const {root, svg} of staged) {
      root.style.minWidth = "0";
      svg.style.minWidth = "0";
      const parentBox = root.closest("td, th") || root.parentElement;
      const limit = parentBox && parentBox.clientWidth > 40 ? Math.min(parentBox.clientWidth - 4, maxW) : maxW;
      let paintW = svg.getBoundingClientRect().width;
      for (const child of svg.children) {
        const cw = child.getBoundingClientRect().width;
        if (cw > paintW) paintW = cw;
      }
      if (paintW > limit + 1) {
        const pct = Math.max(45, Math.floor((limit / paintW) * 97));
        root.style.setProperty("font-size", pct + "%", "important");
        const after = svg.getBoundingClientRect();
        if (after.width > limit + 1) {
          const ratio = limit / after.width;
          svg.style.width = (after.width * ratio).toFixed(2) + "px";
          svg.style.height = (after.height * ratio).toFixed(2) + "px";
        }
      }
    }
    // 2. Prevent wide multi-column tables from triggering Chrome whole-document shrink-to-fit.
    for (const table of document.querySelectorAll("table")) {
      const cols = table.querySelectorAll("thead th").length || table.querySelectorAll("tr:first-child > *").length;
      if (table.getBoundingClientRect().width > maxW + 1 || cols >= 8) {
        table.style.tableLayout = "fixed";
        table.style.width = "100%";
        table.style.maxWidth = maxW + "px";
        table.style.fontSize = cols >= 10 ? "8.5px" : (cols >= 8 ? "9.8px" : "10.8px");
        for (const cell of table.querySelectorAll("th, td")) {
          cell.style.padding = cols >= 10 ? "2.5px 3px" : "3px 4px";
          cell.style.whiteSpace = "normal";
          cell.style.overflowWrap = "anywhere";
          cell.style.wordBreak = "break-word";
        }
        for (const inner of table.querySelectorAll(".tutorial-table-label, .tutorial-math-tail")) {
          inner.style.whiteSpace = "normal";
        }
      }
    }
    // 3. Re-check any remaining math SVG inside narrowed fixed tables.
    for (const {root, svg} of staged) {
      const cell = root.closest("td, th");
      if (!cell) continue;
      const cW = Math.max(cell.clientWidth - 6, 28);
      const rect = svg.getBoundingClientRect();
      if (rect.width > cW + 1) {
        const ratio = cW / rect.width;
        svg.style.width = (rect.width * ratio).toFixed(2) + "px";
        svg.style.height = (rect.height * ratio).toFixed(2) + "px";
      }
    }
    await repeatTableHeaderMath(staged);
    document.documentElement.dataset.pdfMathReady = String(seen.size);
    return seen.size;
  }
  window.MathJax = {
    loader: {paths: {sre: "../scripts/vendor/mathjax-3.2.2/sre/mathmaps"},
      load: ["a11y/sre", "[tex]/boldsymbol"]},
    tex: {inlineMath: [["$", "$"], ["\\(", "\\)"]], displayMath: [["$$", "$$"]],
      packages: {"[+]": ["boldsymbol"], "[-]": ["noundefined"]}},
    svg: {fontCache: "none"},
    startup: {pageReady: () => loadMetricsFont().then(() => MathJax.startup.defaultPageReady()).then(prepare)}
  };
})();
