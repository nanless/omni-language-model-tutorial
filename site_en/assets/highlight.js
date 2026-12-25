/* Zero-CDN Syntax Highlighter & Copy Button (< 5 KB) */
(function(G){"use strict";
function E(s){return String(s).replace(/[&<>"']/g,function(c){return c==="&"?"&amp;":c==="<"?"&lt;":c===">"?"&gt;":c==='"'?"&quot;":"&#39;";});}
var R={
python:[
["hl-com",/#[^\n]*/y],
["hl-str",/[rRbBuUfF]{0,2}(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')/y],
["hl-dec",/@[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*/y],
["hl-kw",/\b(?:and|as|assert|async|await|break|class|continue|def|del|elif|else|except|False|finally|for|from|global|if|import|in|is|lambda|None|nonlocal|not|or|pass|raise|return|True|try|while|with|yield)\b/y],
["hl-bi",/\b(?:abs|all|any|bool|bytes|dict|enumerate|float|int|isinstance|len|list|map|max|min|open|print|range|round|set|sorted|str|sum|tuple|type|zip|np|torch)\b/y],
["hl-num",/\b(?:0[xXbBoO][\da-fA-F_]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?j?)\b/y]],
bash:[
["hl-com",/#[^\n]*/y],
["hl-str",/"(?:\\.|[^"\\])*"|'[^']*'/y],
["hl-var",/\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*|\d|[?$@*#])/y],
["hl-flg",/(?:^|(?<=[\s(]))--?[A-Za-z0-9][\w-]*/y],
["hl-kw",/\b(?:if|then|else|elif|fi|for|in|do|done|while|case|esac|export|local|return|set|cd|echo|python3?|pytest|git|curl|uv|pip|npm|node|ffmpeg)\b/y],
["hl-num",/\b\d+(?:\.\d+)?\b/y]],
json:[
["hl-key",/"(?:\\.|[^"\\])*"(?=\s*:)/y],
["hl-str",/"(?:\\.|[^"\\])*"/y],
["hl-kw",/\b(?:true|false|null)\b/y],
["hl-num",/-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b/y]],
yaml:[
["hl-com",/#[^\n]*/y],
["hl-str",/"(?:\\.|[^"\\])*"|'[^']*'/y],
["hl-key",/^[ \t-]*[A-Za-z0-9_.-]+(?=\s*:)/my],
["hl-kw",/\b(?:true|false|null|yes|no|on|off)\b/iy],
["hl-num",/-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b/y]]};
var A={py:"python",python3:"python",python:"python",sh:"bash",shell:"bash",zsh:"bash",bash:"bash",console:"bash",json:"json",yml:"yaml",yaml:"yaml"};
function detect(el){
var c=(el.className||"")+" "+((el.parentElement&&el.parentElement.className)||"");
var m=c.match(/(?:language-|lang-)([A-Za-z0-9_+-]+)/i);
if(m)return A[m[1].toLowerCase()]||"";
var t=(el.textContent||"").trim();
if(/^(?:def |class |import |from \S+ import )/.test(t))return"python";
if(/^(?:\$ |#!\/bin\/|python3?\s|\.venv\/bin\/|git |curl )/.test(t))return"bash";
if(/^[\[{][\s\S]*[\]}]$/.test(t)&&/"\w+"\s*:/.test(t))return"json";
return"";}
function tokenize(text,lang){
var rs=R[lang];if(!rs)return E(text);
var out=[],p=0,n=text.length;
while(p<n){var hit=0;
for(var i=0;i<rs.length;i++){var re=rs[i][1];re.lastIndex=p;var m=re.exec(text);
if(m&&m[0].length){out.push('<span class="'+rs[i][0]+'">'+E(m[0])+"</span>");p+=m[0].length;hit=1;break;}}
if(!hit){var q=p+1;while(q<n&&/\w/.test(text[p])&&/\w/.test(text[q]))q++;out.push(E(text.slice(p,q)));p=q;}}
return out.join("");}
function copy(text,btn,en){
function ok(){var o=btn.dataset.origLabel||btn.textContent;btn.dataset.origLabel=o;btn.textContent=en?"Copied":"已复制";btn.classList.add("is-copied");clearTimeout(btn._t);btn._t=setTimeout(function(){btn.textContent=o;btn.classList.remove("is-copied");},1500);}
function fb(){var ta=document.createElement("textarea");ta.value=text;ta.style.cssText="position:fixed;opacity:0;pointer-events:none;";document.body.appendChild(ta);ta.select();try{if(document.execCommand("copy"))ok();}catch(_){}document.body.removeChild(ta);}
if(navigator.clipboard&&window.isSecureContext)navigator.clipboard.writeText(text).then(ok,fb);else fb();}
function enhancePre(pre){
if(!pre||pre.dataset.hlDone==="1")return;pre.dataset.hlDone="1";
var code=pre.querySelector("code"),raw=code?code.textContent:pre.textContent,lang=code?detect(code):"";
if(code&&lang){code.innerHTML=tokenize(raw,lang);code.dataset.hlLang=lang;}
var en=/^en/i.test(document.documentElement.lang||"");
var wrap=pre.parentElement&&pre.parentElement.classList.contains("code-block-wrap")?pre.parentElement:null;
if(!wrap){wrap=document.createElement("div");wrap.className="code-block-wrap";pre.parentNode.insertBefore(wrap,pre);wrap.appendChild(pre);}
if(!wrap.querySelector(".code-toolbar")){
var bar=document.createElement("div");bar.className="code-toolbar";
var tag=document.createElement("span");tag.className="code-lang-tag";tag.textContent=lang?lang.toUpperCase():"TEXT";
var btn=document.createElement("button");btn.type="button";btn.className="code-copy-btn";
btn.setAttribute("aria-label",en?"Copy code":"复制代码");btn.textContent=en?"Copy":"复制";
btn.addEventListener("click",function(){copy(raw,btn,en);});
bar.appendChild(tag);bar.appendChild(btn);wrap.insertBefore(bar,pre);}}
function highlightAll(s){var ps=(s||document).querySelectorAll("pre");for(var i=0;i<ps.length;i++)enhancePre(ps[i]);}
G.OmniHighlight={highlightAll:highlightAll,enhancePre:enhancePre,tokenize:tokenize};
if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",function(){highlightAll(document);},{once:true});else highlightAll(document);
})(typeof globalThis!=="undefined"?globalThis:window);
