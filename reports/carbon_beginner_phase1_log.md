# Phase 1 双语图件全量核查、权威生成器修复、独立红队复审与下游闭环报告（`carbon_beginner_phase1_log.md`）

- **记录时间**：`2026-12-21`（双语正式 PDF/UA-1 原子落盘与全量 73 套 / 763 项测试全绿终态）
- **执行角色**：Assistant `Carbon`
- **基线提交**：`main` @ `12a9af97edcd012aa1ba6cbdbc8e2c9f2eeadb25`（Phase 0 已封板基线；工作区未执行 `git add` / `git commit` / `git push` / `git branch`）
- **Phase 1 严格边界核验**：
  - **零改动禁区资产**：`chapters/*.md`（0 改）、`chapters_en/*.md`（0 改）、`codes/chapters/**/research*.md`（0 改）、`codes/chapters/**/core/*.py`（0 改）、`site{,_en}/assets/audio/*.wav`（0 改）、`reports/carbon_beginner_execution_log.md`（0 改）；零 PNG 文件重命名（`D3` 在 Phase 1 保持历史文件名前缀）。
  - **用户扩权（`revision3`）边界确认**：已记录用户关于“为取得零基础最佳教学效果，允许物理重排、增删或重写章节（`D1` 自 Phase 2 起不再作为硬约束）”的授权；本轮严格保持 **Phase 1 范围不触碰正文**，待 Phase 1 监工验收提交后进入 Phase 2 全局章节架构重审与规划。

---

## 1. 全量 338 张双语 PNG 真实 `convert("RGB")` 像素差异核定（勘误锁定）

对工作树 `figures/*.png`（169 张中文图）与 `figures_en/*.png`（169 张英文图）相对 `HEAD`（`12a9af97edcd012aa1ba6cbdbc8e2c9f2eeadb25`）逐张执行 `Image.open(...).convert("RGB")` 像素级比对，实测结果如下：

| 维度 | 中文图 (`figures/`) | 英文图 (`figures_en/`) | 双语合计 (`338` 张) | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **总跟踪 PNG 数** | `169` | `169` | **`338`** | 99 张定量图 + 70 张概念图（每语种） |
| **真实 RGB 像素变化图数** | **`56`** | **`57`** | **`113`** | 覆盖 **`59` 个唯一图号**（`54` 个中英双改 + `2` 个仅中文改 + `3` 个仅英文改） |
| └─ 其中外框像素尺寸变化 | `5` (`fig37, 49, 53, 66, 160`) | `7` (`fig06, 37, 49, 53, 66, 81, 160`) | `12` | `bbox_inches="tight"` 随图外缘标注消碰/收拢发生的微幅紧致框尺寸变化 |
| **仅 PNG 元数据/溯源重渲（`0` RGB 像素差异）** | **`113`** | **`112`** | **`225`** | 受权威脚本重跑联动刷新文件字节/溯源摘要，图面 RGB 像素与 `HEAD` 100% 一致 |

- **2 个仅中文 RGB 变化图号**：
  1. `fig109_concept_podcast_dialogue_prosody.png`（ZH `26,448 px / 1.23%`，EN `0 px`）：中文副语言标签由英文残留 `(laughs)` 汉化为 `（笑声）`，英文翻译表新旧键均映射至同一英文字符串故英文图面不变。
  2. `fig115_concept_sam_audio_dual_stem.png`（ZH `1,647 px / 0.08%`，EN `0 px`）：修正中文错别字 `"扣出目标声音"` → `"抠出目标声音"`，英文译文不变。
- **3 个仅英文 RGB 变化图号**（仅修改 `scripts/figure_en_translations.json`）：
  1. `fig76_ch16_partial_spoof_tfl_iou.png`（EN `11,761 px / 0.70%`）：`"Calibration ECE (↓)"` → `"Separate cal. ECE (↓)"`（对齐 `chapters_en/17_safety-watermarking-deepfake.md:384,607`）。
  2. `fig93_concept_five_model_boundaries.png`（EN `29,810 px / 1.49%`）：展开截断缩写 `"backch."` → `"backchannel"`（对齐 `chapters_en/01_paradigm-shift.md:88`）。
  3. `fig94_concept_six_paradigms_io.png`（EN `5,338 px / 0.23%`）：统一专有名词 `"0 speech tax"` → `"0 Voice Tax"`（对齐 `chapters_en/01_paradigm-shift.md:264,434`）。

### 1.1 全部 59 个真实 RGB 像素变化图号逐项核定明细表

| 图号 | 变更范围 | 中文 RGB 差异 | 英文 RGB 差异 | 权威源码落点 | 核心修复内容与一手依据 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `fig02` | ZH+EN | `72,401 px (4.34%)` | `67,941 px (4.12%)` | `make_quant_part1.py:451-463` | 消除左面板 `fig02(a)` `"仅绘 12 帧"` 与 `"WOLA 归一化"` 碰撞重叠（`ylim(-0.08,3.08)` 分层锚定）；对齐 `Ch00` COLA/WOLA 教学说明 |
| `fig06` | ZH+EN | `91,643 px (5.64%)` | `size 1741x930->1732x930` | `make_quant_part1.py` + `translations.json` | 补齐采样率与 token 帧率阶梯限定语，英文紧致边界同步收敛 |
| `fig08` | ZH+EN | `24,846 px (1.57%)` | `23,423 px (1.51%)` | `make_quant_part1.py` + `translations.json` | 补齐 `"语音税"` 机理仿真/教学对照口径限定语（对齐 `Ch01`） |
| `fig13` | ZH+EN | `92,742 px (5.40%)` | `85,422 px (5.13%)` | `make_quant_part1.py` + `translations.json` | 对齐 `Voxtral Realtime` 因果编码器 `4×` 帧堆叠 MLP（`1280×4→3072`，`50.0 Hz → 12.5 Hz`），依据 `chapters/02:355,363,792,1000` & `receptive_field.py:217` |
| `fig14` | ZH+EN | `11,056 px (0.67%)` | `22,240 px (1.36%)` | `make_quant_part1.py` + `translations.json` | 补齐 RVQ 残差衰减受控仿真限定语（对齐 `Ch03`） |
| `fig17` | ZH+EN | `10,351 px (0.63%)` | `25,766 px (1.59%)` | `make_quant_part1.py` + `translations.json` | 补齐编解码器码率-PESQ 帕累托点集来源限定语（文献锚点+机理仿真，对齐 `Ch03`） |
| `fig18` | ZH+EN | `91,406 px (5.58%)` | `90,261 px (5.61%)` | `make_quant_part1.py:1798-1806` | `fig18(b)` 流式声码器因果状态缓存标注双行折行（`ylim(-85,12)`、`xytext=(49.2,-76.2)`），消除英文 `"Strict causal state cache"` 与 `x=10%` 蓝色虚线穿字 |
| `fig30` | ZH+EN | `34,689 px (2.19%)` | `40,773 px (2.60%)` | `make_quant_part1.py` + `translations.json` | 补齐 AR TTS 熵塌缩环路机理仿真限定语（对齐 `Ch06`） |
| `fig32` | ZH+EN | `16,124 px (0.94%)` | `8,813 px (0.52%)` | `make_quant_part1.py` + `translations.json` | 补齐 CFG 共振峰过冲受控合成仿真限定语（对齐 `Ch06`） |
| `fig35` | ZH+EN | `17,283 px (0.93%)` | `8,506 px (0.45%)` | `make_quant_part1.py` + `translations.json` | 补齐 CLAP InfoNCE 相似度矩阵教学仿真限定语（对齐 `Ch07`） |
| `fig37` | ZH+EN | `size 1886x926->1939x927` | `size 1898x923->1959x924` | `make_quant_part1.py` + `translations.json` | 补齐 SER 韵律混淆矩阵教学模拟限定语并留足右侧色条间距（对齐 `Ch07`） |
| `fig41` | ZH+EN | `113,796 px (7.20%)` | `98,458 px (6.31%)` | `make_quant_part1.py` + `translations.json` | 补齐 OT-CFM 直线流与弯曲扩散轨迹机理示意限定语并优化注记排布（对齐 `Ch08`） |
| `fig44` | ZH+EN | `78,830 px (4.99%)` | `77,828 px (5.00%)` | `make_quant_part1.py:4061-4066` | 补齐 SAM-Audio 干声分离仿真限定语；将 `fig44(a)` 右上角角标下移至 `(0.975, 0.81)` 并设 `ylim(1.0,6.20)`，彻底消除与英文左上图例的水平逼近 |
| `fig46` | ZH+EN | `59,811 px (3.18%)` | `65,294 px (3.51%)` | `make_quant_part1.py` + `translations.json` | 对齐全双工五态机时间轴阈值与状态说明（`int_thresh=0.60, sys_turn_frames=12`，对齐 `Ch11 §11.1.3`） |
| `fig48` | ZH+EN | `11,410 px (0.65%)` | `5,033 px (0.29%)` | `make_quant_part1.py` + `translations.json` | 明确区分 `PersonaPlex 实验版 (Exp.: 70 ms, 0.992)` 与 `发布版 (Rel.: 170 ms, 0.908)`，依据 `chapters/11:478,543,622,725-739` |
| `fig49` | ZH+EN | `size 1772x955->1776x955` | `size 1765x944->1767x944` | `make_quant_part1.py` + `translations.json` | 补齐 Full-Duplex-Bench 前沿点集文献锚点+仿真限定语（对齐 `Ch11`） |
| `fig53` | ZH+EN | `size 1852x938->1839x938` | `size 1829x927->1819x927` | `make_quant_part2.py:1294-1302` | 对齐 `FP16 非解耦`（`4.5 路, ≥$0.038/分`）与 `vLLM-Omni 解耦 FP8` 盈亏平衡点（`346,914 / 609,981 / 1,119,196 分/月`，`Ch12:698-713`）；将右侧标注改设为 `ha="right", xytext=(272.0,0.186)` 消除右边界裁切 |
| `fig58` | ZH+EN | `53,056 px (3.24%)` | `46,802 px (2.89%)` | `make_quant_part2.py` + `translations.json` | 补齐 DuplexPO FCDR 帕累托曲线机理仿真限定语（对齐 `Ch10`） |
| `fig62` | ZH+EN | `43,462 px (2.68%)` | `39,682 px (2.46%)` | `make_quant_part2.py` + `translations.json` | 补齐少步蒸馏 NFE 折中曲线机理仿真限定语（对齐 `Ch13`） |
| `fig63` | ZH+EN | `25,873 px (1.56%)` | `17,829 px (1.08%)` | `make_quant_part2.py` + `translations.json` | 补齐动态 token 剪枝解析算力对比限定语（对齐 `Ch13`） |
| `fig66` | ZH+EN | `size 1925x978->2046x999` | `size 1927x965->2046x984` | `make_quant_part2.py:2597` | 补齐代理指标 vs 人工 MOS 仿真限定语；`fig66(a)` 右半区文字改为双行无衬线粗体 `+1.345±0.091\n(无锚点漂移)` / `(no anchor drift)`，远离 `x=1.56` 分隔线与右框线且不挤压左侧 x 轴刻度 |
| `fig72` | ZH+EN | `133,984 px (7.57%)` | `116,586 px (6.68%)` | `make_quant_part2.py:3369-3384` | 对齐 `Eq. 16-27`（`1 kbps, f_r=7.5 Hz, D=64, σ_z=√0.5 → σ_max ≈ 0.172 > σ_min = 0.1414`，`Ch16:249,255,756-768`）；重排 `fig72(b)` 使 `临界下界` 带底框且 `σ_max ≈ 0.172` 位于紫色 MSE 曲线下方 `(0.23,0.20)` 零碰线 |
| `fig75` | ZH+EN | `36,299 px (2.14%)` | `32,234 px (1.93%)` | `make_quant_part2.py` + `translations.json` | 补齐语音越狱 ASR 机理仿真限定语（对齐 `Ch17`） |
| `fig76` | EN-only | `0 px (meta-only)` | `11,761 px (0.70%)` | `figure_en_translations.json` | 英文校准误差标签精确化为 `"Separate cal. ECE (↓)"`（`chapters_en/17:384,607`） |
| `fig77` | ZH+EN | `4,750 px (0.28%)` | `5,425 px (0.32%)` | `make_quant_part2.py` + `translations.json` | 补齐声学水印编解码存活率机理仿真限定语（对齐 `Ch17`） |
| `fig81` | ZH+EN | `32,097 px (1.86%)` | `size 1793x944->1795x944` | `make_quant_part2.py` + `translations.json` | 补齐口吃 VAD 截断与临床混杂因素教学模拟限定语（对齐 `Ch19`） |
| `fig82` | ZH+EN | `11,064 px (0.66%)` | `18,860 px (1.15%)` | `make_quant_part2.py` + `translations.json` | 显式标注神经解码端到端时延拆解 `(3.5 s+130 ms = 3,630 ms)`，依据 `chapters/19:195,265,275,341,656` |
| `fig82b` | ZH+EN | `113,784 px (7.04%)` | `104,214 px (6.59%)` | `make_quant_part2.py` + `translations.json` | 优化工业声学 DCASE 域偏移 `xlim` 与 `"随机 0.50"` 基线标注留白（数值零改动，对齐 `Ch19:400-409,855-886`） |
| `fig89` | ZH+EN | `40,303 px (2.25%)` | `47,607 px (2.66%)` | `concept_part1.py` + `translations.json` | STFT 时频不确定性格网与教学示意口径精细化（对齐 `Ch00`） |
| `fig91` | ZH+EN | `4,630 px (0.22%)` | `5,906 px (0.28%)` | `concept_part1.py` + `translations.json` | RVQ 与 FSQ 几何量化示意标注消歧（对齐 `Ch00/Ch03`） |
| `fig93` | EN-only | `0 px (meta-only)` | `29,810 px (1.49%)` | `figure_en_translations.json` | 展开英文缩写 `"backch."` → `"backchannel"`（`chapters_en/01:88`） |
| `fig94` | EN-only | `0 px (meta-only)` | `5,338 px (0.23%)` | `figure_en_translations.json` | 统一英文术语 `"0 speech tax"` → `"0 Voice Tax"`（`chapters_en/01:264,434`） |
| `fig95` | ZH+EN | `20,352 px (1.02%)` | `23,492 px (1.18%)` | `concept_part1.py` + `translations.json` | 波形到 LLM 全链路帧率/维度标注与 `Ch02` 正文对齐 |
| `fig96` | ZH+EN | `20,639 px (1.04%)` | `26,366 px (1.33%)` | `concept_part1.py` + `translations.json` | HuBERT / BEATs 掩码自监督迭代聚类标签对齐 `Ch02` |
| `fig97` | ZH+EN | `65,983 px (2.99%)` | `66,971 px (3.05%)` | `concept_part1.py` + `translations.json` | 五类声学适配器（含 `Voxtral` `4×` 帧堆叠）参数与降采样比对齐 `Ch02` |
| `fig103` | ZH+EN | `52,632 px (2.31%)` | `49,871 px (2.19%)` | `concept_part2.py` + `translations.json` | TMRoPE 3D 时空旋转位置编码 40 ms 时间步示意对齐 `Ch04` |
| `fig109` | ZH-only | `26,448 px (1.23%)` | `0 px (meta-only)` | `concept_part2.py` | 播客对话副语言标签 `(laughs)` 汉化为 `（笑声）`（对齐 `Ch06`） |
| `fig110` | ZH+EN | `26,292 px (1.30%)` | `78,611 px (3.91%)` | `concept_part3.py` + `translations.json` | LALM 音频描述与问答输入输出示例标签精细化（对齐 `Ch07`） |
| `fig115` | ZH-only | `1,647 px (0.08%)` | `0 px (meta-only)` | `concept_part3.py` | 修正中文错别字 `"扣出"` → `"抠出"`（`Ch08` SAM-Audio 双干路概念图） |
| `fig116` | ZH+EN | `13,815 px (0.59%)` | `18,829 px (0.80%)` | `concept_part3.py` + `translations.json` | L0–L3 全双工分级时延与能力边界标签对齐 `Ch11:88-160` |
| `fig117` | ZH+EN | `14,564 px (0.69%)` | `31,550 px (1.51%)` | `concept_part3.py` + `translations.json` | Moshi 双流与 MiniCPM-o TDM 时分复用示意对齐 `Ch11:433-444,554-581`，英文统一大写 `<PAD>` |
| `fig123` | ZH+EN | `8,202 px (0.37%)` | `2,074 px (0.09%)` | `concept_part3.py` + `translations.json` | 音频强化学习谱系分类标签对齐 `Ch10` |
| `fig124` | ZH+EN | `14,149 px (0.70%)` | `8,793 px (0.43%)` | `concept_part3.py` + `translations.json` | DuplexPO MGRD 多粒度奖励窗口标注对齐 `Ch10` |
| `fig127` | ZH+EN | `32,258 px (1.49%)` | `41,012 px (1.90%)` | `concept_part4.py` + `translations.json` | 对齐 `llama.cpp` Omni 滑动 KV 同步原语（`Mutex+CV` 与 `llama_memory_seq_add(..., -500)`），依据 `chapters/13:612-646` |
| `fig128` | ZH+EN | `358,517 px (16.08%)` | `340,469 px (15.36%)` | `concept_part4.py` + `translations.json` | 四大评测红线卡片内容与 `Ch14:104-151,707,757-776` 指标体系对齐（注：`Ch14:108-109` 读图导引卡片方位文字留待 Phase 2 同步） |
| `fig129` | ZH+EN | `24,297 px (1.00%)` | `20,666 px (0.85%)` | `concept_part4.py` + `translations.json` | 选型决策树节点全称规范化为 `Qwen2.5-Omni-7B / 3-Omni`（对齐 `Ch14`） |
| `fig131` | ZH+EN | `27,067 px (1.19%)` | `5,570 px (0.25%)` | `concept_part4.py` + `translations.json` | 一阶 Ambisonics (FOA) / $SO(3)$ 空间声学与歌声感知标签对齐 `Ch15:428-450,570-591` |
| `fig132` | ZH+EN | `52,560 px (2.28%)` | `52,289 px (2.28%)` | `concept_part4.py:663` + `translations.json` | CALM / VibeVoice 连续潜变量示意对齐 `Ch16:203-211`；右面板 `fig132(b)` 纵轴由 `"潜在方差 / Latent var."` 修正为 `"标准差 \sigma_\phi / Std. \sigma_\phi"` |
| `fig135` | ZH+EN | `9,407 px (0.42%)` | `9,593 px (0.43%)` | `concept_part4.py` + `translations.json` | 潜空间水印与合规流水线标签对齐 `Ch17` |
| `fig136` | ZH+EN | `98,370 px (3.92%)` | `49,643 px (1.99%)` | `concept_part4.py` + `translations.json` | 数字人多时钟唇音同步容差窗标注对齐 `Ch09` |
| `fig143` | ZH+EN | `14,290 px (0.66%)` | `21,945 px (1.03%)` | `concept_part5.py` + `translations.json` | 快速上手学习路线图术语与章节名称同步（对齐 `Ch00`） |
| `fig145` | ZH+EN | `30,817 px (1.44%)` | `25,395 px (1.19%)` | `concept_part5.py:557,621` | 因果一维卷积左填充示意消碰，为 `$y[t_0]$` 增加不透明白底 `bbox` 消除与灰色垂直引导虚线重叠 |
| `fig150` | ZH+EN | `23,083 px (1.09%)` | `15,895 px (0.75%)` | `concept_part5.py` + `translations.json` | 回声消除 (AEC) 环路与 VAP 话轮热力图教学标注对齐 `Ch11/Ch12` |
| `fig151` | ZH+EN | `15,932 px (0.75%)` | `10,227 px (0.48%)` | `concept_part5.py` + `translations.json` | GRPO vs GSPO 在 MoE 路由漂移下的对比标签对齐 `Ch10` |
| `fig157` | ZH+EN | `17,028 px (1.30%)` | `15,557 px (1.21%)` | `make_quant_part2.py` + `translations.json` | 补齐 DPO 时长偏置与 SimPO/KTO 机理仿真限定语（对齐 `Ch10`） |
| `fig158` | ZH+EN | `91,928 px (7.00%)` | `77,914 px (6.00%)` | `make_quant_part2.py:5730-5745` | 对齐 DAPO/SAPO/CISPO 截断门控描述（`Ch10:748-757`）；将 `"DAPO \varepsilon_h +40%..."` 设为 `ha="right", xytext=(1.96,1.52)` 彻底消除中英右边界裁切 |
| `fig160` | ZH+EN | `size 1553x868->1536x868` | `size 1530x864->1518x864` | `make_quant_part2.py` + `translations.json` | 补齐 Bradley-Terry Elo 置信区间与 $\mathrm{FAD}_\infty$ 外推仿真限定语（对齐 `Ch14`） |
| `fig163` | ZH+EN | `45,696 px (3.32%)` | `49,163 px (3.65%)` | `make_quant_part2.py:6399-6412` | 补齐 McAdams $z$ 平面频谱代理示意限定语；将 `fig163(a)` 内嵌子图移至第 III 象限 `[0.16,0.16,0.26,0.21]` 并加白底标题框，彻底消除与 `Im(z)=0` 轴线重叠 |
| `fig167` | ZH+EN | `36,168 px (2.04%)` | `30,464 px (1.73%)` | `concept_part5.py` + `translations.json` | 块扩散 KV 掩码步数缩减比标注对齐，英文语法润色为 `(15.38× fewer!)` |

---

## 2. 误报保留（`KEEP_CLEAN`）与正文耦合延后项（`DEFERRED_TO_PHASE2`）

### 2.1 经一手公式与代码复核确认为误报、保持原状（`KEEP_CLEAN`）
- **`fig164_ch18_wespeaker_drift_reset.png`**：核对 `chapters/18_multilingual-dialect-and-speaker.md:216,282,286,821-854`（`Eqs. 18-8..18-10`）与 `codes/chapters/ch18/` 参考解，`1500` 帧（`30 s @ 50 Hz`）、每步漂移标准差 `\sigma = 0.025`、累积方差 `0.9375`、EMA 锚定系数 `\alpha = 0.15` 对应的稳态方差压缩比 `416.25×` 及重锚定恢复延迟 `514 ms` 全部精确吻合，零改动保留。
- 其余 `110` 个未做视觉修改的图号：经首轮 10 子代理全覆盖核查，其数据点、公式符号与所在章节正文及 `codes/chapters/**/core/*.py` 一致，且通过 `--strict-font-floor --strict-crowding` 零告警检查。

### 2.2 涉及正文公式/散文或门禁契约耦合、按规延后至 Phase 2 同步处理（`DEFERRED_TO_PHASE2`）
1. **`fig85_appc_grpo_gspo_ratio_variance.png`**：图面方差倍数（`249.5×`、`62.5×`）与 `chapters/22_appendix-advanced-math.md:159,179,218-224,1064` 及 `verify_gate3.py` 数值断言强绑定；Phase 1 严禁单改图面导致图文失配，留待 Phase 2 若调整模型假设时图文与门禁同步修订。
2. **`fig73` 与 `fig133`（掩码扩散时间参数 `\tau \to \tau_{\mathrm{mask}}`，架构裁决 `D2`）**：按 `D2` 锁定在 Phase 2 与正文吸收态掩码扩散 / `Flow-GRPO` 公式同步更名，前向 `OT-CFM / LSD` 积分时间 `\tau` 保持不变。
3. **红队独立发现的 3 处 Phase 2 正文微同步交接项（图面已在 Phase 1 达标）**：
   - `chapters/14_evaluation-benchmarks-selection.md:108-109`（及 `chapters_en/14`）：读图导引散文仍写 `SIM-o/SIM-r` 位于 `fig128`“右下第 4 张卡片”，而 `fig128` 实际布局位于“右上第 2 张卡片”（右下第 4 张为端到端交互延迟/TTFA 红线），需在 Phase 2 编辑 `Ch14` 正文时同步方位词。
   - `chapters/08_music-sfx-av-generation.md:597`：正文散文中仍存 1 处错别字 `"扣出"`（`fig115` 图面已修正为 `"抠出"`），Phase 2 正文修订时一并更正。
   - `chapters/14_evaluation-benchmarks-selection.md:598`：正文简写 `Qwen2.5/3-Omni` 与 `fig129` 规范全称 `Qwen2.5-Omni-7B / 3-Omni` 可在 Phase 2 统一。

---

## 3. 四项严格版面审计 ERROR 修复与 10 子代理独立红队发现 → 返工闭环

### 3.1 首轮 `audit_figure_layout.py --strict-font-floor --strict-crowding` 4 项 ERROR 修复
1. **`fig02`（ZH 标注碰撞）**：抬升左面板 `fig02(a)`（`axes[0]`）纵轴至 `ylim(-0.08, 3.08)`，将 `"WOLA 归一化 (H=160)"` 锚定于 `transAxes (0.03, 0.78)`，将 `"仅绘 12 帧..."` 锚定于 `xy=(80.5, 1.22), xytext=(145.0, 1.94), ha="right", va="top"`，实现上下分层零重叠。
2. **`fig53`（ZH 右边界裁切）**：将 `"FP16 非解耦 (≥$0.038/分)\n永难打平标准 API!"` 改为右对齐 `ha="right", xytext=(272.0, 0.186)` 指向 `xy=(175.0, ...)`，完整落于主绘图框内。
3. **`fig158`（ZH 与 EN 共 2 项右边界裁切）**：限制 `axvline(1.20/1.28)` 高度 `ymax=0.47/0.50`，抬升 `ylim(-0.08, 2.66)`，并将 `"DAPO \varepsilon_h +40%..."` 改为 `ha="right", va="center", xytext=(1.96, 1.52), fontsize=8.1`，中英文均留出充足右侧安全边距。

### 3.2 独立 10 子代理红队全覆盖复审（`59` 个变更图号 / `113` 张 PNG + `fig164` / `fig85`）与 7 项视觉/术语返工闭环
启动 10 个只读独立红队子代理（`c_fbf9bae52817f8ba`、`c_b93e818757b62800`、`c_278c8451b7ef0b0b`、`c_a7d5b529a5673106`、`c_83296cce3d68bd98`、`c_4a9cd7e990f70a73`、`c_2763f4af69cd7ed0`、`c_0b1b786d707ec189`、`c_d2d2c042e3517b48`、`c_f4fd3c41b4384a35`），逐一执行相对 `12a9af9` 的脚本 `diff -u`、双语 PNG 视觉 `view_file` 检查及正文/源码核对：
- **真实性审计结论**：全部 `59` 个变更图号 **0 虚构定量数据**；所有机理仿真/受控合成/教学模拟图件均已显式注明口径限定语，所有文献与参考代码数值修改均有一手行号支撑。
- **红队检出的 7 项细微视觉穿线/擦边与术语问题（已 100% 返工重生成并二次核验通过）**：
  1. `fig18(b)` EN：蓝色虚线在 `x=10%` 处穿过单行长文本 `"Strict causal state cache..."` 首词 → 改为双行折行并下调纵轴 `ylim(-85, 12)`、文本锚点 `(49.2, -76.2)`，曲线与文字完全分离。
  2. `fig44(a)` EN：左上图例右缘与右上 `add_better_corner` 徽标水平间距偏紧 → `ylim(1.0, 6.20)` 并将徽标下移至 `(0.975, 0.81)`，形成清晰垂直错层。
  3. `fig66(a)` ZH+EN：右半区 `+1.345 ± 0.091 (无锚点漂移)` 单行过宽逼近 `x=1.56` 分隔虚线 → 改为双行无衬线粗体 `+1.345±0.091\n(无锚点漂移)` / `(no anchor drift)`，两侧留白充裕且不压缩左侧 x 轴标签间距。
  4. `fig72(b)` ZH+EN：`σ_max ≈ 0.172` 标签擦碰紫色 MSE 曲线、`临界下界` 贴近垂线 → 设 `ylim(0.05, 1.46)`、`ax_r.set_ylim(-0.15, 0.80)`、`axvline(..., ymax=0.70)`，为 `临界下界` 增加 `#FDF5F3` 底框并将 `σ_max ≈ 0.172` 移至紫色曲线下方空白区 `(0.23, 0.20)`。
  5. `fig163(a)` ZH+EN：左上内嵌频谱包络子图标题压在 `Im(z)=0` 水平虚线上 → 将内嵌框下移至第 III 象限 `[0.16, 0.16, 0.26, 0.21]` 并为标题添加不透明白底 `bbox`。
  6. `fig132(b)` ZH+EN：纵轴标签原写 `"潜在方差 / Latent var."`，而 `Ch16:211` 明确定义为编码器后验**标准差** `\sigma_\phi` → 修正为 `"标准差 \sigma_\phi"` / `"Std. \sigma_\phi"`。
  7. `fig145` / `fig117` EN / `fig167` EN：为 `fig145` 的 `$y[t_0]$` 添加不透明白底 `bbox` 遮挡背后引导虚线；统一 `fig117` EN 的 `<PAD>` 大写；将 `fig167` EN 润色为 `(15.38× fewer!)`。
- 返工后同步更新 `docs/figure-evidence.md` 中 **39 处** `#L<lineno>` 源码行号锚点，重跑双语静态站 `scripts/build_site.py`（`digest=d27726abfdae`）与 `scripts/build_site_en.py`（`digest=6dd68424c94c`）。

---

## 4. 已通过的审计、图件溯源与站点回归原始结果（Carbon + 监工独立确认）

在返工后最终工作树上实跑通过：
1. **双语严格版面审计（零错误、零警告）**：
   - 命令：`python3 scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding`
   - 输出：`SUMMARY: audited=[zh=169, en=169] errors=0 warnings=0 breakdown=[none]`（`exit_code = 0`；监工已独立复核确认）。
2. **双语图件与 99 份 JSON 报告可移植性及 2,927 项实时 SHA-256 摘要校验**：
   - 命令：`python3 scripts/portable_figure_report_checks.py`
   - 输出：`PORTABLE FIGURE & REPORT CHECKS PASSED: 169/169 ZH PNGs (99 quant + 70 palette-P concept), 169/169 EN PNGs (99 quant + 70 palette-P concept), 99/99 JSON reports (729 numeric schema paths, 54 domain oracles), 2927 live SHA-256 digests verified.`（`exit_code = 0`；监工已独立复核确认）。
3. **图件证据链与修订回归单测**：
   - 命令：`python3 -m unittest discover -s tests -p "test_*fig*.py" -t .`
   - 输出：`Ran 4 tests in 0.358s — OK`。
4. **双语静态站 `site/` & `site_en/` 重建与 Phase 2 站点回归套件**：
   - `build_site.py`（刷新 `site/` 34 份文件，`digest=d27726abfdae`）与 `build_site_en.py`（刷新 `site_en/` 34 份文件，`digest=6dd68424c94c`）；
   - `tests.test_phase2_regressions`：监工独立实跑确认 **`Ran 15 tests in 24.438s — OK`**。

---

## 5. 双语正式 PDF/UA-1 原子发布、全量 73 套单元测试与门禁闭环终态

### 5.1 双卷正式 PDF/UA-1 构建与原子安装终态（Carbon + 监工独立验证通过）
- **构建路线与零妥协契约**：按正式发布参数 `--build-date 2026-12-20`（**无 `--fast`**），加载宿主同源 `STHeiti` / `HelveticaNeue` / `Menlo` `/Type0` 字体（0 康熙部首码点污染），在对齐的 Chromium `156.0.8078.159-1~deb12u1` 中通过 `CHROME_BIN` 封装器传入 `--disable-dev-shm-usage --js-flags="--max-old-space-size=768"`（`scripts/build_pdf*.py` 源码零改动）完成标签打印渲染，并完整执行 `/Formula` + `/ActualText` 注入、无损字形与图像去重压缩、PDF/UA-1 结构树校验（`Marked=True`、`StructTreeRoot`、`/Lang = zh-CN` / `en-US`），在 `publication_lock(Path("dist"))` 保护下通过 `os.replace` 原子安装至宿主机 `dist/omni-lm-tutorial.pdf` 与 `dist/omni-lm-tutorial-en.pdf`。
- **双卷正式 PDF 构建输出原文**：
  - 中文卷：
    - `Tagged 22182/22182 /Formula nodes with /ActualText (layout spaces marked: 234)`
    - `PDF optimized losslessly: 135290.3 KiB -> 40430.0 KiB (-70.1%), 782 glyph forms, 211 images (-11931.8 KiB)`
    - `PDF/UA verified: /Formula=22182, /ActualText=22182, /LBody=4712, /RoleMap=2, XMP=True, min_CTM=0.7500, bookmarks=25/156/451 (632 total), toc_pages_stamped=632, links=4016 internal + 1696 external`
    - `Built omni-lm-tutorial.pdf: 1294 pages, 632 bookmarks, 40430.0 KiB, digest=560849b048f7, date=2026-12-20`
  - 英文卷：
    - `Tagged 21336/21336 /Formula nodes with /ActualText (layout spaces marked: 911)`
    - `PDF optimized losslessly: 131611.6 KiB -> 39153.5 KiB (-70.3%), 786 glyph forms, 209 images (-10437.4 KiB)`
    - `PDF/UA verified: /Formula=21336, /ActualText=21336, /LBody=4734, /RoleMap=2, XMP=True, min_CTM=0.7500, bookmarks=25/156/451 (632 total), toc_pages_stamped=632, links=4022 internal + 1726 external`
    - `Built omni-lm-tutorial-en.pdf: 1350 pages, 632 bookmarks, 39153.5 KiB, digest=e21a8ea8b72b, date=2026-12-20`

### 5.2 双卷正式 PDF/UA-1 身份与 Phase 0 基线同方法版面/留白对比表

| 指标 | 中文卷基线 (`12a9af9`) | 中文卷 Phase 1 正式版 (`dist/omni-lm-tutorial.pdf`) | 英文卷基线 (`12a9af9`) | 英文卷 Phase 1 正式版 (`dist/omni-lm-tutorial-en.pdf`) |
| :--- | :--- | :--- | :--- | :--- |
| 文件体积（`< 50 MiB` 门禁） | `41,369,348 B` (`39.45 MiB`) | **`41,400,320 B` (`40,430.0 KiB` / `39.48 MiB`)** | `40,038,275 B` (`38.18 MiB`) | **`40,093,200 B` (`39,153.5 KiB` / `38.24 MiB`)** |
| 文件 SHA-256 | `960eb3eb461cb284f89c6c9c4d8f6d699e48419e495b01682bf1180a45d7ddf6` | **`c8845a7c494f991398d641c1369cf919d23d2ea5b0dced17d8aaf0252038c6db`** | `82852bc050b9cb4d858980483706d274d299e5a10ab5bc5c0734a061071fd4c1` | **`f1ea2c049790c9e86ebbd30ddcb30ce8d78d8f8ea926580a8e08224da8d48e9b`** |
| 总页数 / 异常空白页 (`p > 5`) | `1,294 / 0` | **`1,294 / 0`（0 页漂移）** | `1,350 / 0` | **`1,350 / 0`（0 页漂移）** |
| `/BuildDate` / `/Lang` / `Marked` | `2026-12-20 / zh-CN / True` | **`2026-12-20 / zh-CN / True` (`StructTree`)** | `2026-12-20 / en-US / True` | **`2026-12-20 / en-US / True` (`StructTree`)** |
| `/SourceDigest` | `d729db9932c4` | **`560849b048f7`（匹配实时 `pdf_source_digest()`）** | `53488d768eda` | **`e21a8ea8b72b`（匹配实时 `pdf_en_source_digest()`）** |
| `/HTMLInputSHA256` | `a10f8cc3579267118377bc18d9f3157c014847f295979d460e167c10c51fac2c` | **`09701df92925c482cc35285e53e553e7e8456a0aa6e25d497266b7f62a6cdace`** | `beea437d21e68654e08860370ae8edf31ff620a5c907889966241e32182870cd` | **`55fc1423e24b31cfb4c5dd95378e13c83d793db6f382e8c93bd28e321789f711`** |
| `/Formula` / `/ActualText` | `22,182 / 22,182` | **`22,182 / 22,182`（`/LBody=4712`, `/RoleMap=2`, `XMP=True`）** | `21,336 / 21,336` | **`21,336 / 21,336`（`/LBody=4734`, `/RoleMap=2`, `XMP=True`）** |
| `min_CTM` / 书签 / TOC 页码压印 | `0.7500 / 632 / 632` | **`0.7500 / 632 (25/156/451) / 632`** | `0.7500 / 632 / 632` | **`0.7500 / 632 (25/156/451) / 632`** |
| 内外部链接 (`internal + external`) | `4,016 + 1,696` | **`4,016 + 1,696`** | `4,022 + 1,726` | **`4,022 + 1,726`** |
| 632 项书签落页一致度 | 基线参照 | **`632 / 632` 完全同页（`diffs=[]`）** | 基线参照 | **`632 / 632` 完全同页（`diffs=[]`）** |
| `pypdfium2` 同口径 `>65%` 留白 (`p > 5`) | `13` 页 | **`13` 页（`+0` 零恶化，逐页完全一致）** | `8` 页 | **`8` 页（`+0` 零恶化，逐页完全一致）** |
| `pypdfium2` 留白 `mean / med / P90 / P99 / max` | `6.97% / 4.30% / 14.78% / 62.06% / 94.35%` | **`6.97% / 4.30% / 14.78% / 62.06% / 94.35%`** | `6.65% / 4.30% / 13.98% / 51.39% / 94.62%` | **`6.65% / 4.30% / 13.98% / 51.39% / 94.62%`** |
| 监工 `fitz` 独立同口径留白核验 | `14` 页集合 / `worst 89.6%` | **`14` 页集合 / `worst 89.6%`（与 Phase 0 一致）** | `8` 页 / `worst 89.7%` | **`8` 页 `(261,317,571,620,752,1065,1182,1350)` / `worst 89.7%`（与 Phase 0 一致）** |

- `pypdfium2` 大留白页逐页列表（与 Phase 0 逐页 0.0% 变化）：
  - 中文卷 13 页：`[(17, 75.5), (35, 71.5), (144, 86.0), (249, 84.1), (490, 82.5), (548, 87.9), (596, 78.5), (788, 78.0), (850, 67.7), (960, 94.4), (1131, 76.6), (1252, 76.1), (1294, 76.1)]`。
  - 英文卷 8 页：`[(261, 68.8), (317, 94.6), (571, 76.3), (620, 75.0), (752, 80.4), (1065, 76.3), (1182, 92.2), (1350, 76.1)]`。

### 5.3 下游闭环核验清单与全量门禁 / 73 套单元测试原始输出
- [x] 原子回传并安装中文正式卷 `dist/omni-lm-tutorial.pdf` 与英文正式卷 `dist/omni-lm-tutorial-en.pdf` 至宿主机 `dist/`，监工独立验证通过；
- [x] 完成同方法 `pypdfium2` 与监工 `fitz` 双卷逐页底部留白及 632 项书签对比（双卷页数、书签落页、大留白页集合均零恶化）；
- [x] 在双卷正式 PDF 落盘后的最终工作树上完整跑通 `quality_check.py`、`quality_check_en.py`、`portable_figure_report_checks.py`、严格版面审计及全量 73 套 `unittest discover`（`763` 项测试，`0` 失败、`0` 错误、`0` 跳过）。

最终工作树实跑原始输出汇总如下：
1. **中文全仓质量门禁（`python3 scripts/quality_check.py`）**：
   - `QUALITY CHECK PASSED: 25 authored chapters, 8 research handbooks, 169 ZH figures & 99 reports, 6 labs, 112 WAVs (162 site players), 338 exercises, 548 equation tags, 251 lockfile repos, site/ & dist/omni-lm-tutorial.pdf verified.`（`exit_code = 0`）
2. **英文全仓质量门禁（`python3 scripts/quality_check_en.py`）**：
   - `ENGLISH QUALITY CHECK PASSED: 84 language-bar docs, 25 EN chapters, 8 EN handbooks, 169 EN figures & 99 reports, 338 exercises, 548 equation tags, 162 site_en players, site_en/ & dist/omni-lm-tutorial-en.pdf verified.`（`exit_code = 0`）
3. **可移植双语图件与 99 份溯源报告门禁（`python3 scripts/portable_figure_report_checks.py`）**：
   - `PORTABLE FIGURE & REPORT CHECKS PASSED: 169/169 ZH PNGs (99 quant + 70 palette-P concept), 169/169 EN PNGs (99 quant + 70 palette-P concept), 99/99 JSON reports (729 numeric schema paths, 54 domain oracles), 2927 live SHA-256 digests verified.`（`exit_code = 0`）
4. **双语严格版面审计（`python3 scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding`）**：
   - `SUMMARY: audited=[zh=169, en=169] errors=0 warnings=0 breakdown=[none]`（`exit_code = 0`）
5. **全量 73 套单元测试（`python3 -m unittest discover -s tests -p "test_*.py" -t .`）**：
   - 完整单次覆盖全部 `73` 套测试（含 `tests.test_phase5_pdf_regressions` 双卷 PDF/UA-1 与新鲜度回归，及 `make_figures_en.py` dry-run 零 CJK 校验 `Generated 0 English figures into figures_en/ with ZERO CJK/fullwidth characters.`）：
   - **`Ran 763 tests in 1272.286s — OK`**（`exit_code = 0`，`0 failures`、`0 errors`、`0 skipped`；分步前置实跑非 PDF5 的 72 套亦为 `Ran 740 tests in 171.524s — OK`）。

### 5.4 最终工作区 Git Diff 汇总与目录洁净证据
- **`git diff --shortstat`**：
  - **`518 files changed, 1068 insertions(+), 941 deletions(-)`**（另加 `1` 个未追踪 Phase 1 验收报告 `reports/carbon_beginner_phase1_log.md`；未执行 `git add` / `git commit` / `git push` / `git branch`）。
- **518 个已追踪变更文件目录分布**：
  - `scripts/`（`8` 个）：`make_quant_part1.py`、`make_quant_part2.py`、`concept_part1.py`、`concept_part2.py`、`concept_part3.py`、`concept_part4.py`、`concept_part5.py`、`figure_en_translations.json`
  - `docs/`（`1` 个）：`docs/figure-evidence.md`（同步 39 处源码行号锚点）
  - `reports/`（`2` 个）：`reports/quant_part1_data.json`、`reports/quant_part2_data.json`
  - `codes/`（`99` 个）：`codes/chapters/**/reports/figure*.json`（仅定量图溯源 JSON，**`codes/chapters/**/core/*.py` 与 `research*.md` 均为 0 改动**）
  - `figures/`（`169` 个）与 `figures_en/`（`169` 个）：合计 `338` 张双语 PNG（`convert("RGB")` 实测 **`113` 张真实像素变化 = `56 ZH + 57 EN` / `59` 个唯一图号，`225` 张仅元数据/溯源刷新**）
  - `site/`（`34` 个）与 `site_en/`（`34` 个）：正规重建刷新的双语静态站点 HTML 与 `search_index.js`
  - `dist/`（`2` 个）：`dist/omni-lm-tutorial.pdf`、`dist/omni-lm-tutorial-en.pdf`
- **禁区零改动与目录洁净实证**：
  - `git diff --name-only -- chapters/ chapters_en/ 'codes/chapters/**/research*.md' 'codes/chapters/**/core/*.py' 'site/assets/audio/*.wav' 'site_en/assets/audio/*.wav' reports/carbon_beginner_execution_log.md` → **0 行（零改动）**；
  - `dist/` 目录实测清单：`['.publication.lock', 'omni-lm-tutorial-en.pdf', 'omni-lm-tutorial.pdf']`（零 `combined*.html` 或 `.print-*` 临时残留）；
  - 宿主机 `$GEMINI_WORKSPACE_DIR` 与云端临时构建目录均已清空（`[]`），工作树处于可直接供监工验收提交的洁净全绿终态。
