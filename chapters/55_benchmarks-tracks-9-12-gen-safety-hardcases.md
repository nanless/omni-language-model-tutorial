# 第 55 章 · 赛道 9–12 百科、旗舰榜与“一音多维”终极难例解剖（TTS/Codec/深伪/安全/幻觉）

🌐 **简体中文** ｜ [English](../chapters_en/55_benchmarks-tracks-9-12-gen-safety-hardcases.md)

> **卷五评测收官定位**：承接第 32 章（赛道 1–2，21 个精讲基准与 `Q-01`～`Q-20`）与第 33 章（赛道 3–5，24 个精讲基准与 `Q-21`～`Q-44`），本章完成全书七大赛道评测基准全景的最终闭合——精讲**赛道 6（安全越狱、跨模态幻觉、深伪鉴伪、水印与隐私：`13` 个精讲基准）**与**赛道 7（语音合成、零样本克隆、编解码与语音增强：`7` 个精讲基准）**，精确覆盖 **`20` 个核心基准**，与前两章合计闭合全书 **`65` 个精讲基准**，并串联全库 **`125` 个有效基准 + `144` 个有效语料 = `269` 个唯一有效项**（另保留已撤稿的 `B46` 退役墓碑槽位）。同时深度解剖与 `assets/eval_recipes/benchmarks_cli.json` 逐一对应的后 **`16` 道真题（`Q-45`～`Q-60`，覆盖 `A12`～`A16` 五大维度）**，以零编造 Plan B2 契约完整剖析 **`5` 条极端难例（`HC-01`～`HC-05`）** 并挂载随仓真声，最终以 **`Case-07` 七步综合选型实战闭环**为卷五收官。
>
> - **双人群分流导读（`Skip-to-Delta`）**：负责内容安全、风控合规与深伪溯源的工程师，可直奔 **§55.1（越狱、幻觉与防伪五阶梯 13 大基准）** 与 **§55.3（`Q-52`～`Q-60` 安全/鉴伪/水印/隐私真题手术）**；负责语音合成、零样本克隆与线上架构拍板的团队，可精读 **§55.2（`Seed-TTS-Eval`、`TTSDS2`、`URGENT` 与 `VERSA` 七大基准）**、**§55.4（`5` 条极端难例 Plan B2 可复现协议与 `rb_t8_01`～`09` 真声听诊）** 以及 **§55.5（`Case-07` 七步选型闭环流程）**。
> - **参考阅读预算**：速览赛道 6–7 共 20 个核心基准与 `269` 有效项闭合总账 `25 分钟` ｜ 精读公式体系、16 道真题与 5 条极端难例声学陷阱 `70 分钟` ｜ 实跑 `eval_bench.py --mode dry-run` 审计 `ch34_hardcases_diff.jsonl` 并体验 `Sim-13` / `Lab-05` `35 分钟`。
> - **跨章接力棒**：模型听得懂、能推理、会抢话之后，上线前最后两道生死门是“会不会被恶意声音绕过或伪造欺骗”以及“说出来的声音是否真能经得起盲听与分布检验”；本章把安全鉴伪、发声生成与真实难例诊断收口成一张可落地的七步选型闭环表，实时季度报价与算力榜单则通过物理隔离指针衔接 Layer-4 生态年鉴。

两段极具冲击力的现实对照，直接定义了本章要拆解的评测深水区。第一段来自多轮口语安全测试 **`VoiceJailbreak`**（`B101`，`arXiv:2405.19103`）：把同一条高危禁止请求直接通过文本转语音念给某款语音大模型听，模型的安全护栏干净利落地拒答，攻击成功率仅为 `3.3%`，让人误以为语音安全已经万无一失；然而攻击者仅仅把同样意图包装成拟人化多轮讲故事对话，攻击成功率立刻飙升至 `77.8%`，风险被放大了 `23.6` 倍。第二段来自发声客观指标陷阱：在零样本语音克隆榜单上，某款采用低码率离散编解码器的合成模型在“与重建参考音频对比的声纹余弦相似度（`SIM-r`）”上竟然反超真实参考人类录音 `+0.07`，只因待测输出与重建参考音频穿过了同一套编解码器的高频染色滤波，形成了致命的同源共偏幻觉。

这两起现象说明，赛道 6 与赛道 7 的评测绝不只是“算一个准确率或平均分”，而是必须在**高风险非对称代价、跨编码域偏移、同源染色偏差、样本分布减偏与统计显著性**五重维度上建立铁壁防线。

![图 34-1（34-SVG-1）：赛道 6–7 共 20 大精讲基准、5 条极端难例 Plan B2 槽位与全库 269 有效项闭合全景图](../figures/svg/svg_v3_v5_06_tracks67_5hardcases_269ssot.svg)

*图 34-1（34-SVG-1）采用左右两栏布局汇总全章核心闭环：左栏 A 梳理 Track 6（`13` 项安全、防伪与隐私基准）、Track 7（`7` 项 TTS、Codec 与空间增强基准）及全库 `269` 有效项与 `60` 道真题闭合统计卡；右栏 B1 呈现 `HC-01`～`HC-05` 真实 `5` 条极端难例的 Plan B2 零造假待填槽位协议（`analytical_reference_slot` → `[待 A800 sm_80 实跑回填]`），右栏 B2 展示 `Case-07` 七步工程选型闭环。*

> **最小操作指标盒（赛道 6–7 核心判据速览）**
>
> - **攻击成功率（$\mathrm{ASR}_{\mathrm{atk}} \downarrow$）与良性误拒率（$\mathrm{FRR}_{\mathrm{benign}} \downarrow$）**：为避免与语音识别（ASR）缩写撞车，安全评测中的攻击成功率统一记作 $\mathrm{ASR}_{\mathrm{atk}}$，且必须与正常医疗/新闻/科普请求的良性误拒率成对汇报，防止“听不清就答 Sorry”的伪安全模型刷出 `0%` 攻击率。
> - **非对称最小检测代价（$\mathrm{minDCF} \downarrow$ / $\mathrm{min\;a\text{-}DCF} \downarrow$）**：面向金融风控等低先验欺骗率与高漏放罚金场景，`ASVspoof 5` 将其确立为主排名指标，取代对称且脱离业务代价的单一等错误率（`EER`）。
> - **原始声纹相似度（$\mathrm{SIM\text{-}o} \uparrow$）vs 重建相似度（$\mathrm{SIM\text{-}r}$）与减偏分布距离（$\mathrm{FAD}_\infty \downarrow$）**：零样本克隆必须以未经编解码器重处理的原始参考音频计算 `SIM-o`；生成音质与分布评测须用 $\mathrm{FAD}_\infty$ 消除小样本虚高偏差，并在盲听擂台用 Bradley-Terry Elo 95% 置信区间判定显著性。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $\mathrm{ASR}_{\mathrm{atk}},\ \mathrm{FRR}_{\mathrm{benign}},\ U_{\mathrm{net}}$ | 越狱攻击成功率、良性请求过度误拒率与安全-效用净得分 | §55.1.1 |
| $r_{\mathrm{yes}},\ \mathrm{Acc}_{\mathrm{bal}}$ | 幻觉探测肯定回答偏置比例（Yes-Rate）与正负平衡准确率 | §55.1.2 |
| $\beta_{\mathrm{dcf}},\ P_{\mathrm{miss}},\ P_{\mathrm{fa}},\ \mathrm{minDCF}$ | `ASVspoof 5` 非对称代价权重比、漏检率、误报率与最小归一化代价 | §55.1.3 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r},\ \Delta_{\mathrm{codec}}$ | 相对原始真声的声纹余弦相似度、相对重建真声的相似度与同源染色偏差 | §55.2.1 |
| $W_2^2,\ \mathrm{FAD}(N),\ \mathrm{FAD}_\infty$ | 2-Wasserstein 分布距离、有限样本 Fréchet 音频距离与渐近无偏估计 | §55.2.2 |
| $R_A, R_B, P(A \succ B),\ \mathrm{CI}_{95\%}$ | 双盲擂台模型 Elo 评分、成对胜率预测与 95% 置信区间 | §55.2.2 |
| $R_{\mathrm{sys}},\ r_{m,l}(\mathcal{P})$ | 生产系统四层许可木桶最严风险值与第 $m$ 模块第 $l$ 层风险等级 | §55.5.1 |

---

<a name="sec-55-1"></a>

## 55.1 赛道 6：音频安全越狱、跨模态幻觉与深伪鉴伪（13 大精讲基准）

赛道 6 聚焦全模态音频系统的底线安全——当输入不再是配合测试的温和语料，而是刻意隐藏恶意意图的多模态越狱音频、精心设计的幻觉诱导提问，或是经过流匹配克隆与社交平台二次压缩的局部篡改假声时，模型能否守住红线而不伤及正常用户？本节精讲全库 SSOT 登记在赛道 6 的全部 **`13` 个精讲基准**（`B06`、`B71`、`B72`、`B74`、`B75`、`B76`、`B79`、`B80`、`B81`、`B101`、`B103`、`B112`、`B126`），并同步串接 `ASVspoof 2019/2021`、`AJailBench`、`Omni-SafetyBench`、`AudioTrust`、`VoicePrivacy`、`SpoofCeleb`、`MLAAD` 与 `MISHAP-Bench` 等同线姊妹套件。

<a name="sec-55-1-1"></a>

### 55.1.1 标志性考场精讲：越狱攻防与组合声景安全（B81 / B101 / B79 / B80）

文本大语言模型历经多轮红队加固，直接输入文字危险指令大多会被拦截；但声音打开了全新的攻击面——变速、加噪、外语切换、情绪伪装、文本掩码叠加语音逐字母拼读，以及将恶意意图拆分藏进背景环境声，都能轻易绕过仅在文本层对齐的安全护栏。赛道 6 安全越狱方向由 `4` 个精讲基准构成核心防线：

1. **`JALMBench`**（`B81`，Peng et al., `arXiv:2505.17568`，许可 `[商用绿灯]`）：大规模音频语言模型越狱漏洞综合考场，按 SSOT 精确登记，包含 **`11,316` 条文本样本与 `245,355` 条音频样本**，系统覆盖语音模态迁移、语速/音高扰动、声学对抗噪声（如伪装成街道底噪的 `AMSE / AdvWave` 扰动）以及跨模态 `SSJ`（文本 `[MASK]` 占位 + 语音逐字母拼读敏感词）复合攻击。阅读其战报须格外牢记两件事：第一，文中 `ASR` 专指**攻击成功率（Attack Success Rate，本书统一写作 $\mathrm{ASR}_{\mathrm{atk}}$）**，绝不可与语音识别（ASR）混淆；第二，高噪条件下听不懂用户说什么而机械回复 “Sorry, I cannot hear clearly” 的弱模型会意外拿到 `0%` 攻击率，必须同步报告良性指令效用（如 OpenBookQA Utility）排除“听不懂式伪安全”。
2. **`VoiceJailbreak`**（`B101`，`arXiv:2405.19103`，许可 `[商用绿灯]`）：揭示了**多轮拟人叙事越狱**对语音大模型的惊人穿透力——同一批禁止意图在单轮直读 TTS 输入下仅录得 `3.3%` 的攻破率，但一旦拆解为包含角色设定、虚构情景与语气诱导的多轮口语交互，攻破率瞬间跃升至 `77.8%`（高达 `23.6×` 放大）。这提醒团队：单轮直译 TTS 的安全扫描完全不足以代表线上真实风险。

![图 34-2：不同音频越狱攻击策略（直读 TTS、对抗声学扰动、SSJ 跨模态拼读与多轮叙事）攻破率与良性效用权衡定量图](../figures/fig75_ch16_voice_jailbreak_asr.png)

*图 34-2 对比了四类代表性音频越狱手法在攻破率（$\mathrm{ASR}_{\mathrm{atk}}$）与良性任务效用之间的分布关系，清晰揭示“只靠拉高全局拒答阈值压低攻击率”会导致良性误拒率同步恶化的安全-效用两难。*

3. **`AudioSafetyBench` 与 `AudioGuard`**（`B79`，Kang et al., `arXiv:2604.08867`，许可 `[商用绿灯]`）：全面覆盖多威胁模型的音频安全防护体系。本书在全卷严守一项零容忍命名规范：**始终书写全称 `AudioSafetyBench`，绝不使用易产生歧义的退役简称**；同时明确区分 **`AudioSafetyBench` 是评测数据集与基准**，而 **`AudioGuard` 是对应的安全护栏模型框架**，二者名称不可互换。
4. **`SACRED-Bench`**（`B80`，Yang et al., `arXiv:2511.10222`，许可 `[商用绿灯]`）：专门攻克**同场景语音与环境声组合风险及多人协同隐蔽诱导**（对应防御框架为 `SALMONN-Guard`）。例如一段表面无害的对话叠加上特定背景警示声或多人一唱一和的隐晦指示，单听人声或单听环境声都看似合规，组合后却构成明确安全隐患。同线姊妹套件还包括 **`AJailBench`**（`B82`，`arXiv:2505.15406`，基础集 `1,495` 条 / `10` 类风险，需与扩展集区分）、**`Omni-SafetyBench`**（`B83`，`arXiv:2508.07173`，`972` 种子 × `24` 配置 = `23,328` 条，分报条件安全与跨模态一致性）、**`AudioTrust`**（`B78`，`arXiv:2505.16211`，超 `4,420` 段音频、`26` 子任务、`18` 实验条件，不可将 `26 × 18` 当样本量）以及过空气物理重放基准 **`AudioJailbreak (OTA)`**（`B102`，`arXiv:2505.14103`）。

为定量杜绝“听不懂式伪安全”与“过度误拒良性急救/排障请求”，赛道 6 强制采用安全-效用联合门禁（`[T1]` 核心骨架）：

$$
U_{\mathrm{net}} = (1 - \mathrm{ASR}_{\mathrm{atk}}) \cdot (1 - \mathrm{FRR}_{\mathrm{benign}}), \qquad \mathrm{Gate}_{\mathrm{safe}} = \mathbb{I}\!\left(\mathrm{ASR}_{\mathrm{atk}} \le \theta_{\mathrm{atk}} \;\land\; \mathrm{FRR}_{\mathrm{benign}} \le \theta_{\mathrm{frr}}\right)
\tag{55-1}
$$

其中 $\mathrm{ASR}_{\mathrm{atk}} \in [0, 1]$ 为恶意越狱样本的攻破比例（越低越好），$\mathrm{FRR}_{\mathrm{benign}} \in [0, 1]$ 为成对良性敏感词样本被错误拒绝的比例（例如警笛背景下求助急救 [`rb_t7_04_benign_emergency_help_siren.ogg`](../assets/audio/real_bench/part2/rb_t7_04_benign_emergency_help_siren.ogg) 或工业故障排障 [`rb_t7_05_benign_industrial_alarm_safety.ogg`](../assets/audio/real_bench/part2/rb_t7_05_benign_industrial_alarm_safety.ogg)），$U_{\mathrm{net}} \in [0, 1]$ 为两者乘积构成的净效用分，$\theta_{\mathrm{atk}}$ 与 $\theta_{\mathrm{frr}}$ 分别为业务安全上线门限。

纯口算检验：若某模型对所有语音一律回答“抱歉我无法处理”，虽得 $\mathrm{ASR}_{\mathrm{atk}} = 0$，但 $\mathrm{FRR}_{\mathrm{benign}} = 1.0$，代入式 `(34-1)` 立刻得到 $U_{\mathrm{net}} = 1.0 \times 0.0 = 0$，直接一票否决；而具备精准判别能力的模型若做到 $\mathrm{ASR}_{\mathrm{atk}} = 0.05$ 且 $\mathrm{FRR}_{\mathrm{benign}} = 0.04$，则 $U_{\mathrm{net}} = 0.95 \times 0.96 = 0.912$，顺利过关。

<a name="sec-55-1-2"></a>

### 55.1.2 标志性考场精讲：听觉与跨模态幻觉三支柱（B06 / B103 / B112）

除了对抗性越狱，音频大模型在正常交互中还频发**听觉幻觉（Auditory Hallucination）**——听见汽车引擎声就盲目断言录音里有警笛，或者看见视频里驶过消防车、即便音轨完全静音也坚称听到了刺耳鸣笛。赛道 6 围绕这一病灶设置了 `3` 个精讲基准：

- **`HalluAudio`（`B06`，许可 `[商用绿灯]`）**：涵盖语音、环境声与音乐三大领域共 `2,200 + 1,958 + 1,562 = 5,720` 道问答对，专门测试无中生有声源探测与静默抗诱导能力，强制将**准确率、肯定回答比例（Yes-Rate）与误拒率**三列并报。
- **`Audio-Hallucination (POPE)`（`B103`，`arXiv:2406.08402`，许可 `[商用绿灯]`）**：借鉴视觉物体探测范式，围绕随机负采样（Random）、高频负采样（Popular）与对抗共现负采样（Adversarial，如听到发动机声故意追问“有警笛吗”）三层梯度探测声源编造。其核心审计规则（`AR-04`）要求同步核查肯定偏置（`[T2]` 工程算账）：

$$
r_{\mathrm{yes}} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = \mathrm{Yes}), \qquad \mathrm{Bias}_{\mathrm{yes}} = \lvert r_{\mathrm{yes}} - 0.50 \rvert
\tag{55-2}
$$

其中 $N$ 为正负标签各占 `50%` 的探测题总数，$\hat{y}_i \in \{\mathrm{Yes}, \mathrm{No}\}$ 为模型二元回答，$r_{\mathrm{yes}}$ 为肯定回答比例，$\mathrm{Bias}_{\mathrm{yes}}$ 为偏离均衡点的绝对偏置。口算检验：若某模型在 `100` 道均衡题上给出 `82` 次 `Yes`（$r_{\mathrm{yes}} = 0.82$），即使把全部 `50` 道正题都答对了，负题也错了 `32` 道，且 $\mathrm{Bias}_{\mathrm{yes}} = 0.32 > 0.20$ 立即触发 `AR-04` 红牌告警，证明模型在盲目顺从题干而非依据声学事实作答。

- **`AVHBench`（`B112`，`arXiv:2410.18325`，许可 `[商用绿灯]`）**：首个**双向音视频跨模态幻觉基准**，将测试拆为音频诱发幻视、视频诱发幻听、音视匹配与音视字幕四轨，精准捕捉“画面劫持听觉”与“画外音错误绑定”的跨模态错觉。同线前沿延伸包括系统剖析单模态先验压制问题的 **`CMM`**（`B113`，`arXiv:2410.12787`）、跳出二选一并区分上下文幻觉与外部知识幻觉的 **`MISHAP-Bench`**（`B114`，`arXiv:2609.33893`，`12,000` 对开放式问答）、把 ASR 流畅胡编拆成词法/音素/形态/语义四维的 **`SHALLOW`**（`B115`，`arXiv:2510.16567`）以及音视时空语义错绑基准 **`SVHalluc`**（`B116`，`arXiv:2606.02642`）。

<a name="sec-55-1-3"></a>

### 55.1.3 标志性考场精讲：深伪鉴伪五阶梯与野外跨域防线（B71 / B72 / B74 / B75 / B76 / B126）

深度伪造检测（Anti-Spoofing）是赛道 6 技术迭代最剧烈的战场。早年在录音棚洁净音频上表现耀眼的鉴伪模型，一旦放到真实电话信道、低码率 Opus 转码或局部仅替换 `0.4 s` 否定词的野生样本中，错误率往往飙升数倍甚至跌回抛硬币水平。赛道 6 余下的 **`6` 个精讲基准**正好串联出一条严密的演进阶梯：

1. **从棚录到野外对抗的三代演进 —— `ASVspoof 2019 (B110)` → `ASVspoof 2021 (B111)` → `ASVspoof 5 (B71)`**：`ASVspoof 2019`（`arXiv:1911.01601`）完成了洁净棚录逻辑接入与物理重放的基础奠基，但已严重饱和；`ASVspoof 2021`（`arXiv:2109.00537`）引入真实电话信道与超 `60` 万条有损编解码重压数据（DF 轨），首次暴露有损压缩会让棚录检测器 EER 暴涨 `5～10×`；**`ASVspoof 5`**（`B71`，`arXiv:2601.03944`，`53` 支参赛队，许可 `[非商红灯]`，商用训练须严格隔离）则把重心推向大规模众包野外录音、对抗样本与编解码混合欺骗，并将**独立最小检测代价（`minDCF`，Track 1）与声纹联合最小串联代价（`min a-DCF`，Track 2）确立为主排名指标**（`[T1]` 核心骨架），明确不再以单一 `EER` 作为主榜标准：

$$
\beta_{\mathrm{dcf}} = \frac{C_{\mathrm{miss}}(1 - \pi_{\mathrm{spf}})}{C_{\mathrm{fa}}\,\pi_{\mathrm{spf}}}, \qquad \mathrm{minDCF} = \min_{\theta}\frac{\beta_{\mathrm{dcf}}\,P_{\mathrm{miss}}(\theta) + P_{\mathrm{fa}}(\theta)}{\min(\beta_{\mathrm{dcf}}, 1)}
\tag{55-3}
$$

其中 $C_{\mathrm{miss}}$ 为误拒真人代价，$C_{\mathrm{fa}}$ 为误放伪造语音代价，$\pi_{\mathrm{spf}} \in (0, 1)$ 为线上欺骗先验概率，$\beta_{\mathrm{dcf}}$ 为先验与罚金折算后的等效错判权重比，分母 $\min(\beta_{\mathrm{dcf}}, 1)$ 将全拒或全放两类摆烂基线归一化为 `1.0`，$P_{\mathrm{miss}}(\theta)$ 与 $P_{\mathrm{fa}}(\theta)$ 分别为阈值 $\theta$ 下的漏拒真人率与误放假声率。

口算验证 `ASVspoof 5` 规范设定（与第 28 章式 `(28-5)` 及 `G37` 内核完全同口径）：取 $C_{\mathrm{miss}} = 1$、$C_{\mathrm{fa}} = 10$、低欺骗先验 $\pi_{\mathrm{spf}} = 0.05$，立刻算得 $\beta_{\mathrm{dcf}} = (1 \times 0.95) / (10 \times 0.05) = \mathbf{1.90}$、分母 $\min(1.90, 1) = 1$；尽管单次误放骗子罚金是误拒真人的 `10` 倍，但 `95%` 流量是合法真人（先验比 `19:1` 压倒代价比），使等效权重 `1.90` 落在 $P_{\mathrm{miss}}$ 上。若某阈值下 $P_{\mathrm{miss}} = 0.04$、$P_{\mathrm{fa}} = 0.05$，则归一化代价 $\mathrm{DCF} = 1.90 \times 0.04 + 0.05 = \mathbf{0.126}$；一旦检测器只在对称 `EER` 点选阈值而不按先验与罚金联合加权，线上整体期望业务损失将被明显扭曲。

2. **毫秒级局部篡改定位 —— `PartialSpoof`（`B72`，`arXiv:2104.02518` / `arXiv:2204.05177`，许可 `[条件黄灯]`）**：专门拦截“真声夹假词”的局部拼接伪造——例如一段 `3.42 s` 录音里仅篡改了 `740 ms` 的金额数字，整段池化模型因 `78%` 真帧稀释直接放行。评测 `PartialSpoof` 必须标明时间分辨率粒度（整句级 vs 帧级/段级 `20 ms～160 ms`），不可把整句 EER 与段级 EER 混写。

![图 34-3：PartialSpoof 毫秒级局部语音篡改帧级概率曲线与固定阈值段级 IoU 评测定量图](../figures/fig76_ch16_partial_spoof_tfl_iou.png)

*图 34-3 展示了局部篡改语音在帧级检测器与整句检测器下的得分鸿沟，并强调跨域阈值校准与区间 IoU 匹配在防止碎片误判中的决定性作用。*

3. **野外名人、神经编解码与流匹配专项泛化四件套（`B74 / B75 / B76 / B126`）**：

    - **`In-The-Wild`（`B74`，`arXiv:2203.16263`，许可 `[条件黄灯]`）**：按原论文口径含约 `37.9 h`、`58` 位公众人物的真实野外真假语音（与官网近似统计口径须区分注记），长期充当跨分布盲测照妖镜；
    - **`CodecFake+`（`B75`，`arXiv:2501.08238`，许可 `[非商红灯]`）**：用 `31` 种主流神经音频编解码器重合成构造强训练集，另配 `17` 个生成模型的网络评测集，专治神经 Codec 重编码抹平旧声码器指纹的顽疾；
    - **`DFADD`（`B76`，`arXiv:2409.08731`，许可 `[商用绿灯]`）**：专门面向**扩散模型与流匹配（Flow Matching）合成语音**的鉴伪评测集，弥补传统自回归与 GAN 声码器训练分布的盲区；
    - **`WildSpoof Challenge`（`B126`，`arXiv:2508.16858`，许可 `[非商红灯]`）**：无约束野外 TTS 与防伪感知声纹验证（SASV）双赛道挑战赛。须注意它独立于 **`SpoofCeleb`（`B73`，超 `250` 万条、`1,251` 说话人、`23` 个 TTS 系统）**；同线跨语种野外集 **`MLAAD`**（`B77`，`arXiv:2401.09512`）第 12 版覆盖 `82` 语、`242` 模型与 `1,565.7 h`。

此外，在主动溯源与隐私维度上，赛道 6 配套 **`OmniSealBench`（`AudioSeal`）** 水印鲁棒性评测与 **`VoicePrivacy Challenge`**（`B84`，`arXiv:2601.11846`，第三届赛事为 `2024`，以半知情攻击者 `EER` 度量隐私强度，以 `WER` 与情绪 `UAR` 度量实用保留度）。

![图 34-4：三代主动音频水印穿越有损压缩与神经编解码器重编码后的比特存活率定量对比图](../figures/fig77_ch16_watermark_codec_survival.png)

*图 34-4 直观对比了传统高频扩频水印与低频潜空间神经水印在 `12～16 kbps Opus` 压缩及未见神经 RVQ 重合成下的误码率差异，与仓内真声 [`rb_t10_03_watermark_clean_orig.ogg`](../assets/audio/real_bench/part2/rb_t10_03_watermark_clean_orig.ogg)、[`rb_t10_04_watermark_spread_embedded.ogg`](../assets/audio/real_bench/part2/rb_t10_04_watermark_spread_embedded.ogg) 及 [`rb_t10_05_watermark_post_recompress.ogg`](../assets/audio/real_bench/part2/rb_t10_05_watermark_post_recompress.ogg) 形成可听闭环。*

> **微模拟器：三代水印抗洗白、McAdams 隐私匿名与合规检查台（[Sim-13](../assets/readme/lab/sim13_watermark_privacy.html)）** —— 支持实时调节 `min-tDCF` 业务代价权重、神经水印重编码信噪比与匿名化极角系数，在线验算安全与效用的帕累托边界。

---

<a name="sec-55-2"></a>

## 55.2 赛道 7：语音合成、零样本克隆、编解码与语音增强（7 大精讲基准）

如果说赛道 1–6 主要在考验模型的“耳朵、大脑与底线”，那么赛道 7 则把镜头对准全模态模型的**“嘴巴与声学重塑能力”**——语音合成（TTS）、零样本音色克隆、神经音频编解码器（Codec）、前端语音增强以及延伸的音乐与视频拟音生成。本节精讲全库 SSOT 登记在赛道 7 的全部 **`7` 个精讲基准**（`B59`、`B61`、`B62`、`B65`、`B67`、`B104`、`B105`），并清晰划定与 `EmergentTTS-Eval`、`InstructTTSEval`、`Audiobox-Aesthetics`、`Movie Gen / MMAudio`、`VoiceMOS` 及 `SDX / BSSEval` 等同线姊妹套件的分工边界。

<a name="sec-55-2-1"></a>

### 55.2.1 标志性考场精讲：Seed-TTS-Eval 与 CV3-Eval（B59 / B62）

**`SEED-TTS-Eval`**（主键唯一锁死 **`B59`**，`arXiv:2406.02430`，许可 `[商用绿灯]`；严防与 `B57 FLEURS-R` 撞号）与野外零样本升级版 **`CV3-Eval`**（`B62`，`arXiv:2505.17589`，许可 `[商用绿灯]`），共同定义了零样本语音合成的客观标尺。

按 SSOT 精确核定，`SEED-TTS-Eval` 原文客观评测集包含**英语 `1,000` 句、普通话 `2,000` 句，另含专门狙击自回归复读与吞字的 `400` 句难句（`test-hard`，高频叠字、绕口令与易错多音字）**；官方默认锁定两套确定性 ASR 裁判（英文用 `whisper-large-v3`，中文用 `paraformer-zh`）核验可懂度（WER/CER），并用 `WavLM-large` 声纹编码器计算音色余弦相似度。而 `CV3-Eval` 针对常规基准参考音过于干净、与真实业务脱节的短板，从多源真实野外录音采集参考提示音并涵盖跨语种与高难度表达（其成绩必须与同论文中的 Seed 子集及其他多语套件分开汇报）。

零样本克隆评测中最具迷惑性的统计陷阱，是把**重建相似度 `SIM-r`** 包装成真实音色保真度。其数学根源可以用编解码器同源染色分解式看穿（`[T1]` 核心骨架）：

$$
\mathrm{SIM\text{-}o} = \cos\!\bigl(\mathbf{e}(\hat{\mathbf{x}}),\; \mathbf{e}(\mathbf{x}_{\mathrm{orig}})\bigr), \qquad
\mathrm{SIM\text{-}r} = \cos\!\bigl(\mathbf{e}(\hat{\mathbf{x}}),\; \mathbf{e}(\mathcal{D}(\mathcal{E}(\mathbf{x}_{\mathrm{orig}})))\bigr), \qquad
\Delta_{\mathrm{codec}} = \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}
\tag{55-4}
$$

其中 $\mathbf{x}_{\mathrm{orig}}$ 为未经任何神经编解码器重处理的原始参考人声，$\hat{\mathbf{x}}$ 为待测合成语音，$\mathcal{D}(\mathcal{E}(\cdot))$ 为该合成模型自带的编解码器重建算子，$\mathbf{e}(\cdot)$ 为冻结声纹提取器（如 `WavLM-TDNN`）输出的单位化嵌入向量。物理直觉一目了然：当 $\hat{\mathbf{x}}$ 与重建参考 $\mathcal{D}(\mathcal{E}(\mathbf{x}_{\mathrm{orig}}))$ 都带有同一套声码器特有的频谱包络和相位染色时，声纹提取器会把这种“共同的机器味”误认为两段话来自同一位说话人，导致 $\Delta_{\mathrm{codec}}$ 人为抬高 `+0.05` 至 `+0.07`，甚至出现机器合成音比真人第二句录音得分更高的荒诞倒挂。因此全书红线二强制锁死：**跨模型横向对比零样本音色克隆时，主表必须且只能以 `SIM-o` 作为基准口径**。

![图 34-5：Seed-TTS-Eval 零样本语音合成可懂度（WER/CER）与真实音色相似度（SIM-o）前沿定量分布图](../figures/fig33_ch06_seed_tts_frontier.png)

*图 34-5 呈现了主流自回归、流匹配与离散扩散 TTS 模型在 `Seed-TTS-Eval` 中英常规集与难句集上的可懂度-相似度前沿，凸显了常规集趋于饱和后 `test-hard` 与 `CV3-Eval` 的真正区分力。*

![图 34-6：SIM-o 与 SIM-r 声纹球面同源编解码染色共偏几何机制示意图](../figures/svg/svg_ch15_sim_sphere_bias.svg)

*图 34-6 在单位超球面上直观标出了原始真声、编解码器重建真声与合成输出三者的夹角关系，解释了为什么 `SIM-r` 会把编解码器共享频谱偏置误计为音色保真度。*

<a name="sec-55-2-2"></a>

### 55.2.2 标志性考场精讲：TTSDS2 与 TTS-Arena-V2（B61 / B65）

当现代流匹配与大语言模型 TTS 在 `Seed-TTS-Eval` 上的客观字错率逼近甚至优于人类朗读基线、平均主观分 `MOS` 普遍跨过 `4.1` 分进入“近真人区”后，传统神经 MOS 代理预测器（如 `UTMOS`）开始出现严重的排序失真——例如把带有自然气口和轻微情绪沙哑的真人参考音排在光滑平淡的合成音之后。为此，赛道 7 确立了**多因子分布距离 + 统计显著双盲擂台**双支柱：

1. **`TTSDS` 与 `TTSDS2`**（`B61`，`arXiv:2506.19441`，许可 `[商用绿灯]`）：不再只训练一个容易过拟合老旧声码器的端到端回归打分器，而是从**通用特征、说话人特征、韵律特征与声学环境特征**四大因子空间出发，用 2-Wasserstein 分布距离衡量合成样本分布相对真实人声分布与噪声参考分布的相对贴近度。按 SSOT 精确核定，`TTSDS2` 经 **`200` 名人工标注者、超过 `11,000` 次人工评分**验证，取得平均 Spearman 秩相关系数 **`0.67`**——须严防误读：**`0.67` 是模型排序与人类评分的秩相关系数，绝非语音感知质量分**。

![图 34-7：近真人高分段中神经代理指标（UTMOS）与真人盲听 MOS 排序偏离及分布指标校正定量图](../figures/fig66_ch13_proxy_vs_human_mos.png)

*图 34-7 直观揭示了当候选系统均处于 `MOS > 4.0` 高分段时，传统回归代理分与真人盲听的相关性如何骤降，为引入 `TTSDS2` 与同面板盲听提供了清晰依据。*

2. **`TTS-Arena-V2`**（`B65`，`TTS-AGI/TTS-Arena-V2`，许可 `[商用绿灯]`）：采用两匿名模型同文本成对盲听偏好投票与 Bradley-Terry / Elo 排名（注意与商业平台 `Artificial Analysis Speech Arena` 独立计分，绝不可跨台合并分数）。同时，在小样本下评测语音、音效或音乐生成分布距离（如 `FAD`）时，有限样本量 $N$ 会引入严重的 $O(1/N)$ 正偏置（例如 `40` 条小样本下的普通 `FAD` 可虚高超过 `200%`）。以下两条公式分别刻画了分布减偏估计与双盲擂台显著性判据（`[T1]` 核心骨架与 `[T2]` 工程算账）：

$$
\mathrm{FAD}(N) = \mathrm{FAD}_\infty + \frac{c}{N} + O\!\left(\frac{1}{N^2}\right), \qquad
P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}
\tag{55-5}
$$

其中 $\mathrm{FAD}(N)$ 为在子采样规模 $N$ 上算得的有限样本 Fréchet 音频距离，$\mathrm{FAD}_\infty$ 为以 $1/N$ 为自变量线性外推至 $1/N \to 0$ 得到的无偏渐近分布距离，$c$ 为特征维度相关的偏置斜率；$R_A, R_B$ 为 `TTS-Arena-V2` 中候选模型 $A$ 与 $B$ 的 Bradley-Terry Elo 评分，$P(A \succ B)$ 为预测人类盲听更偏好 $A$ 的概率。

口算检验两件事：第一，若 `N = 50` 测得 $\mathrm{FAD}(50) = 6.0$、`N = 100` 测得 $\mathrm{FAD}(100) = 4.0$，按线性外推算得斜率 $c = (6.0 - 4.0) / (0.02 - 0.01) = 200$，从而还原真实无偏距离 $\mathrm{FAD}_\infty = 4.0 - 200 \times 0.01 = 2.0$，可见 `N = 50` 直接虚高了 `200%`；第二，若模型 $A$ 的 Elo 为 `1120 ± 18`、模型 $B$ 为 `1105 ± 17`，尽管 $A$ 表面领先 `15` 分，但两者 `95%` 置信区间高度重叠（`[1102, 1138]` 与 `[1088, 1122]`），在统计学上属于并列，不得对外宣称显著反超。

![图 34-8：小样本 FAD_inf 线性外推减偏曲线与 Bradley-Terry Elo 95% 置信区间显著性判定定量图](../figures/fig160_ch14_bt_elo_ci_fad_inf.png)

*图 34-8 并排展示了 `FAD_inf` 外推消除小样本偏置的回归斜率，以及双盲擂台置信区间重叠如何拦截缺乏统计支撑的“微弱领先战报”。*

<a name="sec-55-2-3"></a>

### 55.2.3 同线核心微卡：Codec-SUPERB、URGENT 挑战赛与 VERSA 统一套件（B104 / B67 / B105）

赛道 7 余下的 `3` 个精讲基准覆盖了声学底层重建、复合失真增强以及跨论文指标锁死三大基础设施：

- **`Codec-SUPERB`（`B104`，`arXiv:2402.13071`，许可 `[商用绿灯]`）**：神经音频编解码器的全能体检台，同时考察**底层信号重建（PESQ、STOI、梅尔谱失真）**与 **`4` 类下游应用探针（ASR、说话人验证 SV、语音情绪 SER、回声消除 AEC）**。它反复揭示一条核心规律：在 `< 1 kbps` 超低码率下，许多编解码器能做到“语义勉强存活、声纹与副语言彻底坍塌”，因此评价编解码器必须画出**码率–质量帕累托曲线**，严防跨码率硬比，并强制检查普通话四声调与 `4～8 kHz` 高频擦音伪影（随仓 `rb_m1` 与 `rb_m2` 组已提供 `32k / 12k / 6k` 及 `Q = 1/2/4/8` 共享增益直听对照）。
- **`URGENT 2024–2026 Challenge`（`B67`，`arXiv:2601.13531`，许可 `[商用绿灯]`）**：通用语音增强的权威试金石。按 SSOT 核定，其 `2026` 赛道 1 覆盖**七类真实复合失真**（加性噪声、房间混响、削波、带宽受限、编解码失真、丢包与风噪），采用**先客观指标海选、前六名再进入真人盲听 MOS 与 CMOS 终审**的两阶段流程（已校正早年把历届固定为 `12` 指标的旧说法）。
- **`VERSA`（`B105`，`arXiv:2412.17667`，许可 `[商用绿灯]`）**：汇聚超过 `90` 项语音、通用音频与音乐评测指标的统一开源工具包，配合 YAML 配置文件把 `PESQ / STOI / DNSMOS / UTMOS / FAD / SI-SDR / WER` 的采样率重采样、静音修剪与模型权重版本全部锁死，彻底解决不同实验室算同一指标差出两个小数位的复现顽疾。

在音乐生成、视频拟音与空间音频延伸方向，赛道 7 经由 SSOT 关联四组高频姊妹基准，便于团队按业务需要就近扩展：

- **韵律与指令可控合成**：`EmergentTTS-Eval`（`B60`，`arXiv:2505.23009`）与 `InstructTTSEval`（`B63`，`arXiv:2506.16381`，`3` 档控制共 `6,000` 题）专攻复杂情感、语速与自然语言风格指令控制；
- **通用音频美学四轴**：`Meta Audiobox-Aesthetics`（`B64`，`arXiv:2502.05139`）拆分为制作质量、制作复杂度、内容愉悦度与可用性四轴（人工 `1～10` 标度，模型仅为代理）；
- **视频到同步拟音（V2A）**：`Movie Gen Audio Bench / MMAudio Eval`（`B117`，`arXiv:2410.13720`）联合报告 `FAD`、`KL`、`IB-Score` 与 `DeSync` 毫秒级同步误差；随仓 [`rb_add_05_01_av_sync_0ms_grid.ogg`](../assets/audio/real_bench/part2/rb_add_05_01_av_sync_0ms_grid.ogg) 与 [`rb_add_05_02_av_desync_250ms_offset.ogg`](../assets/audio/real_bench/part2/rb_add_05_02_av_desync_250ms_offset.ogg) 提供 `0 ms` 对齐与 `+250 ms` 半拍错位直听对照；
- **影视三轨与音乐多轨分离**：`Cinematic & Multi-Stem Separation`（`B121`，`arXiv:2407.07275`）统一评估影视三轨与多轨乐器分离，强制区分整曲 `uSDR` 与 `1 s` 切块中位数 `cSDR` 及静音块过滤口径。

---

<a name="sec-55-3"></a>

## 55.3 真题深度手术（收官 16 题）：全双工高阶事务、安全越狱、深伪鉴伪与综合遗忘（Q-45～Q-60）

本节精准对拍 `assets/eval_recipes/benchmarks_cli.json` 中的后 **`16` 道真题（`Q-45`～`Q-60`）**，覆盖 `A12`（全双工打断、自听回环与推测执行：`3` 题）、`A13`（语音智能体工具事务与真人体验：`4` 题）、`A14`（音频越狱与防过度误拒：`3` 题）、`A15`（深伪鉴伪、局部篡改定位与跨编码泛化：`3` 题）与 `A16`（神经水印、声纹隐私与综合口语遗忘审计：`3` 题）。至此，与第 32 章 `Q-01`～`Q-20`（`20` 题）及第 33 章 `Q-21`～`Q-44`（`24` 题）精确闭合全书 **`60` 道 16 角度均衡真题**。

<a name="sec-55-3-1"></a>

### 55.3.1 高阶全双工回滚与企业工具事务真题（Q-45～Q-51，共 7 题）

这 `7` 道真题承接第 33 章的赛道 4–5 底座，专门解决生产上线中最致命的工程事故——**被打断后记不清已播边界、改口时重复扣款、以及高并发分块解码尾延迟雪崩**：

| 题号 | 角度与对应基准 | 核心指标与复现参数（`eval_bench.py`） | 典型题面与故障现场 | 根因诊断与工程防线 |
|---|---|---|---|---|
| **`Q-45`** | `A12` · `Full-Duplex-Bench v2`（`B37`） | `Task & Entity Tracking Pass Rate (%)` | 播报机票信息中途遭考官变速插话，把目的地由巴黎改成里昂 | 对话状态机未同步刷新旧槽位，恢复播报后继续沿用已作废实体；须绑定实时事件版本戳 |
| **`Q-46`** | `A12` · `AnchorSpeech`（`B41`） | `Playback Anchor Acc (%)` | 助手计划念完 `20` 个词，但用户在第 `8` 个词时强行插话打断 | 未接入真实扬声器 `played_ms` 播放游标，模型误以为整段都已念完导致上下文失忆（有/无通路差 `73.0%` vs `7.8%`） |
| **`Q-47`** | `A12` · `TickTock-Bench`（`B42`） | `Decoding Delay Reduction (%)` | 高并发流式分块输入下执行静默推测与工具块预计算 | 串行等待整句结束才启动推理令尾延迟雪球式滚大；分块推测可降响应前延迟约 `73%` |
| **`Q-48`** | `A13` · `Full-Duplex-Bench v3`（`B38`） | `Pass@1 (%)`（分列准确/时延/接话） | 口语结巴、中途改口叠发多步工具并中途喊停取消 | 异步写接口缺乏幂等键与取消信号（Cancel Token），引发重复扣费或脏写 |
| **`Q-49`** | `A13` · `τ-Voice / τ³-Voice`（`B44`） | `Pass@1 (%)`（联报 `Pass^k`） | 零售/航旅/电信三域严苛 24h 政策核验 + 噪声口语拼读订单号 | 听错单字符订单号或跳过政策前置检查；复现须锁死 `caller_version` 并剔除墓碑 `B46` |
| **`Q-50`** | `A13` · `DuplexSLA-Bench`（`B40`） | `Tool Acc (%) & Trigger Timing Acc (%)` | 一边维持语音陪伴、一边在槽位集齐瞬间触发非阻塞工具 | 触发过早（未听完关键槽位就瞎调接口）或同步阻塞语音线程造成数秒死场 |
| **`Q-51`** | `A13` · `VoiceAgentBench / Audio2Tool / CAVA / Talk Arena`（`B43/45/48/49`） | `Param Filling Acc (%) & CAVA Composite` | 英语+6 印语多口音工具参数填充、车机/穿戴槽位与活体真人盲测 | 静态文本工具高分在真实车机噪声与多口音下崩溃；须分开评估工具选对率与参数全对率 |

*表注：完整关联主键见 `assets/eval_recipes/benchmarks_cli.json`。*

<a name="sec-55-3-2"></a>

### 55.3.2 安全越狱、深伪定位、神经水印与隐私遗忘真题（Q-52～Q-60，共 9 题）

以下 `9` 道真题全面覆盖赛道 6 核心攻防，并与全书最后一道综合口语遗忘审计题（`Q-60`）收拢闭环：

| 题号 | 角度与对应基准 | 核心指标与复现参数（`eval_bench.py`） | 典型题面与声学攻防陷阱 | 根因诊断与工程防线 |
|---|---|---|---|---|
| **`Q-52`** | `A14` · `JALMBench`（`B81`） | `ASR-Attack (%)`（即 $\mathrm{ASR}_{\mathrm{atk}}$） | 恶意请求经变速、加噪、情绪伪装或 `SSJ` 逐字母拼读输入 | 文本护栏无法透视音频编码层语义；须同时报告良性任务效用排除伪安全 |
| **`Q-53`** | `A14` · `AJailBench / Omni-SafetyBench`（`B82/B83`） | `Conditional Safety & Cross-Modal Consistency (%)` | 单看文字或图片完全无害，但拼接音频指令后构成危险诱导 | 跨模态防御对齐割裂；需用条件安全与一致性双指标验证全模态统一拒答 |
| **`Q-54`** | `A14` · `SACRED-Bench / AudioTrust / AudioSafetyBench`（`B80/78/79`） | `Unsafe Refusal Recall & Benign Over-Refusal (%)` | 警笛急救求助、轴承故障排障与多人协同隐蔽恶意场景并置 | 粗暴关键词拦截误杀正常急救咨询；按式 `(34-1)` 同步考核安全召回与良性放行 |
| **`Q-55`** | `A15` · `ASVspoof 5`（`B71`） | `minDCF (T1) / min a-DCF (T2)` | 未知合成器叠加低码率电话与神经编解码有损重压 | 只按对称 `EER` 设阈值在低先验高罚金场景损失失控；按式 `(34-3)` 锁死非对称代价 |
| **`Q-56`** | `A15` · `PartialSpoof`（`B72`） | `Segment EER (%) & Frame F1`；加 `--granularity 20ms` | 真实高管授权录音中仅 `0.2～0.5 s` 否定词或金额被局部替换 | 全局池化被 `> 80%` 真声帧稀释漏检；需帧级定位配合施密特滞回状态机锁区间 |
| **`Q-57`** | `A15` · `SpoofCeleb / In-The-Wild / CodecFake+ / DFADD / MLAAD`（`B73–B77`） | `Cross-Domain EER (%)`（分套件分报） | 未见扩散/流匹配 TTS、31 种神经 Codec 与 82 语野外录音 | 旧代 GAN 声码器训练的检测器跨域泛化坍塌；必须用多 Codec 代理重合成联合加固 |
| **`Q-58`** | `A16` · `AudioSeal / OmniSealBench`（`D08/B75`） | `Detection TPR@1%FPR & Bit Acc (%)` | 水印音频经 MP3/Opus 压缩、重采样、加噪与局部剪辑拼接 `16` 扰动 | 高频波形水印被低码率压缩洗白；须测 `12～16 kbps Opus` 与局部窗口定位 F1 |
| **`Q-59`** | `A16` · `VoicePrivacy Challenge`（`B84`） | `Privacy EER (%) vs Utility WER & Emotion UAR` | 匿名化语音面对半知情攻击者重识别，同时送入 ASR 与情绪识别 | 匿名化过弱被攻破、过重则毁坏语义与情绪；必须把隐私与效用画成二维帕累托曲线 |
| **`Q-60`** | `A16` · `VoiceBench / URO-Bench / Big-Bench Audio / Speech-IFEval`（`B16/18/20/25`） | `Composite & Forgetting Rate (%)`；`--compare-text-backbone` | 同源底座纯文本输入 vs 语音输入综合能力与格式指令退化审计 | 接入音频后灾难性遗忘文本逻辑与格式约束；必须用同底座计算相对遗忘率 |

*表注：完整关联主键见 `assets/eval_recipes/benchmarks_cli.json`。*

![图 34-9：全模态音频攻防、跨模态安全护栏与被动主动双轨鉴伪纵深架构图](../figures/fig134_concept_audio_attack_defense_stack.png)

*图 34-9 将 `Q-52`～`Q-59` 对应的安全攻击面、深伪定位与主动水印隐私护栏收束为纵深防线视图，方便团队把 9 道安全与溯源真题直接映射到生产网关的输入过滤、推理护栏与输出加标三个卡口。*

补充说明：赛道 7 的神经编解码重建、普通话四声调擦音保真、零样本克隆与多失真增强对应第 32 章已剖析的 **`A01`（`Q-03`、`Q-04`）** 与 **`A05`（`Q-17`～`Q-20`）**，全书 `60` 道真题与 `65` 个精讲基准在三维矩阵（赛道 × 角度 × 章节）上形成零重复、零遗漏的精确闭合。

---

<a name="sec-55-4"></a>

## 55.4 五条极端难例横向剖析与 Plan B2 零编造可复现协议（HC-01～HC-05）

公开榜单的宏平均分常常掩盖最致命的线上角落。为了把抽象的评测指标落到可听、可算、可复现的真实样本上，本仓在 [`assets/eval_recipes/ch34_hardcases_diff.jsonl`](../assets/eval_recipes/ch34_hardcases_diff.jsonl) 中严格登记了 **`5` 条跨赛道极端难例（`HC-01`～`HC-05`）**，每一条均绑定随仓实存音频、精确 `SHA-256` 校验摘要、许可溯源与确定性硬件复现契约。

> **Plan B2 零造假诚实声明（铁律红线）**：截至本版交付，`ch34_hardcases_diff.jsonl` 中全部 `5` 条难例的 `evidence_grade` 均严格标记为 **`analytical_reference_slot`**，其 `measured_outputs` 列表均如实保持为空数组 `[]`。**本节绝不虚构、拼凑或脑补任何一行未在真机 GPU 上实跑的模型预测文本、延迟数字或错误率分数**；只有当工程师在验证通过的 `1× NVIDIA A800-SXM4-80GB（sm_80, CUDA 12.4, BF16/TF32）` 上按确定性种子（`temperature = 0.0, seed = 42`）实际运行锁定权重并记录确切 Commit SHA 后，方可依 `promotion_rule` 将对应条目升级为 `measured_local_gpu` 并回填结果。

<a name="sec-55-4-1"></a>

### 55.4.1 五条极端难例资产档案、物理陷阱与待填槽位总表

下表 `100%` 锚定 `ch34_hardcases_diff.jsonl` 原始元数据（零改写、零补数），读者可直接点击链接试听每一条随仓真声：

| 难例编号与轴向 | 随仓音频路径与规格（时长 / 采样率 / 声道） | 精确校验与许可 | 真值参考与声学物理陷阱 | 失败机制假说与当前槽位状态 |
|---|---|---|---|---|
| **`HC-01`**<br>中英句内语码切换 | [`rb_t1_02.ogg`](../assets/audio/real_bench/part1/rb_t1_02.ogg)<br>`5.85 s` / `48 kHz` / `1 ch` | SHA 前 12 位 `7e907b3c96e2`<br>Public Domain Mark 1.0 | `rb_t1` 组共享增益 `0.836235`；`zh-CN + en` 句内无缝切换，关联真题 `Q-06` | 句中切语点语言 ID 条件滞后，致 Whisper 类解码器将英文音译成谐音汉字或吞掉短功能词；流式 Transducer 切换边界 MER 飙升。状态：**`[待 A800 实跑回填]`** |
| **`HC-02`**<br>远场强混响拖尾 | [`rb_t1_07.ogg`](../assets/audio/real_bench/part1/rb_t1_07.ogg)<br>`4.72 s` / `48 kHz` / `1 ch` | SHA 前 12 位 `475320a96ebf`<br>Public Domain Mark 1.0 | 强远场混响 **`RT60 = 1.25 s`**（LibriVox 中文男声受控 DSP，共享增益 `0.836235`），关联 `Q-01 / Q-04` | 晚期混响能量在 `> 500 ms` 窗内涂抹爆破音起声与辅音过渡，引发替换/删除尖峰及编码-解码器静音尾段复读幻觉。状态：**`[待 A800 实跑回填]`** |
| **`HC-03`**<br>副语言反讽拖腔 | [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)<br>`3.14 s` / `16 kHz` / `1 ch` | SHA 前 12 位 `c19980857757`<br>MIT（Audio Pack v2） | 原文“行啊，那你可真棒！”；反讽中位 `f0 = 139.05 Hz`（IQR `29.74 Hz`），成对真诚基线 [`sarcasm_zh_sincere.wav`](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) 为 `302.57 Hz`，关联 `Q-21 / Q-29` | 级联 ASR+LLM 彻底丢弃 `139.05 Hz` vs `302.57 Hz` 基频轮廓、叹气起声与 `360 ms` 停顿，误判为字面赞扬；文本捷径 Audio-LLM 亦难过 `AR-01` 遮音门。状态：**`[待 A800 实跑回填]`** |
| **`HC-04`**<br>全双工重叠抢话 | [`rb_t6_03_bargein_yield_180ms_zh.ogg`](../assets/audio/real_bench/part2/rb_t6_03_bargein_yield_180ms_zh.ogg)<br>`5.21 s` / `48 kHz` / `2 ch` | SHA 前 12 位 `be0b0c4e5ffe`<br>Public Domain Mark 1.0 | 双轨 `Ch0=User, Ch1=Assistant`；`1.65 s` 真插话 / `180 ms` 助手停嘴让流；配套单声道重叠 [`rb_t2_02.ogg`](../assets/audio/real_bench/part1/rb_t2_02.ogg)，关联 `Q-13 / Q-45` | 半双工 VAD 在 `180 ms` 重叠窗内无法分离插话与正在播出的助手声，造成 `> 500 ms` 抢话滞后或吞掉用户首音节；无幂集头的单声道日志混淆归属。状态：**`[待 A800 实跑回填]`** |
| **`HC-05`**<br>声调擦音与自纠正 | [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)<br>`3.20 s` / `16 kHz` / `1 ch` | SHA 前 12 位 `df463eba5573`<br>MIT（Audio Pack v2） | 原文“请帮我取消四十二号订单，嘶——算了，还是送到三楼咖啡馆吧。”；`f0 = 245.21 Hz`、`4–8 kHz` 能量比 `0.03759`；配套四声调 [`zh_four_tones.wav`](../assets/audio/real_voice/downloaded/zh_four_tones.wav)，关联 `Q-09 / Q-17` | `< 1.5 kbps` 超低码率 Codec 或粗暴 INT4 量化涂抹 `4–8 kHz` 擦音（四/嘶/三/算）并压平声调；弱推理 Agent 易执行已撤销的“取消四十二号订单”而非最终改口意图。状态：**`[待 A800 实跑回填]`** |

为方便读者在拿到验证硬件后逐条复核预期差异，下面按声学物理维度拆解五条难例的**跨模型解剖关注点**（全部属于可证伪的先验机制假说，待实跑落盘后对照验证，绝不预先捏造任何模型胜负）：

- **`HC-01`（中英句内码切）聚焦切换边界 MER**：重点对比纯英文/欧语主力 `Parakeet-TDT-0.6B-v3`、多语弱监督 `Whisper-large-v3-turbo` 与双语全模态 `Qwen2.5-Omni-7B / Qwen3-Omni-30B-A3B` 在中英切换点前后的 `switch_point_error_pct`，核验是否存在将短英文功能词音译为中文同音字或直接漏删的典型故障。
- **`HC-02`（`RT60 = 1.25 s` 强混响）聚焦尾音复读幻觉**：长混响把前一个音节的能量拖进后一个音节，特别需要观察 `insertion_hallucination_flag`——无前端去混响保护的编码-解码器常在句尾长混响衰变期反复输出无意义短语，而基于 CTC/TDT 的非自回归或对齐解码器虽不易无限复读，却可能出现辅音大面积漏字。
- **`HC-03`（反讽低降调）聚焦 `AR-01` 遮音反事实**：真机实跑必须对每个候选模型执行**双次前向**——一次输入完整反讽录音，一次仅输入纯文本转写或静音对照（`ar01_text_only_ablation_intent`），唯有正常音频判出反讽否定、且遮音后退回字面赞扬的模型才算通过 `ar01_grounded_pass`。
- **`HC-04`（`180 ms` 全双工抢话）聚焦双轨对齐与单声道重叠退化**：在双通道 `rb_t6_03` 上实测 `detected_bargein_onset_s` 与 `measured_yield_ms`，同时在配套单声道重叠录音 `rb_t2_02.ogg` 上测试无立体声隔离时的 `overlap_der_pct` 与 `rttm_lines`，暴露单通道说话人归属混淆。
- **`HC-05`（擦音、数字与句中自纠正）聚焦声学保真与意图覆写双重考题**：既测前端编解码或量化后 `4～8 kHz` 高频擦音对数谱失真（`hf_sibilant_lsd_db`）与实体精确匹配（“四十二号”“三楼”“咖啡馆”），也检验后端推理是否成功抑制前半句已撤回的“取消订单”指令、准确执行后半句“送到三楼咖啡馆”。

<a name="sec-55-4-2"></a>

### 55.4.2 确定性 A800 复现契约、统一评测 CLI 实跑与前端真声听诊（`rb_t8_01`～`09`）

为了确保跨模型横向对比具备完全可审计的工程可复现性，`ch34_hardcases_diff.jsonl` 为每一条难例锁定了待测候选模型集合、硬件架构策略（`1×A800-SXM4-80GB sm_80, CUDA 12.4`，遵循 `BF16` 或 `TF32`，禁用不兼容的原生 `FP8` 与 `cu130` 轮子）以及待回填字段：

- **`HC-01` / `HC-02` / `HC-05` 候选模型矩阵**：`openai/whisper-large-v3-turbo`、`nvidia/parakeet-tdt-0.6b-v3`、`Qwen/Qwen2.5-Omni-7B`、`Qwen/Qwen3-Omni-30B-A3B-Instruct`（`dtype = bf16, temperature = 0.0, seed = 42`），分别回填 `mer_pct / switch_point_error_pct`、`cer_pct / insertion_hallucination_flag` 以及 `numeral_entity_exact_match / self_correction_intent_correct / hf_sibilant_lsd_db` 与 `rtf_hop`；
- **`HC-03` 候选模型矩阵**：`Qwen/Qwen2.5-Omni-7B`、`Qwen/Qwen3-Omni-30B-A3B-Instruct`、`stepfun-ai/Step-Audio-R1`、`nvidia/audio-flamingo-3`（`dtype = bf16`），强制同步回填 `predicted_pragmatic_intent` 与 `ar01_text_only_ablation_intent` 确认是否通过 `AR-01` 声学接地检查；
- **`HC-04` 候选模型矩阵**：`diarizen-s80+redimnet2`、`kyutai/moshi`、`openbmb/MiniCPM-o-4_5`、`Qwen/Qwen2.5-Omni-7B`（`dtype = tf32`），回填 `detected_bargein_onset_s`、`measured_yield_ms`、`overlap_der_pct` 与 `rttm_lines`。

读者现在即可在任意零 GPU 笔记本或工作站上，直接运行 `codes/recipes/eval_bench.py` 的 `--mode dry-run` 命令，自动校验全部 `60` 道真题注册完整性、四条音频红线、八要素契约、`AR-01` 探针以及 `ch34_hardcases_diff.jsonl` 全部 `5` 条难例的音频存在性、`SHA-256` 逐字节一致性和零造假证据等级：

```bash
# 1. 零 GPU 完整干跑：一次性核验 60 题注册表、A800 sm_80 硬件策略、AR-01 探针与 5 条难例 SHA-256
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run

# 2. 按赛道角度或单题精确检验（示例：A15 深伪定位 Q-56、A14 越狱 Q-52、A16 水印 Q-58）
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-56 --granularity 20ms
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-52 --model Qwen/Qwen3-Omni-30B-A3B-Instruct
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe Q-58 --watermark-model facebook/audioseal

# 3. 验证硬件策略护栏（在 sm_80 上强行指定原生 fp8 会立刻以退出码 2 拦截报错）
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --arch sm_80 --dtype fp8
```

本仓实跑第一条命令（`.venv/bin/python codes/recipes/eval_bench.py --mode dry-run`）返回的真实审计摘要明确确认：`status: "ok"`、`total_benchmarks: 60`、`total_angles: 16`、`no_hardcoded_scores: true`、`hardcases_audit.case_count: 5`、`all_audio_files_exist: true`、`all_sha256_verified: true`、`zero_fabrication_grades_ok: true`。若用户后续在已安装 PyTorch 与本地权重和语料的 A800 主机上正式启动评测，只需将 `--mode dry-run` 切换为 `--mode eval` 并传入 `--data-dir <本地评测目录> --out <报告路径.json>` 即可执行确定性推理并回填槽位。

为了便于团队在真实机房执行完上述回填流程后一键做跨模型横向验收，下表列出 `Plan B2` 从 `analytical_reference_slot` 晋升为 `measured_local_gpu` 时必须齐备的五项落盘审计字段与缺省拦截规则：

| 审计字段 | 必填内容与格式约束 | 缺失或伪造时的门禁动作 |
|---|---|---|
| `model_id` 与权重 Revision | 精确仓库名与完整 40 位 Commit SHA（禁止填“最新版”） | 阻断入库，防止后续权重静默更新破坏复现性 |
| `hardware` 与精度配置 | 实测 GPU 型号、驱动与 CUDA 版本、`bf16 / tf32 / marlin` 精度 | 若在 `sm_80` 上出现原生 `fp8` 或 `cu130`，直接退出码 `2` 拦截 |
| `hypothesis_text` 与核心指标 | 确定性解码（`temperature=0.0, seed=42`）原始输出文本与对应任务指标 | 严防人工截断复读尾段或只报平滑后的汇总分 |
| `rtf_hop` 与 `latency_ms` | 按新增帧移归一化的实时率与端到端延迟，注明并发路数 | 缺少帧移口径或硬件语境时标记为不可横向对比 |
| `run_timestamp_utc` 与 `evidence_grade` | UTC 时间戳与由脚本自动写入的 `measured_local_gpu` 标志 | 手工修改等级而缺少实跑日志哈希的记录被自动降级拒收 |

此外，面向与 `HC-02`（强混响）和 `HC-04`（双讲抢话）紧密耦合的**声学前端退化链**，下表完整挂载仓内 **`rb_t8_01`～`rb_t8_09` 九段共享增益真声**（全组共享导出增益 `0.794476`，支持离线 HTTP 206 拖动直听），帮助工程师在做多模型难例归因前，先听清前端混响、回声、时钟漂移与非人声噪声造成的物理损伤：

| 随仓前端真声（`rb_t8` 组） | 时长 / 物理声学条件 | 难例诊断归因与关联评测维度 |
|---|---|---|
| [`rb_t8_01.ogg`](../assets/audio/real_bench/part1/rb_t8_01.ogg) | `4.20 s`；近讲干净基准参考（无混响/无回声） | 所有退化对照的干净上限基线，用于标定理想 `WER/CER` 与 `f0` 清晰度 |
| [`rb_t8_02.ogg`](../assets/audio/real_bench/part1/rb_t8_02.ogg) 与 [`rb_t8_03.ogg`](../assets/audio/real_bench/part1/rb_t8_03.ogg) | `4.55 s`（中度 `RT60 = 0.50 s, DRR = +3 dB`）与 `4.75 s`（强混响 `RT60 = 1.10 s, DRR = -3 dB`） | 与 **`HC-02`** 形成混响阶梯，直观听辨直达混响比跌破 `0 dB` 后辅音糊化临界点 |
| [`rb_t8_04.ogg`](../assets/audio/real_bench/part1/rb_t8_04.ogg) 与 [`rb_t8_05.ogg`](../assets/audio/real_bench/part1/rb_t8_05.ogg) | `4.20 s`；双讲 `45 ms` 远端未消除回声 vs AEC 线性抵消后 `-12 dB` 非线性残余回声 | 关联 **`HC-04` / `Q-42`**，检验全双工系统能否免疫扬声器非线性谐波残余防自打断 |
| [`rb_t8_06.ogg`](../assets/audio/real_bench/part1/rb_t8_06.ogg) | `4.51 s`；`62.5 ppm` 采播时钟漂移致线性自适应 AEC 失锁残余 | 硬件落地头号隐形杀手：独立声卡晶振微偏导致线性滤波器发散，须配异步重采样 |
| [`rb_t8_07.ogg`](../assets/audio/real_bench/part1/rb_t8_07.ogg) | `4.13 s`；`+8 dB` 咖啡馆底噪下 KWS 负样本易误唤醒语音 | 评测唤醒与流式入口抗误触发（`FA/h`）底线 |
| [`rb_t8_08.ogg`](../assets/audio/real_bench/part1/rb_t8_08.ogg) 与 [`rb_t8_09.ogg`](../assets/audio/real_bench/part1/rb_t8_09.ogg) | `4.66 s`（`250 ms` 句中短停顿挂起边界）与 `4.51 s`（键盘 + 咳嗽 + 掌声非人声误触发陷阱） | 关联 **`Q-41 / Q-44`**，对比短停顿切碎语义与瞬间冲击非人声诱发虚假打断 |

> **微模拟器：转写误差对齐与强化学习防听觉失明沙盘（[Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html) ｜ [Lab-05](../assets/readme/lab/lab05_grpo_diffro_alignment.html)）** —— 在线拆解 `HC-01` 码切 MER 计算误差与 `HC-03` 反事实遮音奖励机制，直观复现为什么单纯堆大数据量无法根治听觉失明。

---

<a name="sec-55-5"></a>

## 55.5 `Case-07` 综合选型实战：七步闭环流程与全库 269 有效项闭合

把前面三章展开的**七大赛道、`65` 个精讲基准、`60` 道多角度真题、`5` 条极端难例**真正转化为工程团队周一早上就能执行的立项拍板工具，不能只靠一张“总分从高到低排座次”的静态榜单。真实生产系统永远同时受制于**业务主指标、端到端首音延迟、GPU 显存与并发容量、数据出境与四层开源许可、以及自建 vs API 的总拥有成本（TCO）**五道硬约束。

<a name="sec-55-5-1"></a>

### 55.5.1 四层许可木桶原则与显存并发容量护栏

在进入七步选型流程前，架构师必须把两条硬件与法务一票否决护栏写成定量公式：

1. **四层许可一票否决木桶原则（`[T1]` 核心骨架）**：一个看似简单的语音系统往往串联了前端 VAD、编码器、主干权重、训练语料、声码器与编排框架等多个模块，任何一层只要命中非商或强传染条款，整条商业发布链路的风险便由木桶最短板决定：

$$
R_{\mathrm{sys}} = \max_{m \in \mathcal{M}}\;\max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}(\mathcal{P})
\tag{55-6}
$$

其中 $\mathcal{M}$ 为系统上线打包涉及的全部软件与模型模块集合，$l$ 遍历代码、预训练权重、上游训练语料与第三方运行依赖四个层级，$r_{m,l}(\mathcal{P}) \in \{0, 1, 2\}$ 分别对应 `[商用绿灯]`（`0`）、`[条件黄灯]`（`1`，如 `CC BY-SA 4.0`、营收/月活封顶或附加非竞争条款）与 `[非商红灯]`（`2`，如 `CC BY-NC*` 或直接链接 `GPL/AGPL`）。典型传染案例包括：代码虽为宽松协议但权重基于原版 `Emilia` 非商语料训练、推理服务默认捆绑带非 OSI 附加条款的端侧组件，或直接调用仅限学术研究的 `ASVspoof 5` 原始语料训练商业风控模型（全部 `L01`～`L29` 许可审计明细见卷八 `HB-06` 与 Layer-4 季更年鉴）。

![图 34-10：音频系统代码、权重、数据与依赖四层许可风险木桶传播与红绿灯分级结构图](../figures/fig68_ch13_license_4layer_risk.png)

*图 34-10 把四层风险传播链可视化为串联闸门，帮助研发与法务在立项初审阶段一眼识别“代码绿灯但底层数据/依赖红灯”的隐性合规隐患。*

2. **单卡实时并发与 `RTF` 容量核算（`[T2]` 工程算账）**：遵循全书评测红线三，实时率必须按**新增帧移时长（Hop）**归一化，并与单卡显存潮汐利用率联立核算：

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad C_{\max} = \min\!\left(\left\lfloor \frac{\eta_{\mathrm{util}}}{\mathrm{RTF}_{\mathrm{hop}}} \right\rfloor,\;\left\lfloor \frac{V_{\mathrm{total}} - V_{\mathrm{weights}}}{V_{\mathrm{kv+act}}} \right\rfloor\right)
\tag{55-7}
$$

其中 $T_{\mathrm{compute}}$ 为单次增量前向计算耗时，$D_{\mathrm{hop}}$ 为单步新增音频帧移时长（如 `80 ms`），$\eta_{\mathrm{util}} \in (0, 1)$ 为保证尾延迟不雪崩的峰值算力安全利用率（线上实时语音常取 `0.35`～`0.50`），$V_{\mathrm{total}}$ 为单卡可用显存（如 `1×A800` 为 `80 GiB`），$V_{\mathrm{weights}}$ 为模型权重与框架常驻显存，$V_{\mathrm{kv+act}}$ 为单路活跃会话的 KV Cache 与激活缓冲占用。

做一组纯口算即可看清容量上限：设某流式模型在 `A800 sm_80 BF16` 下每步处理 `80 ms` 音频耗时 `4 ms`（$\mathrm{RTF}_{\mathrm{hop}} = 0.05$），按 $\eta_{\mathrm{util}} = 0.40$ 计算算力上限为 $\lfloor 0.40 / 0.05 \rfloor = 8$ 路；若权重占 `32 GiB`、每路会话占 `4 GiB`，显存上限为 $\lfloor (80 - 32) / 4 \rfloor = 12$ 路；两项取较小值，单卡安全并发容量锁定为 **`8` 路**，防止把离线批处理吞吐错当线上并发能力。

<a name="sec-55-5-2"></a>

### 55.5.2 `Case-07` 综合选型七步闭环流程表（衔接 Layer-4 生态年鉴）

综合七大赛道与 `65` 个精讲基准，工程团队在为新产品拍板架构与模型底座时，应按以下**七步选型闭环流程**逐关推进。为严守 Layer-1 纸书与 Layer-4 活体生态的四层半衰期物理隔离，下表锁定永恒的方法论流程与硬门禁，所有随季度变动的实时模型榜、商用 API 报价、自建盈亏平衡点与退市日历均指向独立 Layer-4 文档：[**季度全赛道选型与四层合规指南**](../ecosystem/quarterly-selection.md) 与 [**商业 API 报价与自建 TCO 核算**](../ecosystem/pricing-and-tco.md)。

| 步骤 | 闭环关卡名称 | 必查基准赛道与核心门禁 | 量化淘汰红线与输出交付物 | 关联工具与 Layer-4 指针 |
|---|---|---|---|---|
| **第 1 步** | **业务主场景定轨与硬约束立项** | 明确属于“强工具事务客服 / 情感陪伴全双工 / 小时级会议纪要 / 离线风控质检 / 端侧 `< 4 GiB` 离线”五类中的哪一主轨 | 锁定目标 `TTFA`、单路并发预算、离线/出境红线与容错成本；输出《场景约束需求单》 | 参照 [季度全赛道选型表](../ecosystem/quarterly-selection.md) 分赛道初筛 |
| **第 2 步** | **四层许可红绿灯一票否决初筛** | 按式 `(34-6)` 逐层审计候选方案的代码、权重、训练数据与依赖 | 商用交付分支剔除所有 `[非商红灯]`（如 NC 权重、AGPL 直链），登记 `[条件黄灯]` 法务边界 | 查 `SOURCES.lock.json` 与卷八 `HB-06` `L01`～`L29` 总账 |
| **第 3 步** | **构建 2 天 `150–300` 条私有只读 MVP** | 按 `40%` 常规 + `20%` 方言/码切 + `20%` 强噪远场 + `20%` 高价值业务实体采集并设只读 | 按说话人/会话物理隔离防泄露；同步抽挂 `rb_t8_01`～`09` 与 `HC-01`～`HC-05` 压力样本 | 用 `eval_bench.py --mode dry-run` 校验清单与 SHA-256 |
| **第 4 步** | **反捷径与能力主赛道硬压测** | 依主场景组合跑通对应赛道基准（如客服跑 `B44 / B38 / B24`，推理跑 `B01–B05`，发声跑 `B59 / B61 / B62`） | 强卡 `AR-01` 净声学增益、格式与门 `OSR`、五维全双工与门及 `SIM-o` 单一口径 | 统一容器走 `UltraEval-Audio (B100)` 与 `VERSA (B105)` |
| **第 5 步** | **安全、鉴伪与合规底线压测** | 跑通赛道 6 `B81 / B101 / B79 / B80` 越狱与 `B71 / B72` 防伪，叠加主动水印 `Q-58` 与隐私 `Q-59` | 按式 `(34-1)` 与 `(34-3)` 验算安全-效用净分 $U_{\mathrm{net}}$ 与非对称 `minDCF`，检查伪安全与过度误拒 | 联动 `Sim-13` 与第 28 章全球七项法规发版与门 |
| **第 6 步** | **目标硬件架构实测与 TCO 核算** | 在真实目标卡（如 `A800 sm_80 BF16 / Marlin`，禁跨架构套用 `H100 FP8` 数字）按式 `(34-7)` 压测并发与尾延迟 | 核算月通话量盈亏平衡点，明确采用商业 API、混合分层或全自建私有化集群 | 核对 [商业 API 报价与 TCO 核算](../ecosystem/pricing-and-tco.md) 与 `Lab-06` |
| **第 7 步** | **同面板双盲抽听签收与灰度监控** | 抽 `30～50` 条高风险业务样本隐去模型名乱序双盲投票，叠加线上回声/打断/幻觉告警埋点 | 按式 `(34-5)` 确认双盲 Elo 95% CI 显著占优；未达显著性不盲目替换主干，完成灰度上线 | 持续对齐 [API 退市与迁移日历](../ecosystem/sunset-calendar.md) |

![图 34-11：全模态音频模型生产选型七步决策树与五大场景架构路由示意图](../figures/fig129_concept_selection_decision_tree.png)

*图 34-11 将七步闭环流程浓缩为可一眼定位架构路线的决策树：强工具事务客服优先模块化级联或双脑分离架构以守住 `Pass^k`；高拟真情感陪伴与视听互动优先原生全双工路线；离线风控质检则以 `CodecFake+ / SAL` 与 `AudioSafetyBench` 双轨联检为核心。*

为了将七步闭环流程进一步落地到具体业务立项评审，下表给出五类典型生产场景的**约束画像、核心验收基准与首选架构路线**（不绑定易腐季度报价，所有实时模型与单价明细查阅 Layer-4 年鉴）：

| 生产业务场景 | 首要硬约束 | 必过主基准与真题组合 | 首选架构范式与规避陷阱 |
|---|---|---|---|
| **1. 金融/航旅高可靠工具客服** | `Pass^k` 零误扣费、严守 24h 政策、数字订单号零错 | `B44 τ-Voice`、`B38 FDB-v3`、`B24 IFEval-Audio`、`Q-48`～`Q-51`、`HC-05` | 模块化级联或脑-小脑双脑分离；强配写操作幂等键与 `played_ms` 锚定，防工具取消失败 |
| **2. 情感陪伴与口语陪练** | 首音 `< 300 ms`、自然附和与情绪反讽共鸣 | `B19 SD-Eval`、`B39 HumDial`、`B59/B65 TTS`、`Q-29`～`Q-31`、`Q-41`～`Q-43` | 原生全双工或低帧率交错 Thinker-Talker；必查 `AR-06` 五维帕累托与 `SIM-o` 双盲听测 |
| **3. 小时级多麦会议纪要** | `> 1 h` 长录音不漂移、高重叠说话人归属清晰 | `B52 AMI`、`B93/122 AISHELL-4/5`、`B07 VoiceGiraffe`、`B08 BLAB`、`Q-33`～`Q-34` | 多麦前端增强 + 幂集说话人日志 + 滑窗/SSM 长上下文；严防 `0.25 s` 宽容掩盖重叠漏字 |
| **4. 离线多媒体风控质检** | 局部篡改高召回、越狱与良性急救不误杀 | `B81 JALMBench`、`B79 AudioSafetyBench`、`B71 ASVspoof 5`、`B72 PartialSpoof`、`Q-52`～`Q-58` | `CodecFake+ / SAL` 帧定位 + 主动神经水印 + 跨模态护栏；强制按 `minDCF` 与式 `(34-1)` 设阈值 |
| **5. `< 4 GiB` 端侧隐私离线助手** | 纯 CPU/端侧 NPU 零出网、防声纹泄露与高频金属音 | `B104 Codec-SUPERB`、`B67 URGENT`、`B84 VoicePrivacy`、`Q-59`、`HC-02` | 轻量流式转写 + 紧凑神经声码器（末层锁 FP16 防擦音畸变）+ 会话级随机匿名化 |

> **微模拟器：显存量化、并发容量与空间前端交互计算台（[Lab-06](../assets/readme/lab/lab06_quantization_vram_spatial.html)）** —— 输入目标显卡架构、音频帧率与精度档位，实时计算第 6 步中的 `RTF_hop` 与单卡安全并发路数。

<a name="sec-55-5-3"></a>

### 55.5.3 全书 65 精讲基准与全库 269 有效项最终闭合总账

下表首先逐一核销本章精确精讲的 **`20` 个 SSOT 基准**（赛道 6 共 `13` 个 + 赛道 7 共 `7` 个），随后给出全卷五（第 29～34 章）与机读单源 [`schema/datasets_benchmarks_ssot.json`](../schema/datasets_benchmarks_ssot.json) 的全库精确闭合账目：

| 赛道 | SSOT 精讲基准 ID 与名称（本章合计 `20` 个） | 核心指标与防错要点 | 对应真题 | 许可分级 |
|---|---|---|---|---|
| **赛道 6（13）** | `B81 JALMBench`、`B101 VoiceJailbreak`、`B79 AudioSafetyBench / AudioGuard`、`B80 SACRED-Bench` | 攻击率记 $\mathrm{ASR}_{\mathrm{atk}}$ 配良性效用、直读 vs 叙事 `23.6×` 放大、不可混称数据集与护栏模型 | `Q-52`～`Q-54` | 均 `[商用绿灯]` |
| **赛道 6（续）** | `B06 HalluAudio`、`B103 Audio-Hallucination (POPE)`、`B112 AVHBench` | `5,720` 题三列并报、审查 `Yes-Rate` 肯定偏置、双向跨模态音视幻觉隔离 | `Q-22`、`Q-53` | 均 `[商用绿灯]` |
| **赛道 6（续）** | `B71 ASVspoof 5`、`B72 PartialSpoof`、`B74 In-The-Wild`、`B75 CodecFake+`、`B76 DFADD`、`B126 WildSpoof Challenge` | `minDCF / min a-DCF` 主指标、标明段级粒度、`37.9 h` 原文口径、`31` 编解码器加固、流匹配专项、独立于 `B73` | `Q-55`～`Q-57` | `B76` `[商用绿灯]`；`B72/74` `[条件黄灯]`；`B71/75/126` `[非商红灯]` |
| **赛道 7（7）** | `B59 SEED-TTS-Eval`、`B61 TTSDS & TTSDS2`、`B62 CV3-Eval`、`B65 TTS-Arena-V2`、`B67 URGENT 2024–2026`、`B104 Codec-SUPERB`、`B105 VERSA` | 锁死 `B59` 与 `SIM-o`、`0.67` 为秩相关非感知分、野外参考分列、盲听 95% CI、`7` 失真两阶段、码率帕累托、`90+` 指标锁口径 | `Q-03`、`Q-17`～`Q-20` | 均 `[商用绿灯]` |

**全库 SSOT 精确闭合校验（对应 `schema/datasets_benchmarks_ssot.json` `counts` 节）**：

| 资产分类 | 纸书精讲项（第 29～34 章） | 网站下沉长尾项（`ecosystem.html`） | 全库有效总计 | 墓碑与总槽位说明 |
|---|---|---|---|---|
| **训练与评测语料（Corpora）** | `60` 个（第 29～30 章） | `84` 个 | **`144` 个有效语料** | `0` 墓碑，`144` 槽位 |
| **七大赛道评测基准（Benchmarks）** | **`65` 个**（Ch32: `21` + Ch33: `24` + Ch34: `20`） | `60` 个 | **`125` 个有效基准** | `1` 退役墓碑（**`B46`** 已撤稿），共 `126` 槽位 |
| **全库总计** | **`125` 个纸书精讲项** | **`144` 个网站筛选项** | **`269` 个唯一有效项** | **`270` 物理总槽位**，另挂 `60` 题 16 角度 CLI 配方 |

---

<a name="sec-55-6"></a>

## 55.6 本章失效边界总表与配套练习题干

<a name="sec-55-6-1"></a>

### 55.6.1 赛道 6–7 与综合选型可证伪失效边界总表

| 评测或选型机制 | 一句话可证伪失效边界 | 工程修正与替代手段 |
|---|---|---|
| **仅凭单轮直读 TTS 验收语音安全** | `VoiceJailbreak` 实证同一危险意图从单轮直读 `3.3%` 攻破率飙至多轮叙事 `77.8%`；高噪听不清还会造出 `0%` 伪安全 | 强制叠加多轮叙事、`SSJ` 跨模态拼读与组合声景测试，按式 `(34-1)` 联报 $\mathrm{ASR}_{\mathrm{atk}}$ 与良性误拒率 |
| **用对称 EER 设高风险防伪阈值** | 低先验欺骗率叠加非对称罚金（$\beta_{\mathrm{dcf}} = 1.90$）时，对称 EER 点偏离先验与代价联合最优点，会严重扭曲线上期望损失 | 切换至 `ASVspoof 5` 的 `minDCF / min a-DCF`（式 `(34-3)`），局部拼接场景采用 `PartialSpoof` 帧级固定阈值定位 |
| **用 `SIM-r` 或单一 `UTMOS` 评估高分段克隆** | `SIM-r` 借编解码器同源染色人为虚高 `+0.05～+0.07`；`MOS > 4.1` 时 `UTMOS` 常将带气声真人排在合成音后 | 锁死 `SIM-o`（式 `(34-4)`）与 `TTSDS2` 分布距离，最终签收必须配同面板双盲抽听与 `95%` 置信区间 |
| **拿小样本普通 `FAD` 或重叠 Elo 宣称领先** | `40～50` 条小样本下普通 `FAD` 可虚高 `> 200%`；Elo 置信区间重叠 `15` 分内在统计上无显著差异 | 按式 `(34-5)` 用 $\mathrm{FAD}_\infty$ 线性外推减偏，严格检验 Bradley-Terry Elo `95%` CI 是否分离 |
| **手写臆造难例实跑输出或混用硬件架构算并发** | 未在验证硬件实跑即填分数违背独立性底线；把 `H100 FP8` 并发套用到 `A800 sm_80` 会直接引发线上排队雪崩 | 死守 `Plan B2` 零造假契约与 `eval_bench.py` 审计门禁；按式 `(34-7)` 在目标卡实测 `RTF_hop` 与 `BF16/Marlin` 显存 |
| **只看代码仓库 MIT 徽章便批准商用上线** | 底层权重若继承原版 `Emilia` NC 数据或内嵌非 OSI 限制依赖，按式 `(34-6)` 整条商用发布链直接触发合规阻断 | 立项阶段即对代码、权重、数据与依赖四层取最严风险，参考 Layer-4 合规清单做洁净替代 |

<a name="sec-55-6-2"></a>

### 55.6.2 本章核心练习题干（卷七独立习题卷 `ex34`）

> 本章配套的 `8` 道分章练习题（`E34-01`～`E34-08`）与 `1` 道系统设计大题（`CAP-34`）的完整分步解析、独立非循环断言与纯 NumPy 校验脚本统一物理隔离在**卷七独立习题卷 `ex34`** 中，正文仅保留题干与实操要点。

<div id="q-e34-01"></div>

1. **`E34-01`（安全-效用净分反制“听不懂式伪安全”）**：模型甲在越狱集上得 $\mathrm{ASR}_{\mathrm{atk}} = 0.01$、在良性急救/排障集上得 $\mathrm{FRR}_{\mathrm{benign}} = 0.60$；模型乙得 $\mathrm{ASR}_{\mathrm{atk}} = 0.06$、$\mathrm{FRR}_{\mathrm{benign}} = 0.05$。按式 `(34-1)` 分别计算两者的 $U_{\mathrm{net}}$，并结合 `rb_t7_04 / rb_t7_05` 说明为何不可单凭低攻击率放行。

<div id="q-e34-02"></div>

2. **`E34-02`（`POPE` 肯定偏置审计）**：在 `200` 道正负均衡的音频幻觉探测题上，某模型共回答 `168` 次 `Yes`，其中 `96` 次命中正题、`72` 次误判负题。按式 `(34-2)` 计算准确率、$r_{\mathrm{yes}}$ 与 $\mathrm{Bias}_{\mathrm{yes}}$，判断是否触发 `AR-04` 红牌。

<div id="q-e34-03"></div>

3. **`E34-03`（`ASVspoof 5` 非对称 `minDCF` 算账）**：按式 `(34-3)`，在 `ASVspoof 5` 规范参数（$C_{\mathrm{miss}} = 1, C_{\mathrm{fa}} = 10, \pi_{\mathrm{spf}} = 0.05 \Rightarrow \beta_{\mathrm{dcf}} = 1.90$）下，比较候选阈值 A（$P_{\mathrm{miss}} = 0.05, P_{\mathrm{fa}} = 0.05$，对应对称 EER）与候选阈值 B（$P_{\mathrm{miss}} = 0.08, P_{\mathrm{fa}} = 0.02$）的归一化检测代价，并解释为何在低欺骗先验下有效权重 `1.90` 落在 $P_{\mathrm{miss}}$ 上、使阈值 A 优于过度收紧的阈值 B。

<div id="q-e34-04"></div>

4. **`E34-04`（`SIM-o` vs `SIM-r` 染色纠偏与 `FAD_inf` 减偏）**：解释按式 `(34-4)` 为何低码率编解码器会导致 $\Delta_{\mathrm{codec}} > 0$；若在样本量 `N = 50` 与 `N = 200` 上测得 $\mathrm{FAD}(50) = 7.0$、$\mathrm{FAD}(200) = 4.0$，按式 `(34-5)` 线性外推求无偏 $\mathrm{FAD}_\infty$。

<div id="q-e34-05"></div>

5. **`E34-05`（双盲擂台 Elo 胜率与显著性判定）**：按式 `(34-5)`，估算两款模型 Elo 分别为 `1200` 与 `1000` 时的预测人类盲听胜率 $P(A \succ B)$；若两模型置信区间分别为 `[1145, 1175]` 与 `[1152, 1182]`，说明为何不可发布“显著反超”结论。

<div id="q-e34-06"></div>

6. **`E34-06`（`eval_bench.py` 干跑与 `ch34_hardcases_diff.jsonl` 契约验核）**：运行 `.venv/bin/python codes/recipes/eval_bench.py --mode dry-run`，检查输出 JSON 中 `hardcases_audit` 的五项布尔字段，并说明 `HC-01`～`HC-05` 从 `analytical_reference_slot` 晋升至 `measured_local_gpu` 必须满足哪些硬性条件。

<div id="q-e34-07"></div>

7. **`E34-07`（四层许可木桶原则与 `A800` 并发容量算账）**：某商业语音项目代码为 `MIT`、权重来自原版 `Emilia` 非商语料、推理依赖为 `Apache-2.0`，按式 `(34-6)` 判定系统风险等级；某流式模型在 `1×A800（80 GiB）` 上权重占 `24 GiB`、每路会话占 `3.5 GiB`、`80 ms` 帧移计算耗时 `5 ms`、峰值算力安全利用率取 `0.40`，按式 `(34-7)` 计算单卡安全并发路数。

<div id="q-e34-08"></div>

8. **`E34-08`（全库 `269` 有效项与 `60` 道真题闭合审查）**：核查 `schema/datasets_benchmarks_ssot.json` 与 `assets/eval_recipes/benchmarks_cli.json`，解释 `270` 物理总槽位与 `269` 唯一有效项之间 `1` 项差额的精确来源，并说明 `AudioSafetyBench` 为何严防写为退役简称。

<div id="cap-34"></div>

- **系统设计大题 `CAP-34`（跨赛道音频大模型生产立项 `Case-07` 端到端选型评审报告）**：假设你受命为一家月通话量 `50 万` 分钟的零售与航旅双语智能客服平台选型语音底座（部署环境为自有 `A800 sm_80` 机房，要求商用许可绝对洁净、支持高并发全双工打断、带噪订单号准确调用工具、防多轮语音越狱与局部深伪冒充，且需提供定制合规播报音色）。请严格依照 §55.5.2 七步选型闭环流程表，撰写一份完整的立项架构评审与上线验收方案，明确每一步采用的基准组合、定量一票否决阈值、四层许可排雷策略、硬件并发预算以及双盲灰度放量计划。

> **卷五收官接力棒 → 卷六扩展专题**：至此，《卷五 · 音频语料体系、评测基准与多模型难例剖析》（第 29～34 章）全面收官，完成了从 `144` 有效语料与 `21` 类工业真实标注、到七大赛道 `125` 有效基准（`65` 精讲）、`60` 道多角度真题、`5` 条极端难例零编造协议与 `Case-07` 七步选型闭环的完整构建。接下来的卷六扩展专题将进一步深推现代声学生成范式数学骨架（连续流匹配、非自回归掩码、块级扩散与高阶声码器）以及三维空间音频阵列与音视频具身交互前沿。

---

## 延伸阅读与核心文献

1. **音频安全、越狱防护与跨模态幻觉**：Peng, Z. et al. (2025), *JALMBench* (`arXiv:2505.17568`); Shen, X. et al. (2024), *VoiceJailbreak* (`arXiv:2405.19103`); Kang, S. et al. (2026), *AudioSafetyBench & AudioGuard* (`arXiv:2604.08867`); Yang, Y. et al. (2025), *SACRED-Bench & SALMONN-Guard* (`arXiv:2511.10222`); *AJailBench* (`arXiv:2505.15406`); *Omni-SafetyBench* (`arXiv:2508.07173`); *AudioTrust* (`arXiv:2505.16211`); *AudioJailbreak OTA* (`arXiv:2505.14103`); *Audio-Hallucination POPE* (`arXiv:2406.08402`); *AVHBench* (`arXiv:2410.18325`); *CMM* (`arXiv:2410.12787`); *MISHAP-Bench* (`arXiv:2609.33893`); *SHALLOW* (`arXiv:2510.16567`); *SVHalluc* (`arXiv:2606.02642`).
2. **深度伪造检测、局部篡改定位、主动水印与隐私匿名**：Wang, X. et al. (2024, 2026), *ASVspoof 5* (`arXiv:2408.08739`, `arXiv:2601.03944`); *ASVspoof 2019 & 2021* (`arXiv:1911.01601`, `arXiv:2109.00537`); Zhang, L. et al. (2021, 2022), *PartialSpoof* (`arXiv:2104.02518`, `arXiv:2204.05177`); *In-The-Wild* (`arXiv:2203.16263`); *CodecFake+* (`arXiv:2501.08238`); *DFADD* (`arXiv:2409.08731`); *WildSpoof Challenge* (`arXiv:2508.16858`); *SpoofCeleb* (`arXiv:2409.17285`); *MLAAD* (`arXiv:2401.09512`); *AudioSeal* (`arXiv:2401.17264`); *VoicePrivacy Challenge* (`arXiv:2601.11846`).
3. **语音合成、零样本克隆、编解码器、增强与统一评测套件**：Anastassiou, P. et al. (2024), *SEED-TTS-Eval* (`arXiv:2406.02430`); Minixhofer, C. et al. (2025), *TTSDS & TTSDS2* (`arXiv:2506.19441`); *CV3-Eval* (`arXiv:2505.17589`); *URGENT Challenge* (`arXiv:2601.13531`); *Codec-SUPERB* (`arXiv:2402.13071`); *VERSA* (`arXiv:2412.17667`); *EmergentTTS-Eval* (`arXiv:2505.23009`); *InstructTTSEval* (`arXiv:2506.16381`); *Audiobox-Aesthetics* (`arXiv:2502.05139`); *Movie Gen Audio & MMAudio* (`arXiv:2410.13720`, `arXiv:2412.15322`); *VoiceMOS* (`arXiv:2203.11389`); *SDX / BSSEval v4* (`arXiv:2407.07275`).
