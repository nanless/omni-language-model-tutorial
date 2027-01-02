# 配套习题册 · 第 11 章 · 副语言特征、情感与反讽识别、说话人去偏及听觉场景分析

🌐 **简体中文** ｜ [English](../exercises_en/ex11_paralinguistics-emotion-asa.md)

> 本册为 [第 11 章 · 副语言特征、情感与反讽识别、说话人去偏及听觉场景分析](../chapters/17_paralinguistics-emotion-sarcasm-asg.md) 的独立纯题解（归属《卷七》），收录注册表全部 **10 道零 GPU 习题**（`E11-01`～`E11-10`）。前 5 题完整承接旧版反讽 DPI `81.13%` 信息损失、VERA 语音税、SER 跨语料去偏、临床构音与 ECoG 延迟预算精髓，后 5 题覆盖 `SD-Eval` 损毁、语音税与韵律红利分解、DPI 闭式、跨性别 $f_0$ z-norm 与四轨 ASA 解耦正交性。

## 本章 10 题速查表

| 题号 | 难度 | CLI 复现（`python3 scripts/omni_lab.py run ... --trace`） | 核心考点 |
| :---: | :---: | :--- | :--- |
| [`E11-01`](#e11-01) | T4 | `E01-11` | DPI 纯文本瓶颈反讽信息损失（`81.13%`） |
| [`E11-02`](#e11-02) | T4 | `E01-12` | VERA “语音税”定量刻画与三类范式选型 |
| [`E11-03`](#e11-03) | T3 | `E07-08` | SER 类别不平衡跨语料偏移与 z-norm 修复 |
| [`E11-04`](#e11-04) | T1 | `E20-02` | 构音障碍元音空间塌缩、FCR 与 30 s 截断 |
| [`E11-05`](#e11-05) | T1 | `E20-05` | `80 ms` 流式 ECoG 脑机语音延迟预算 |
| [`E11-06`](#e11-06) | T1 | `V3-E11-06` | `SD-Eval` 四维副语言纯文本损毁校验 |
| [`E11-07`](#e11-07) | T2 | `V3-E11-07` | VERA 语音税与韵律消歧音频红利分解 |
| [`E11-08`](#e11-08) | T2 | `V3-E11-08` | 数据处理不等式 DPI 闭式计算（`81.13%`） |
| [`E11-09`](#e11-09) | T3 | `V3-E11-09` | 说话人基频 $f_0$ 跨性别 z-norm 消偏 |
| [`E11-10`](#e11-10) | T3 | `V3-E11-10` | ASA 四轨解耦正交性与情感-说话人串扰 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e11-01`](../chapters/17_paralinguistics-emotion-sarcasm-asg.md#sec-17-1) | [`E11-01`](#e11-01) / [`E11-08`](#e11-08) | 完全对应 DPI `81.13%` 与有噪信道（含两路比值 `3.97×`） |
| [`q-e11-02`](../chapters/17_paralinguistics-emotion-sarcasm-asg.md#sec-17-1) | [`E11-09`](#e11-09) | 同主题不同参数（男 `130 Hz` vs 女 `180 Hz` 排序反转），见文末点拨 |
| [`q-e11-03`](../chapters/17_paralinguistics-emotion-sarcasm-asg.md#sec-17-1) | [`E11-10`](#e11-10)（关联） | 独立手算与机理题（$\alpha^* = 0.25$ 与 CLUB 上界），详见文末点拨 |
| [`q-e11-04`](../chapters/17_paralinguistics-emotion-sarcasm-asg.md#sec-17-1) | [`E11-03`](#e11-03) / [`E11-06`](#e11-06) | 同主题不同比例（`90:10`、`CCC = 0.667` 与口径核查），见文末点拨 |
| [`q-e11-05`](../chapters/17_paralinguistics-emotion-sarcasm-asg.md#sec-17-1) | [`E11-10`](#e11-10)（关联） | 独立场景图手算题（$\mathrm{IoU}_{\mathrm{ovl}} = 0.714$ 与串扰排障），见文末点拨 |

---

<a id="e11-01"></a>

### E11-01：数据处理不等式与纯文本瓶颈的反讽信息损失

**题型**：T4 系统 · 信息论信道 ｜ **CLI**：`python3 scripts/omni_lab.py run E01-11 --trace`

**题干**：字面义 $W \sim \mathrm{Bernoulli}(0.5)$、独立反讽标志 $S \sim \mathrm{Bernoulli}(p_{\mathrm{irony}})$、真实意图 $Y = W \oplus S$（$H(Y) = 1.0\ \mathrm{bit}$）。完整语音 $X = (W, A)$ 中声学线索 $A$ 以概率 $\epsilon_a$ 翻转 $S$，级联转写 $\hat{W}$ 丢弃 $A$ 并以 $\epsilon_w$ 翻转 $W$。求：（1）$p_{\mathrm{irony}} = 0.25$ 无噪极限下的 $I(Y;X)$、$I(Y;\hat{W})$ 与损失率；（2）$p_{\mathrm{irony}} = 0.50$ 时的 $I(Y;\hat{W})$；（3）$\epsilon_a = 0.10, \epsilon_w = 0.05$ 时的两路互信息。

$$
I(Y;\hat{W}) = 1 - H_2(p_{\mathrm{eff}}) \le I(Y;X) = 1 - H(S \mid A) \tag{S11-1}
$$

其中，$p_{\mathrm{eff}} = p_{\mathrm{irony}}(1-\epsilon_w) + (1-p_{\mathrm{irony}})\epsilon_w$ 为纯文本端合翻转率，$H_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ 为二元熵，$H(S \mid A)$ 须按贝叶斯后验对 $A \in \{0, 1\}$ 加权。

<details><summary>参考解答与数值验算</summary>

1. **无噪 `0% WER`（$p_{\mathrm{irony}}=0.25$）**：$I(Y;X) = \mathbf{1.0\ \mathrm{bit}}$，$I(Y;\hat{W}) = 1 - H_2(0.25) \approx \mathbf{0.188722\ \mathrm{bit}}$，不可逆损失 **`0.811278 bit`**（**`81.13%`**）。
2. **最大反讽不确定性（$p_{\mathrm{irony}}=0.50$）**：$I(Y;\hat{W}) = \mathbf{0.0\ \mathrm{bit}}$，完美转写亦完全无法判定真实意图。
3. **有噪信道（$\epsilon_a=0.10, \epsilon_w=0.05$）**：纯文本合翻转率 `0.275` 得 $I(Y;\hat{W}) \approx \mathbf{0.151452\ \mathrm{bit}}$；声学端边缘 $P(A=1)=0.30, P(A=0)=0.70$、后验 `0.75` 与 `1/28`，得 $I(Y;X) \approx \mathbf{0.601017\ \mathrm{bit}}$，三组均严格满足 $I(Y;\hat{W}) \le I(Y;X)$。

</details>

**易错点**：非对称先验 $p_{\mathrm{irony}} = 0.25$ 下不可把 $H(S \mid A)$ 简写成 $H_2(\epsilon_a)$；且 `81.13%` 属特定合成信道信息论界，不能直接宣称为真实对话绝对准确率。

---

<a id="e11-02"></a>

### E11-02：“语音税”定量刻画与三类业务场景的范式选型

**题型**：T4 系统 · 定量选型 ｜ **CLI**：`python3 scripts/omni_lab.py run E01-12 --trace`

**题干**：依据 VERA（`arXiv:2509.26542`）竞赛数学记录，纯文本准确率 `74.8%` 切至原生语音跌至 `6.1%`（低延迟流式平台期约 `10.0%`）。计算绝对跌幅、智力保留率与相对语音税，并为（a）银行合规问答、（b）超低延迟情感闲聊、（c）端侧实时看图听音助手推荐架构范式。

$$
\Delta A_{\mathrm{pp}} = A_{\mathrm{text}} - A_{\mathrm{voice}}, \qquad R_{\mathrm{intel}} = \frac{A_{\mathrm{voice}}}{A_{\mathrm{text}}}, \qquad \mathrm{Tax}_{\mathrm{rel}} = 1 - R_{\mathrm{intel}} \tag{S11-2}
$$

其中，$A_{\mathrm{text}}$ 与 $A_{\mathrm{voice}}$ 分别为文本与语音输入准确率，$\Delta A_{\mathrm{pp}}$ 为绝对跌幅，$R_{\mathrm{intel}}$ 为智力保留率，$\mathrm{Tax}_{\mathrm{rel}}$ 为相对语音税。

<details><summary>参考解答与数值验算</summary>

绝对跌幅 **`68.70 pp`**（平台期仍达 **`64.80 pp`**），智力保留率 `6.1/74.8 = 8.16%`，相对语音税 **`91.84%`**。选型建议：（a）银行合规问答选**级联或冻结文本主干 Thinker–Talker**（零语音税与全文本审计）；（b）超低延迟闲聊选**时间-深度双流原生全双工**（逼近 `200 ms` 自然打断）；（c）端侧看图听音选**端侧 TDM Thinker–Talker**（兼顾音画同步与推理智力）。

</details>

**易错点**：将复杂金融或数学推理盲目全量迁往原生语音端到端模型，会在 `91.84%` 的相对语音税下直接击穿业务正确率底线。

---

<a id="e11-03"></a>

### E11-03：SER 类别不平衡下的跨语料偏移与说话人 z-norm 修复

**题型**：T3 实验 · 机理仿真 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-08 --trace`

**题干**：4 类情感不平衡测试集（中性 `180`、高兴 `60`、愤怒 `45`、悲伤 `45`，共 `330` 条）施加仿射域偏移 $x' = sx + b\ (s > 0)$。手算全猜中性的 `WA` 与 `UA`，并对比源域、裸迁移与免重训域内 z-norm 修复后的指标。

$$
\mathrm{WA} = \frac{\sum_{c=1}^{C}\mathrm{TP}_c}{\sum_{c=1}^{C} N_c}, \qquad \mathrm{UA} = \frac{1}{C}\sum_{c=1}^{C}\frac{\mathrm{TP}_c}{N_c} \tag{S11-3}
$$

其中，$C = 4$ 为情感类数，$N_c$ 与 $\mathrm{TP}_c$ 为第 $c$ 类总样本数和预测正确数。

<details><summary>参考解答与数值验算</summary>

全猜中性得 $\mathrm{WA} = 180/330 \approx \mathbf{0.5455}$、$\mathrm{UA} = 1/4 = \mathbf{0.2500}$。源域基线 `WA = 0.9152, UA = 0.8875`；仿射偏移裸迁移跌至 `WA = 0.6970, UA = 0.7042`（`UA` 降 **`18.33 pp`**）；域内 z-norm 精确抵消线性偏移，免重训恢复至 **`WA = 0.9152, UA = 0.8819`**。

</details>

**易错点**：不平衡情感语料上只看 `WA` 会被多数类中性掩盖少数类坍塌，评测必须并列汇报 `UA`（连续效价/唤醒度另配 `CCC`）。

---

<a id="e11-04"></a>

### E11-04：构音障碍元音空间面积塌缩、FCR 抬升与 30 秒截断审计

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E20-02 --trace`

**题干**：健康三元音 `/a/(730,1090), /i/(270,2290), /u/(300,870)`（`Hz`）与构音障碍 `/a/(580,1260), /i/(380,1790), /u/(400,1140)`，求两者 `VSA`、塌缩率与 `FCR`，并对比 `35` 词句在 `140 WPM` 与 `48 WPM` 下的时长及 `30 s` 窗截断比。

$$
\mathrm{VSA} = \frac{1}{2}\left|F_{1,a}(F_{2,i}-F_{2,u}) + F_{1,i}(F_{2,u}-F_{2,a}) + F_{1,u}(F_{2,a}-F_{2,i})\right|, \qquad \mathrm{FCR} = \frac{F_{2,u}+F_{2,a}+F_{1,i}+F_{1,u}}{F_{2,i}+F_{1,a}} \tag{S11-4}
$$

其中，$F_{1,v}, F_{2,v}$ 为元音 $v \in \{\mathrm{a},\mathrm{i},\mathrm{u}\}$ 的第一、第二共振峰频率（`Hz`）。

<details><summary>参考解答与数值验算</summary>

健康态 `VSA = 308,600.0 Hz^2`、`FCR = 0.8377`；构音障碍态 `VSA = 59,700.0 Hz^2`（塌缩 **`80.65%`**）、`FCR = 1.3418`（三点重合退化时精确得 `VSA = 0, FCR = 2.0`）。`140 WPM` 需 `15.0 s`；`48 WPM` 需 **`43.75 s`**，硬切 `30 s` 直接丢弃 **`31.43%`** 句尾。

</details>

**易错点**：对临床慢语速患者套用通用 `30 s` 固定切片与激进静音端点会腰斩句尾，造成严重的语义与情感截断。

---

<a id="e11-05"></a>

### E11-05：`80 ms` 因果流式 ECoG 脑机语音 vs. 整句缓存端到端延迟预算

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E20-05 --trace`

**题干**：皮层脑电系统固定后段含编码 `28 ms`、换能 `22 ms`、声码 `45 ms` 与播放缓冲 `35 ms`。对比 `80 ms` 流式、`500 ms` 滑窗与 `3,500 ms` 整句批处理的首音延迟、提速倍数及 `80 ms` 串行 $\mathrm{RTF}_{\mathrm{causal}}$。

$$
L_{\mathrm{E2E}} = T_{\mathrm{chunk}} + t_{\mathrm{enc}} + t_{\mathrm{trans}} + t_{\mathrm{voc}} + t_{\mathrm{play}}, \qquad \mathrm{RTF}_{\mathrm{causal}} = \frac{t_{\mathrm{enc}} + t_{\mathrm{trans}} + t_{\mathrm{voc}}}{D_{\mathrm{hop}}} \tag{S11-5}
$$

其中，$T_{\mathrm{chunk}}$ 为首块采集等待，$D_{\mathrm{hop}}$ 为稳态帧移，$t_{\mathrm{enc}}, t_{\mathrm{trans}}, t_{\mathrm{voc}}, t_{\mathrm{play}}$ 为各后段模块耗时。

<details><summary>参考解答与数值验算</summary>

固定后段总耗时 **`130.0 ms`**。整句批处理首音 **`3,630.0 ms`**（`726.0×` 助听器 `5 ms` 红线）；`500 ms` 滑窗 `630.0 ms`（提速 `5.76×`）；`80 ms` 因果流式 **`210.0 ms`**（提速 **`17.29×`**，`42.0×` 助听器红线）。串行 $\mathrm{RTF}_{\mathrm{causal}} = 95/80 = \mathbf{1.1875} > 1$，需三级流水线并行（最慢级 `45 ms < 80 ms` 即可无积压）。

</details>

**易错点**：流式 `RTF` 分母只能取稳态帧移 `80 ms`；串行 `RTF > 1` 只要最慢单级小于帧移即可靠流水线并行稳态运行。

---

<a id="e11-06"></a>

### E11-06：`SD-Eval` 四维副语言纯文本转写信息损毁校验

**题型**：T1 热身 · 信息审计 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E11-06 --trace`

**题干**：`SD-Eval` 四维（情感、口音、年龄、环境）各含 4 均衡类（每维 `2.0 bits`，共 `8.0 bits`），干净纯文本转写依次仅保留 `0.20 / 0.05 / 0.10 / 0.00 bits`。求总留存比特、留存率与信息损毁率。

<details><summary>参考解答与数值验算</summary>

总留存 `0.35 bits`（环境维 `0.00 bits` 彻底丢失），留存率 **`4.375%`**，信息损毁率高达 **`95.625%`**（`majority_destroyed = True`）。

</details>

**易错点**：汇报 `SD-Eval` 实测成绩时须区分其 `7,303` 句 / `8.76 h` 测试集与 `1,052.72 h` 训练集口径，避免张冠李戴。

---

<a id="e11-07"></a>

### E11-07：`VERA` 语音税与韵律消歧音频红利分解校验

**题型**：T2 推导 · 对比分解 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E11-07 --trace`

**题干**：三项任务 `(文本, 语音)` 准确率分别为 `factual_qa (0.86, 0.78)`、`multi_step_math (0.82, 0.69)`、`prosody_disambiguation (0.50, 0.84)`。计算各项语音税（文本减语音，单位 `pp`）、认知平均语音税与韵律消歧音频红利。

$$
\mathrm{Tax}_k = 100\left(A_{\mathrm{text},k} - A_{\mathrm{speech},k}\right), \qquad \mathrm{Bonus}_{\mathrm{prosody}} = -\mathrm{Tax}_{\mathrm{prosody}} \tag{S11-6}
$$

其中，$A_{\mathrm{text},k}$ 与 $A_{\mathrm{speech},k}$ 为第 $k$ 任务文本与语音准确率，$\mathrm{Tax}_k$ 正值表语音掉智、负值表音频优势。

<details><summary>参考解答与数值验算</summary>

`factual_qa` 语音税 **`+8.0 pp`**、`multi_step_math` **`+13.0 pp`**，认知平均语音税 **`+10.5 pp`**；`prosody_disambiguation` 语音税 **`-34.0 pp`**，对应韵律音频红利 **`+34.0 pp`**（`audio_beats_text_on_prosody = True`）。

</details>

**易错点**：把纯逻辑推理与韵律消歧混算单一总均分会互相抵消信号，评测报告必须把认知税与声学红利分项披露。

---

<a id="e11-08"></a>

### E11-08：数据处理不等式 DPI 反讽信息损失闭式计算（`81.13%`）

**题型**：T2 推导 · 闭式计算 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E11-08 --trace`

**题干**：在均衡二元意图 $H(Y) = 1.0\ \mathrm{bit}$、反讽率 $p_{\mathrm{irony}} = 0.25$ 的无噪纯文本瓶颈下，闭式计算 $H(Y \mid T)$、$I(Y; T)$ 与信息损失占比，并与 `E11-01` 互验。

$$
H(Y \mid T) = -\left[p_{\mathrm{irony}}\log_2 p_{\mathrm{irony}} + (1-p_{\mathrm{irony}})\log_2(1-p_{\mathrm{irony}})\right], \qquad \mathrm{Loss\%} = 100\left(1 - \frac{H(Y)-H(Y \mid T)}{H(Y)}\right) \tag{S11-7}
$$

其中，$T$ 为仅含字面词的转写输出，$H(Y \mid T)$ 为已知文字后真实意图的剩余不确定性（`bits`）。

<details><summary>参考解答与数值验算</summary>

$H(Y \mid T) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) = \mathbf{0.811278\ \mathrm{bits}}$，$I(Y; T) = 1.0 - 0.811278 = \mathbf{0.188722\ \mathrm{bits}}$，信息损失精确为 **`81.13%`**。

</details>

**易错点**：不要把自然对数 $\ln$ 混入以 `1.0 bit` 计量的等式，混用 `nats` 与 `bits` 会把损失率错算为 `43.8%`。

---

<a id="e11-09"></a>

### E11-09：说话人基频 $f_0$ 跨性别 z-norm 归一化消偏验证

**题型**：T3 实验 · 统计消偏 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E11-09 --trace`

**题干**：男声基频 `[110, 115, 120, 125, 130] Hz`、女声基频 `[200, 210, 220, 230, 240] Hz`（同情绪弧线）。计算归一化前均值差与各自个体级 z-norm 后的均值、标准差及男女声标准分最大绝对差。

$$
z_{s,t} = \frac{f_{0,s,t} - \mu_s}{\sigma_s} \tag{S11-8}
$$

其中，$f_{0,s,t}$ 为说话人 $s$ 第 $t$ 帧基频（`Hz`），$\mu_s, \sigma_s$ 为该说话人自身基频均值与标准差，$z_{s,t}$ 为消偏后的相对唤醒分数。

<details><summary>参考解答与数值验算</summary>

归一化前跨性别均值差高达 **`100.0 Hz`**（`220` 对 `120 Hz`）；个体 z-norm 后两者均值均为 **`0.0`**、标准差均为 **`1.0`**，逐点标准分完全重合（`cross_speaker_z_max_diff = 0.0`，`physiological_bias_removed = True`）。

</details>

**易错点**：通话前 `1～2 s` 冷启动期样本过少直接除个体标准差会放大噪声，工程上应先以性别先验做贝叶斯收缩平滑再过渡到在线统计。

---

<a id="e11-10"></a>

### E11-10：ASA 四轨解耦表征正交性与情感-说话人串扰检定

**题型**：T3 实验 · 矩阵正交审计 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E11-10 --trace`

**题干**：在四轨（内容、说话人、情感、环境）单位化基矩阵 $\mathbf{Q} \in \mathbb{R}^{4\times 4}$ 上以 Gram 矩阵最大非对角元素绝对值度量串扰（告警阈值 `0.15`），对比理想正交基 $\mathbf{I}_4$ 与情感轨含 `0.35` 说话人泄漏的矩阵 $\mathbf{Q}_{\mathrm{leaky}}$。

$$
\mathbf{G} = \mathbf{Q}\mathbf{Q}^\top, \qquad c_{\max} = \max_{i \ne j}\left|G_{ij}\right| \tag{S11-9}
$$

其中，$\mathbf{Q}$ 的每行对应一条表征轨的单位方向向量，$\mathbf{G}$ 为四轨余弦相关 Gram 矩阵，$c_{\max}$ 为最大跨轨串扰幅度。

<details><summary>参考解答与数值验算</summary>

理想四轨正交基最大串扰 **`0.0`**；当情感轨（第 3 行 `[0, 0.35, 0.93675, 0]`）向说话人轨泄漏 `0.35` 分量时，最大非对角相关飙升至 **`0.35 > 0.15`**，立即触发串扰警报（`crosstalk_alarm_triggered = True`）。

</details>

**易错点**：用 InfoNCE 互信息下界做最小化去耦不能保证真实互信息下降，阻断情感-内容或情感-说话人串扰必须最小化 CLUB 等互信息上界。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e11-01`（有噪信道互信息比值）**：承接 `E11-01` 结果，在 $\epsilon_a = 0.10, \epsilon_w = 0.05$ 下声学信道 $I(Y;X) \approx 0.601017\ \mathrm{bit}$ 约为纯文本转写信道 $I(Y;\hat{W}) \approx 0.151452\ \mathrm{bit}$ 的 **`3.97×`**；需明确 `81.13%` 是均衡二元合成信道在 `25%` 反讽率下的理论互信息损失界，不可直接等同于真实对话准确率跌幅。
- **`q-e11-02`（跨性别基频排序反转与冷启动收缩）**：归一化前男声激动 `130 Hz` 仍显著低于女声低落 `180 Hz`，易被全局阈值误判为女声更激动；经个体 z-norm 后男声 $z_A = (130 - 100)/10 = \mathbf{+3.0}$、女声 $z_B = (180 - 220)/20 = \mathbf{-2.0}$，排序立刻反转恢复真实唤醒度。对刚接通 `1.2 s` 的冷启动通话，应采用性别/声道先验与在线观测的贝叶斯加权收缩估计，随有效语音累积再平滑过渡到纯个体统计。
- **`q-e11-03`（反讽劫持临界与 CLUB 上界）**：由 $(1 - \alpha^*)\Delta_a = \alpha^*\Delta_t$ 与 $\Delta_a = 1, \Delta_t = 3$ 得临界文本权重 $\alpha^* = 1/(1 + 3) = \mathbf{0.25}$；当 $\alpha = 0.30$ 时融合净分 $(1 - 0.30)\times 1 - 0.30 \times 3 = \mathbf{-0.20 < 0}$，说明模型已被字面文本劫持翻盘。`SECap` 采用 CLUB 而非 InfoNCE，是因为 InfoNCE 为互信息下界，压低下界无法保证真实互信息缩小；CLUB 构造可微互信息上界，内层先收紧辅助分布 $q_\psi$，外层再最小化上界实现有效去耦。
- **`q-e11-04`（`90:10` 不平衡、CCC 偏置跌落与口径核查）**：全猜中性时 `WA = 90/100 = 90.0%`，而 `UA = (1.0 + 0.0)/2 = 50.0%` 立即暴露愤怒类全灭。连续唤醒度存在均值偏移 `0.5`（$\rho = 1.0, \sigma_y = \sigma_{\hat{y}} = 0.5$）时，$\mathrm{CCC} = (2\times 1.0\times 0.5\times 0.5)/(0.25 + 0.25 + 0.25) = \mathbf{2/3 \approx 0.6667}$，相对完美相关 `1.0` 跌落 **`0.3333`**。汇报成绩前须核查两项口径：`emotion2vec` 需区分 `262 h` 原基座与 `4 万 h` `emotion2vec+`，`SD-Eval` 需区分 `7,303` 句 / `8.76 h` 测试集与 `1,052.72 h` 训练集。
- **`q-e11-05`（四轨重叠度与 `Diarization Swap` 三链污染）**：抢话段 `[3.0, 5.2] s` 与火警段 `[3.2, 5.8] s` 交集为 `[3.2, 5.2] s`（长 `2.0 s`）、并集为 `[3.0, 5.8] s`（长 `2.8 s`），跨轨时间重叠度 $\mathrm{IoU}_{\mathrm{ovl}} = 2.0 / 2.8 = \mathbf{5/7 \approx 0.7143}$。一旦发生 `Diarization Swap`，不仅说话人身份张冠李戴，还会错套对方历史基频均值 $\mu_s$ 扭曲 z-norm 情绪得分，并进一步把紧急抢话误归给非目标角色，级联污染下游对话决策。

</details>
