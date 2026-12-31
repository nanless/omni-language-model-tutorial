# Layer-4 活体生态看板（`ecosystem/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录承载《全模态与语音语言模型教程》的 **Layer-4 活体生态与季更决策看板**（当前数据快照截止 `2026-12-25`），与长期稳定的印刷教材正文（Layer 1）、源码研究手册（Layer 2）及机器证据台账（Layer 3）按信息半衰期解耦。

## 季更看板文档目录（`2026-12-25` 快照）

本目录当前提供三篇独立双语季更长文（连同本入口页共 4 + 4 篇），所有商业报价、生命周期时间线、定量矩阵与四层许可统计均单源锚定 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)，不包含虚构估算，估算参数均显式标注 `[参数估算]`：

| 季更文档 | 核心覆盖范围 | 典型阅读对象 | 更新节奏 |
| --- | --- | --- | --- |
| [`pricing-and-tco.md`](pricing-and-tco.md) | 商业实时语音 API 三轨挂牌价、隐式缓存与 $O(K^2)$ 曲线（含图 52 与图 53）、昼夜潮汐利用率及 `1×A800` / `1×L4` / `2×H100` 自建 TCO 盈亏平衡 | 技术负责人、架构师、成本评估与运维工程师 | 季度刷新（价格大幅异动时即时修订） |
| [`quarterly-selection.md`](quarterly-selection.md) | `2026 Q4` 七大赛道实用选型决策表、基于 `278` 锁定仓的四层开源许可红绿灯（`L01–L29`）与六大常见选型误区 | 算法负责人、语音后端工程师与合规评审人员 | 季度刷新 |
| [`sunset-calendar.md`](sunset-calendar.md) | 全部 `27` 条 API 生命周期通告时间线、已停服归档、`90` 天内退市红警与涨价窗口、现役 GA 端点及五步安全迁移清单 | 线上值班研发、语音网关维护者与架构师 | 月度/季度刷新 |

## 目录边界与出版策略

- **仅在线与仓库发布，不编入印刷 PDF**：本目录聚焦快速演进的商业定价、开源生态脉络、API 退市动态与社区合规状态，服务于 GitHub 仓库检索与静态课程站生态工作台（`ecosystem.html`），不参与 `dist/` 多卷印刷 PDF 编译，从而确保印刷教材不因商业报价或接口下线而迅速过时。
- **日期戳与一手来源约束**：所有生态条目、模型状态、基准动态与价格口径均标注采集日期并锚定一手官方仓库、发布页或技术报告；商业挂牌价、开源实测指标与参数化 TCO 估算严格区分标注，不与 Layer 1 长期稳定原理解释混排。
- **与 `reports/` 证据台账隔离**：本目录仅存放面向读者与课程站的季更可读文档；机器可读的审计基线、快照 JSON 与阶段守恒台账归属根目录 `reports/`（总索引见 [`docs/evidence-review.md`](../docs/evidence-review.md)，当前快照见 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)），可执行的多角度评测配方索引归属 [`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json)。

## 关联入口

- 全书定位与四层架构规范：[`AGENTS.md`](../AGENTS.md)
- `2026-12-25` 商业报价、生命周期与七大榜单快照：[`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)
- 上游 `278` 仓库四层许可锁表：[`codes/chapters/ch00/SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)
- 60 题 16 角度实战评测配方与 CLI 索引：[`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json)
- 文档索引与维护者治理台账：[`docs/README.md`](../docs/README.md)
