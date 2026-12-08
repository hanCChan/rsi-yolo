# DM-RSI Generation 2 — Session Audit & Fix Report

**日期**: 2026-12-04  
**champion**: W003（未变）  
**全量评价版本**: W010（α=1.0）、W011（α=0.9 受控）

---

## 1. 本次会话完成的工作

### 1.1 W011（α=0.9）全量评价

W010 的方向分析预测：缩小幅值到 α=0.9 可去掉 21 FP、保留 2 TP。
W011 全量 13,356 张结果与预测完全一致：

| 版本 | TP | FP | FN | P (micro) | R (micro) | mAP50-95 |
|---|---|---|---|---|---|---|
| W003 | 37,678 | 12,252 | 5,696 | 0.7547 | 0.8686 | 0.5413 |
| W010 | 37,676 | 12,229 | 5,698 | 0.7549 | 0.8686 | 0.5413 |
| W011 | **37,678** | **12,231** | **5,696** | **0.7549** | **0.8687** | **0.5413** |

线性尾部近似精确到个位数。运行时间 244s，4×GPU A100。

**关键发现 — 固定 128 图盲区**：W011 的 21 个 FP 全部在 class-11 置信度 0.200–0.254 尾部，该区间在 128 张子集中密度极低，导致 W011 在 128 图 Pareto 上与 W003 完全相同。现行 128 图协议对只影响低置信度尾部的编辑结构性不可见。

W011 状态：host-control，`dm_generation=control`，不进入 generation-2 选择。
档案：`dm-rsi/provenance/W011.json`，`dm-rsi/full-eval-W011.json`。

### 1.2 dm_rsi.py — AP 报告支持（任务 #2）

修改三处：

**`build_metric_lookup`**：读取 `full-eval-W*.json` 时，解析 `per_class` 数组，提取 `per_class_ap50`、`per_class_ap50_95`、`per_class_names` 写入 metric 记录（`ap50=null` 的类跳过）。

**`collaboration_board`**：新增 `ap_table`（版本 → map50/map50_95/per_class AP），供专家在每步骤开始前看到全局 AP 格局；新增 `budget_remaining`。

**`domain_context`**：新增 `ap_summary`（同 ap_table），进入每步骤的紧凑上下文。

**`write_report`**：中间报告新增 per-class AP 明细表（class / name / instances / AP50 / AP50-95），以及 "AP summary across evaluated versions"（worst-5 AP50 类）。

测试：新增 `MetricLookupAPTests`，覆盖 per_class 解析、null 跳过、names 映射。151 tests pass。

### 1.3 专家 Prompt 更新（任务 #3）

**dm_editor.md**：新增"方向与幅值"节，包含：
- TP/FP Δlogit 分布可分性检验要求（先于幅值扫描）；
- 固定 128 盲区说明；
- top-k 类别重排副作用报告要求；
- 研究范围扩展到 neck/backbone，协作板的 `ap_summary` 说明。

**dm_mechanism.md**：新增"研究范围"节，包含：
- 方向可分性为核心概念；
- 固定 128 盲区；
- mAP50-95 差距说明（W003=0.5413 vs W000=0.5955）；
- `ap_summary` 读取说明。

**dm_data.md**：数据程序任务中新增低置信度区间（0.2–0.3）和 AP50-95 差距最大类别的诊断队列要求；协作板 `ap_summary` 说明。

**dm_critic.md**：新增"方向可分性核验"节，包含：
- TP Δlogit 百分位检验方法；
- 幅值扫描与方向可分性的区别；
- 固定 128 盲区与独立预测的配合；
- 跨层多尺度副作用检查；
- AP50-95 变化方向检查点。

**dm_plan.md**：新增"已知未解决问题"节：
- mAP50-95 差距（要求新一代至少有一条 track 研究定位质量）；
- 固定 128 盲区（要求影响低置信尾部的机制明确说明需要全量评价）；
- W010/W011 的已知局限（禁止重复 class-11 同行投影，除非有新可分性证据）。

---

## 2. 存档位置

| 文件 | 内容 |
|---|---|
| `dm-rsi/diagnostics/W010_DIRECTION.md` | W010 方向诊断报告（已补 Section 8：W011 确认） |
| `dm-rsi/diagnostics/w010_lost_detections.json` | 25 个消失检测明细 |
| `dm-rsi/diagnostics/w010_tail_features.json` | 25/25 特征测量 |
| `diagnostics/w010_tail_features.py` | 特征提取脚本 |
| `dm-rsi/provenance/W010.json` | W010 来源记录 |
| `dm-rsi/provenance/W011.json` | W011 受控实验记录 |
| `dm-rsi/full-eval-W011.json` | W011 全量评价结果 |
| `dm-rsi/selection-g2.json` (revision 2) | generation-2 选择（W010 rejected） |
| `dm-rsi/selections/generation-2/revision-{1,2}.json` | 历史修订归档 |

---

## 3. 未解决问题

| 问题 | 状态 |
|---|---|
| mAP50-95 差距（W003=0.5413 vs W000=0.5955，-0.054） | 未解决；需要下一代研究定位质量 |
| 固定 128 图 Pareto 盲区（低置信尾部不可见） | 已文档化；未修改 Pareto 协议 |
| chexin 脚本配置误匹配（model=14w_part 但 output=16w_arrange） | 已识别，未修复 |
| Astra 自主完整闭环（W010 需宿主修复 archive shape） | 未实现完整自主；W011 host-only |

---

## 4. generation-3 建议

下一代 `dm_rsi.py plan` 时，planner 应看到本报告的结论：

1. 至少一条 track 研究 **定位质量**：neck/backbone 特征、回归输出、候选选择（mAP50-95 差距的根因）。
2. 分类头方向编辑如要继续，优先研究其他类别或其他尺度（P3/P5），并先做 Δlogit 分布可分性检验。
3. 如果机制假设预测改进在低置信度尾部，计划全量评价，不依赖 128 图判断。
