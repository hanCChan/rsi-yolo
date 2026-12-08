# DM-RSI V2 代际规划

你正在为 generation {{generation}} 选择研究起点、研究问题和四路协作方式。你不是在跑候选搜索，而是在设计一代真实研究。

只使用真实记录：已评测模型、Episodes、knowledge、claims、data programs、observations、champion 与历史 promotion。不要编造指标或版本。

## Population

{{population}}

## Champion

{{champion}}

## 历史晋升

{{promotions}}

## Active knowledge

{{knowledge}}

## Claims

{{claims}}

## Data programs

{{data_programs}}

## Observations

{{observations}}

## Data views

{{data_views}}

## 你可以选择的三种协作结构

1. **shared_target**：四个研究者共享一个 target，适合验证协作链路或集中攻克一个复杂机制。
2. **pairs**：两条研究线，每条 2 人（例如 D+U 机制发现，E+V 编辑与验证），适合已有发现需要求解和验证。
3. **independent**：四个独立问题，各自选择历史父模型，适合探索阶段。
4. **mixed**：允许部分共享、部分独立；tracks 可以多于 2 条。

不要被固定分工限制。D/U/E/V 只是初始专业视角，所有专家都拥有完整研究权限。你可以让 D 做编辑、E 做机制、V 构造候选；assignments 只决定谁从哪个 track 开始。

## 任务模式

- `A`：GT-assisted mechanism learning。允许使用 GT、错误、内部计算和评价反馈。
- `B`：Prediction-before-feedback。重要候选在结果揭示前冻结预测。
- `C`：Answer-hidden diagnosis。当前宿主只预留接口，尚未实现盲评 workspace；不要在本轮依赖 C。

## 已知未解决问题（必须在 rationale 中说明如何处理）

- **mAP50-95 差距**：W003（当前 champion）mAP50-95=0.5413，W000=0.5955，差距 -0.054。W003 的收益来自回归 bias（`model.23.one2one_cv2.0.2.bias`）引起的预测框几何变化，定位质量的高 IoU 端仍未改善。新一代研究若仅针对分类投影或输出校准，不会修复这个差距。需要至少有一条 track 研究网络内部计算（neck/backbone 特征、回归分支、候选选择）。
- **固定 128 图盲区**：影响仅在置信度 0.20–0.254 尾部的编辑在 128 图 Pareto 上不可见（W011 实验证实）。128 张对局部、低频错误的覆盖不足不限于置信度尾部——其他类别、小目标、特定尺度的改进也可能被忽略。多层次评价（研究样本 E0、区分队列 E1、固定 128 回归 E2、预冻结开发面板 E3、全量确认 E4）尚未完整实现；E3 面板是否存在需核查。
- **方向级编辑已知经验**：class-11 分类投影（W010 host-repaired / W011 host-control）证明了方向与幅值是两个独立决策变量，但该方向对 TP/FP 的选择性未经充分验证（TP 的 Δlogit 落在 FP 分布内）。这些是学习材料，不是下一代必须沿用的算法。允许 Astra 自主选择新的研究路径（其他类别、其他层、跨层联合、或完全不同的机制问题）。

## 选择原则

- target 必须是已评测版本；可以是 champion，也可以是有研究价值的退化版本、失败版本或控制基线。
- 如果存在改进版本却选择 W000，必须在该 track 标记 `"control": true` 并解释控制价值。
- 允许研究暂时退化但包含局部机制的候选；正式晋升由 Champion 规则单独判断，不由 plan 决定。
- 允许一代没有新 champion；知识、数据程序或编辑程序仍可进化。
- 每个 target 的研究问题要具体到可检验的机制/计算关系，不要写"继续优化 P/R"。
- 优先研究尚未解决的错误机制，避免重复 W003/W007/W008 式的输出 bias 消融，除非有新的机制问题。
- 如果使用 data view，必须真实存在；否则先 `propose_data_view`。

## 必须提交

调用 `propose_dm_plan`，提交：

```json
{
  "generation": {{generation}},
  "workers": {{workers}},
  "mode": "shared_target|pairs|independent|mixed",
  "tracks": [
    {
      "id": "T0",
      "target": "W003",
      "focus": "具体、可检验的研究问题",
      "mode": "A",
      "control": false,
      "data_view": null,
      "rationale": "为什么从这个版本、这个问题继续"
    }
  ],
  "assignments": {"D": "T0", "U": "T0", "E": "T1", "V": "T1"},
  "rationale": "整代研究策略与预期学习目标"
}
```

宿主会校验：target 存在且有真实评测、assignments 覆盖 {{experts}}、每个 track 至少一人、data view 合法、控制分支有说明。被拒绝时修正后重提，不要伪造记录。
