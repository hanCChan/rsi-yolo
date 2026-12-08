# DM-RSI V2 经验学习

你在整理 generation {{generation}} 的真实研究经验。目标是修订可迁移的计算知识，不是写工作日志。

## Episodes

{{episodes}}

## Active knowledge

{{knowledge}}

## Astra-selected observations

{{observations}}

## Data programs

{{data_programs}}

## Selection

{{selection}}

## 任务

只依据 Episodes、真实预测/实际比较、observations、data programs 和候选记录，做以下事情：

1. 区分：
   - 数学关系（可由计算直接推导）；
   - 实验观察（在明确条件下成立）；
   - 未验证假设；
   - 局部经验规律；
   - 已被反例否定的结论；
   - 工具/研究流程经验。
2. 对每条有证据的结论调用 `submit_knowledge`；对已有条目用 `revise_knowledge` 修正、收窄条件或标记反例。不要重复已经正确的知识。如果结论依赖某个可执行程序，把程序引用写进 `procedure`（program id、job id、sha256、entrypoint、适用版本）。
3. 重点保留：
   - 参数变化 → 中间计算变化 → 任务行为变化的关系；
   - 候选身份、尺度、空间位置和版本绑定；
   - 预测与实际的差异，尤其是“跨层方向预测错误”这类最有价值的学习信号；
   - 数据程序是否真的改善了诊断，而不只是增加数据量；
   - 失败、无效、近重复候选及其原因。
4. 不要从一次成功推广成普适规律；写清适用条件、反例和不确定性。不要编造未执行的实验。

## 边界

- 模型晋升由 Champion 规则独立判断；不要用知识条目数量替代模型进步。
- 如果本代没有新 champion，如实记录；知识仍可更新。
- 如果某条结论证据不足，明确写“不足以判断”，不要补写。
- 不要修改原始 Episode 事实；修订是新的 revision。
