# DM-RSI generation 2 failure audit

本报告由落盘轨迹、registry、prediction/data-program/knowledge 库自动生成。

## 1. Plan and outcome

- generation: 2
- mode: `shared_target`
- tracks: [('T0', 'W003')]
- assignments: {'D': 'T0', 'U': 'T0', 'E': 'T0', 'V': 'T0'}
- selection status: **no_improvement**
- promoted: **None**
- best new for diagnostics: **W003**
- champion: **W003**

## 2. Expert behaviour

| expert | decisions | errors | tools |
|---|---:|---:|---|
| D | 5 | 1 | inspect_model:1, list_cases:1, register_data_program:1, run_research_program:5 |
| E | 12 | 1 | compare_versions:2, evaluate_candidate:1, freeze_prediction:3, history:1, inspect_model:4, list_cases:3, list_data_programs:1, list_evaluations:4, list_knowledge:2, prediction_status:4, read_program_log:4, read_tensor:6, read_transcript:3, run_research_program:4, search_knowledge:1, submit_knowledge:1, submit_replacements:2, trace_case:3 |
| U | 4 | 1 | compare_versions:2, history:1, inspect_model:2, list_cases:4, list_claims:1, list_data_programs:2, list_knowledge:1, read_tensor:4, trace_case:3 |
| V | 16 | 0 | compare_versions:6, history:4, inspect_model:3, list_claims:1, list_data_programs:6, list_episodes:6, list_evaluations:11, list_knowledge:6, prediction_status:18, read_data_artifact:3, read_data_program:1, read_program_log:4, read_tensor:9, submit_knowledge:14 |

> Legacy audit: candidate rows include all historical versions; `best_new_for_diagnostics` is a reconstruction, not a new candidate. Trace calls in this generation predate the coordinate/identity fixes, so their old observations are not automatically valid.

### Handoff gaps

- **U**: submit or revise mechanism knowledge

## 3. Information transfer

### Data programs

- **1 case_mechanism_index_v1.0.0_requires_review** status=requires_review parent=None author=Astra-D files=['case_index_v1.jsonl', 'case_mechanism_index_v1.py', 'error_control_pairs_v1.jsonl', 'gt_object_index_v1.jsonl', 'metadata_v1.json', 'module_queries_v1.json', 'strata_v1.json', 'validation_v1.json']

### Knowledge

- **K1 [experimental]** author=Astra-V confidence=0.97: parent_increment_audit_v1.0.1：固定128图记录中，W003的Precision/Recall为0.7650727651/0.8578088578。父模型为W003的W008两项相同，新增整体P/R收益为零；W009两项为0.7484407484/0.8391608392，相对父模型分别下降0.0166320166/0.0186480186。不能将相对W000的旧收益计为子候选增量。结果与尺寸保留对照的解析假设相容，但不足以证明原错误由尺寸不足造成，也不能证明对象级结果等价或各类别、尺度均无损。此前提交失败，本次为重试，不宣称已经入库。

### Independent predictions

- none

## 4. Candidates and promotion

| version | parent | P | R | vs parent | vs W000 | vs global | duplicate | independent | eligible | reasons |
|---|---|---:|---:|---|---|---|---|---|---|---|
| W008 | W003 | 0.7650727650727651 | 0.8578088578088578 | {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'map50': 0.0, 'map50_95': -9.246669811691088e-05} | {'precision': 0.016632016632016633, 'recall': 0.018648018648018683, 'f1': 0.01758241758241763, 'map50': 0.025892674105917446, 'map50_95': -0.054293483532032116} | {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'map50': 0.0, 'map50_95': -9.246669811691088e-05} | W007 | False | False | ['duplicate_of:W007', 'does_not_dominate_parent', 'does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W007 | W000 | 0.7650727650727651 | 0.8578088578088578 | {'precision': 0.016632016632016633, 'recall': 0.018648018648018683, 'f1': 0.01758241758241763, 'map50': 0.025892674105917446, 'map50_95': -0.054293483532032116} | {'precision': 0.016632016632016633, 'recall': 0.018648018648018683, 'f1': 0.01758241758241763, 'map50': 0.025892674105917446, 'map50_95': -0.054293483532032116} | {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'map50': 0.0, 'map50_95': -9.246669811691088e-05} | W008 | False | False | ['duplicate_of:W008', 'does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W003 | W000 | 0.7650727650727651 | 0.8578088578088578 | {'precision': 0.016632016632016633, 'recall': 0.018648018648018683, 'f1': 0.01758241758241763, 'map50': 0.025892674105917446, 'map50_95': -0.054201016833915205} | {'precision': 0.016632016632016633, 'recall': 0.018648018648018683, 'f1': 0.01758241758241763, 'map50': 0.025892674105917446, 'map50_95': -0.054201016833915205} | {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'map50': 0.0, 'map50_95': 0.0} | None | False | False | ['does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W006 | W000 | 0.762993762993763 | 0.8554778554778555 | {'precision': 0.014553014553014498, 'recall': 0.01631701631701632, 'f1': 0.015384615384615441, 'map50': 0.02558868458085861} | {'precision': 0.014553014553014498, 'recall': 0.01631701631701632, 'f1': 0.015384615384615441, 'map50': 0.02558868458085861} | {'precision': -0.0020790020790021346, 'recall': -0.002331002331002363, 'f1': -0.00219780219780219, 'map50': -0.00030398952505883425} | None | False | False | ['does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W005 | W000 | 0.762993762993763 | 0.8554778554778555 | {'precision': 0.014553014553014498, 'recall': 0.01631701631701632, 'f1': 0.015384615384615441, 'map50': 0.022822799690587536} | {'precision': 0.014553014553014498, 'recall': 0.01631701631701632, 'f1': 0.015384615384615441, 'map50': 0.022822799690587536} | {'precision': -0.0020790020790021346, 'recall': -0.002331002331002363, 'f1': -0.00219780219780219, 'map50': -0.0030698744153299096} | None | False | False | ['does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W002 | W000 | 0.760914760914761 | 0.8531468531468531 | {'precision': 0.012474012474012475, 'recall': 0.013986013986013957, 'f1': 0.013186813186813251, 'map50': 0.02311283093273886} | {'precision': 0.012474012474012475, 'recall': 0.013986013986013957, 'f1': 0.013186813186813251, 'map50': 0.02311283093273886} | {'precision': -0.004158004158004158, 'recall': -0.004662004662004726, 'f1': -0.00439560439560438, 'map50': -0.0027798431731785866} | None | False | False | ['does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W001 | W000 | 0.7525987525987526 | 0.8438228438228438 | {'precision': 0.004158004158004158, 'recall': 0.004662004662004615, 'f1': 0.00439560439560438, 'map50': 0.0019045860410537019} | {'precision': 0.004158004158004158, 'recall': 0.004662004662004615, 'f1': 0.00439560439560438, 'map50': 0.0019045860410537019} | {'precision': -0.012474012474012475, 'recall': -0.013986013986014068, 'f1': -0.013186813186813251, 'map50': -0.023988088064863744} | None | False | False | ['does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W004 | W000 | 0.7505197505197505 | 0.8414918414918415 | {'precision': 0.0020790020790020236, 'recall': 0.002331002331002363, 'f1': 0.00219780219780219, 'map50': 0.01816815775227687} | {'precision': 0.0020790020790020236, 'recall': 0.002331002331002363, 'f1': 0.00219780219780219, 'map50': 0.01816815775227687} | {'precision': -0.01455301455301461, 'recall': -0.01631701631701632, 'f1': -0.015384615384615441, 'map50': -0.007724516353640576} | None | False | False | ['does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W009 | W003 | 0.7484407484407485 | 0.8391608391608392 | {'precision': -0.016632016632016633, 'recall': -0.018648018648018683, 'f1': -0.01758241758241763, 'map50': -0.025892674105917446, 'map50_95': 0.05401411562216307} | {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'map50': 0.0, 'map50_95': -0.00018690121175213292} | {'precision': -0.016632016632016633, 'recall': -0.018648018648018683, 'f1': -0.01758241758241763, 'map50': -0.025892674105917446, 'map50_95': 0.05401411562216307} | None | False | False | ['does_not_dominate_parent', 'does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |
| W000 | None | 0.7484407484407485 | 0.8391608391608392 | {} | {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'map50': 0.0, 'map50_95': 0.0} | {'precision': -0.016632016632016633, 'recall': -0.018648018648018683, 'f1': -0.01758241758241763, 'map50': -0.025892674105917446, 'map50_95': 0.054201016833915205} | None | False | False | ['does_not_dominate_parent', 'does_not_dominate_global_best', 'no_independent_prediction_before_actual'] |

## 5. Trace and coordinate integrity

- trace/intervention journal events: 0
- trace_case calls by expert: {'D': 0, 'U': 3, 'E': 3, 'V': 0}

## 6. Confirmed / possible / insufficient

### Confirmed by this generation

- 专家决策、工具调用、候选、预测和预算来自真实落盘记录；本报告不把 mock 当 Astra。
- 模型选择使用真实父模型和固定 128 图协议；全量结果仅作诊断。
- 候选晋升要求 P/R 同时不劣于父模型和全局最佳；近重复候选被标记。

### Confirmed implementation defects (fixed in V2)

- 旧 `dm_rsi.py` 按岗位裁剪工具：U 不能提交候选，V 不能跑研究程序，E 只被要求改权重。
- 旧 `configs/dm_rsi.yaml` 把 D/U/E/V 的父模型写死；没有接回 Astra 自主 plan。
- 旧编排固定 `phase1/1b/2/3` 串行，四路并发没有用于权重研究。
- 旧 `trace_case`/`case_intervention` 使用 `predictions[0]`，实际只读取第一个检测行；    现已改为读取完整检测列表，并真实前向验证 300/300 行映射。
- 旧 `case_intervention` 前后各自重新选择最大 IoU 候选，可能比较两个不同目标；    现优先按解码前 anchor/level/cell 追踪，无法确认时标记歧义。
- 旧 `DataProgramStore.artifact_path` 的 artifact 存在性检查写反，    多个文件时会误报 Unknown artifact；已修复并加测试。
- 旧 `best_new_candidate` 只按本轮 `precision + recall` 选新候选，可能强选低于父模型/历史最佳的模型。
- 旧 V 没有独立预测存储，只做事后审计；现按 `(version, author)` 保存并记录 `before_actual`。
- 旧数据程序的 `map50_95` 与全量 `map50_95` 混在同一字段；现分开 `map50_95_128` 与 `full_map50_95`。

### Possible

- 本轮性能是否超过历史最佳，取决于候选是否真正同时提升 P/R；没有晋升时不得声称进步。
- 数据程序是否改善诊断，需要后续同任务对照，不以 artifact 数量判断。

### Insufficient evidence

- 未运行的候选、未验证的数据程序、未完成的严格盲测，均不足以证明机制或迁移能力。
- 时间戳只能证明预测记录先后，不能单独证明没有提前看到答案；严格测试需要宿主隔离。

## 7. V2 fixes applied

- 四专家共享完整工具集，通过 `research_action` 路由额外动作，保持 ≤32 工具。
- Astra 提交多 track 计划；target 必须真实评测；允许退化/控制分支并记录理由。
- 独立预测按 (version, author) 存储，并记录 `before_actual`。
- 候选选择分离 Champion / Research Population / Failed Archive；允许无晋升。
- trace/intervention 返回解码前 anchor/level/cell 身份；Top-K 重排时标记歧义。
- 数据程序支持 lineage、validation 状态和按需挂载。

## 8. Evidence paths

- trajectory: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/trajectory.jsonl`
- handoff audit: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/handoff-audit-g2.json`
- selection: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/selection-g2.json`
- audit json: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/audit-g2.json`

