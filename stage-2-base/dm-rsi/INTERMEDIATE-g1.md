# DM-RSI generation 1

## Plan

- mode: `shared_target`
- tracks: [('T0', 'W003')]
- assignments: {'D': 'T0', 'U': 'T0', 'E': 'T0', 'V': 'T0'}
- rationale: Initial shared-target generation; later generations must use an Astra-authored plan under dm-rsi/plans/.

## Experts

| expert | track | target | decisions |
|---|---|---|---|
| D | T0 | W003 | 12 |
| U | T0 | W003 | 12 |
| E | T0 | W003 | 12 |
| V | T0 | W003 | 12 |

## Handoff gaps

- **E**: create a candidate and freeze a prediction

## Data programs

- **2 case_mechanism_index_v2.0.0** status=unverified parent=1 files=['case_index_v2.jsonl', 'case_mechanism_index_v2.py', 'error_control_pairs_v2.jsonl', 'gt_object_index_v2.jsonl', 'mechanism_queries_v2.json', 'metadata_v2.json', 'prediction_index_v2.jsonl', 'prediction_reference_checks_v2.jsonl', 'strata_v2.json', 'validation_v2.json']
- **1 case_mechanism_index_v1.0.0_requires_review** status=requires_review parent=None files=['case_index_v1.jsonl', 'case_mechanism_index_v1.py', 'error_control_pairs_v1.jsonl', 'gt_object_index_v1.jsonl', 'metadata_v1.json', 'module_queries_v1.json', 'strata_v1.json', 'validation_v1.json']

## Knowledge

- **K1 [experimental]** parent_increment_audit_v1.0.1：固定128图记录中，W003的Precision/Recall为0.7650727651/0.8578088578。父模型为W003的W008两项相同，新增整体P/R收益为零；W009两项为0.7484407484/0.8391608392，相对父模型分别下降0.0166320166/0.0186480186。不能将相对W000的旧收益计为子候选增量。结果与尺寸保留对照的解析假设相容，但不足以证明原错误由尺寸不足造成，也不能证明对象级结果等价或各类别、尺度均无损。此前提交失败，本次为重试，不宣称已经入库。 (author=Astra-V, confidence=0.97)

## Candidates and selection


- status: **no_candidate**
- promoted: **None**
- best new for diagnostics: **None**
- champion: **W003**

## Artifacts

- trajectory: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/trajectory-g1.jsonl`
- selection: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/selection-g1.json`
- handoff audit: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/handoff-audit-g1.json`
- waves: `/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/wave-*-g1.json`

