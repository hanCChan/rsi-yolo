# RSI V1 research task

Generation: {{generation}}
Researcher: {{worker}}
Track: {{track}}
Starting parent version: {{parent}}
Working version: {{active}}

## Track instruction

{{track_instruction}}

The track defines a research question space, not a fixed layer, tensor or method.
You may change direction if the evidence justifies it, but stay inside the
authorized model/data/evaluation boundaries.

## Evidence and evaluation

Approved research images ({{image_count}}): {{images}}

Research evidence is under `/research/evidence/` (ground truth, predictions,
matched cases and error types). `/research/state.npz` and `/research/model.pt`
correspond to the version you explicitly request. The fixed development
evaluation set has {{eval_images}} images; every candidate evaluation uses exactly
that set.

W000 fixed-subset baseline: P={{baseline_precision}}, R={{baseline_recall}},
F1={{baseline_f1}}, mAP50={{baseline_map50}}. Compare candidate deltas to this
subset baseline, not to the full-data Stage-1 number.

## Shared research state

Data view (which real evidence this generation sees):
{{data_view}}

Open claims:
{{claims}}

Mechanism knowledge (active, highest confidence):
{{knowledge}}

## Budget and gates

Global remaining budget: {{budget}}

Before `evaluate_candidate` or `compare_candidate_errors`, call
`freeze_prediction(version, prediction)`. The evaluation gate rejects candidates
without a frozen prediction. After the real result, call `prediction_status` and
compare. You may submit reusable knowledge with `submit_knowledge`; cite real
version or episode evidence. If a finding is layer- or module-specific, store the
exact module names in `conditions.modules` so later researchers can retrieve it
with `search_knowledge(module=...)`. Use `claim_research` before starting a new topic so
other researchers can see it.

Do not end immediately after one candidate. Evaluate, interpret, revise the
hypothesis, and decide whether to continue, branch, inherit, combine or roll back.
