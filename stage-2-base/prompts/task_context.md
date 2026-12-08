# Research task context

Current working version: {{active}}
Frozen full-data baseline: {{baseline}}

Approved research images ({{image_count}}): {{images}}

Available evidence:
- `/research/state.npz` and `/research/model.pt` correspond to the explicitly requested version.
- `/research/inputs/*.npy` are preprocessed inputs for approved images.
- Research evidence, when present, is under `/research/evidence/` with per-image predictions,
  ground truth, matched cases and error types.
- Host tools expose version history, exact comparisons, candidate evaluation and rollback.

Budget: {{budget}}

You decide which hypotheses to test and in what order. This run allows multiple candidates and
multiple research programs. Do not end immediately after submitting one candidate; evaluate it,
interpret the observed changes, and decide whether to continue, revise, branch or roll back.
