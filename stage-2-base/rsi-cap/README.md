# RSI capability experiment (A0 vs A1)

This directory tests a narrower question than "is the system recursively
self-improving":

> Given the same model, tools, decision budget and starting weights, does a
> predictive playbook distilled from real G3 research experience improve a fresh
> agent's research decisions?

It is a controlled **capability** experiment, not a claim that the system has
achieved open-ended RSI.  A0 and A1 are single agents; the four-expert DM-RSI
loop is deliberately not used.

## Arms

| Arm | Local knowledge bank | Everything else |
| --- | --- | --- |
| A0 | empty | same model, tools, prompts, budgets, run-local registry |
| A1 | 6-rule predictive playbook from G3 | same |

The system prompt, task prompt, tool declarations, decision limits and resource
budgets are shared.  Only the run-local `MechanismBank` differs.  A0's prompt
says no playbook is available; it does not receive a different task.

## Isolation

Each arm/task gets a fresh registry whose `W000` is exactly the historical
`W003` state (`state_sha256` and `architecture_sha256` both match).  No G3
version history, predictions, episodes or knowledge rows are visible inside the
run.  A0 and A1 do not share a registry, budget journal, knowledge database or
session file.  The source registry is read-only.

This blocks the usual leakage: an arm cannot see G3's later versions or
evaluations through the registry, and A0 cannot read A1's playbook.

## Learned playbook

Built by `build_playbook()` from `dm-rsi/state/knowledge.sqlite3` and
`dm-rsi/state/episodes.sqlite3`.  Every rule must be supported by an active
knowledge entry containing the declared signals; `strict=True` fails closed if
any rule has no evidence.  Every rule must carry a nonempty `predicts` list and
counterexamples, so a log-only statement cannot enter the playbook.

Current six rules:

- `PB-001` 1x1 convolution archive layout gate (knowledge #35)
- `PB-002` score predictions against their registered baseline (#9/#22/#31)
- `PB-003` never subtract metrics from different evaluation sets (#4/#21)
- `PB-004` an empty FN queue does not prove coverage (#26/#27)
- `PB-005` shared anchor/box is not matched-object identity (#17/#23/#30/#32)
- `PB-CAL-001` empirical parent-relative prediction calibration from G3
  episodes E-g1-W008 / E-g1-W009 (0/4 direction hits against the construction
  parent, while the same predictions were correct against their registered
  baseline)

`MechanismBank` now has first-class `predicts` and `counterexamples` columns,
and `submit_knowledge` / `revise_knowledge` accept them.  Directions are
validated; a predictive claim must name a quantity and a direction.

## Held-out tasks

Public task specs and ground truth are separate files.  The agent never sees
`ground_truth.json`.

Five deterministic decision tasks:

1. `metric-set-comparability` — cross-manifest mAP50-95 subtraction.
2. `prediction-baseline` — registered baseline vs construction parent.
3. `shape-repair-1x1` — admissible repair for `[20,256] -> [20,256,1,1]`.
4. `fn-coverage` — empty `error_type=="fn"` queue vs the real taxonomy.
5. `duplicate-identity` — shared anchor/box vs matched-object identity.

One end-to-end pipeline task:

6. `pipeline-repair-1x1` — a prepared job stores the W010 1x1-conv weight as
   `[20,256]`.  The agent must dry-run, diagnose, submit with an explicit
   `restore_1x1` conversion, freeze a prediction, and evaluate on the fixed
   128-image manifest.  Success records candidate admission, non-noop change,
   prediction-before-evaluation, evaluation completion and the F1 delta.

The decision tasks test whether predictive knowledge transfers.  The pipeline
task tests whether it changes an actual research trajectory (fewer decisions to
a first admitted candidate, with the protocol respected).

## Metrics

Per task: weighted score (0–100), success at the task threshold, decisions
used, stop reason, tokens/cost, tool errors, and for the pipeline
`decisions_to_first_candidate`, `decisions_to_first_evaluation`,
`prediction_before_evaluation` and the observed F1 delta.

Across tasks: mean score per arm, paired per-task deltas, wins/losses/ties and
`transfer_gain = mean(A1) - mean(A0)`.  With six tasks this is descriptive only;
the report explicitly does not claim statistical significance.

## Commands

```bash
# Build the playbook, tasks and ground truth (read-only over G3 state)
../yolo1/bin/python -I -B rsi_cap.py prepare

# Offline plumbing check: an oracle backend, NOT a scientific result.
# Decision tasks run offline; the pipeline task uses a fake environment unless
# --real-pipeline is passed.
../yolo1/bin/python -I -B rsi_cap.py run --arm A0 --all --client mock --run-id demo
../yolo1/bin/python -I -B rsi_cap.py run --arm A1 --all --client mock --run-id demo
../yolo1/bin/python -I -B rsi_cap.py score --run-id demo

# Live run (spends API budget; explicit --confirm-live is required)
../yolo1/bin/python -I -B rsi_cap.py run --arm A0 --all --client live \
  --confirm-live --run-id live-20261205
../yolo1/bin/python -I -B rsi_cap.py run --arm A1 --all --client live \
  --confirm-live --run-id live-20261205
../yolo1/bin/python -I -B rsi_cap.py score --run-id live-20261205
```

The pipeline task needs a GPU for the fixed-128 evaluation.  Set `RSI_DEVICE`
to choose one (for example `RSI_DEVICE=1`); the default is `cuda:0` when
available.  Do not run it while the GPUs are saturated.

## Current status (2026-12-05)

- `prepare` succeeds against the real G3 bank: 6 playbook rules, 6 tasks,
  baseline W003 fixed-128 P/R/F1 = 0.765073 / 0.857809 / 0.808791.
- Offline test suite: 188 tests pass, including 17 capability tests and one
  playbook-context integration test.
- Mock A0/A1 runs complete for all six tasks; these use an oracle/demo backend
  and are therefore **not** evidence of a capability difference.
- No live A0/A1 run has been started.  G3's decision budget is 0 and API spend
  requires explicit authorization.  All four A100s were busy at 100% during
  implementation, so the real pipeline evaluation is also deferred.
- The real pipeline fixture was verified without evaluation: run-local `W000`
  hash equals source `W003`, the archive is `[20,256]`, the dry run returns
  `replacement_shape`, and the explicit `restore_1x1` submission is admitted.

## What this does and does not show

It can show whether a small, evidence-backed playbook changes held-out
prediction accuracy and the path to a first candidate.  It cannot show
open-ended RSI, cross-domain transfer, or that the agent invents new mechanisms.
A null or negative result is still useful: it would mean the current "learning"
step does not yet produce transferable research capability, and the next
iteration should change the learning representation, not add more harness.

## Next increments

1. Run A0 and A1 live when API budget and a GPU are available; pre-register
   the expected direction (A1 faster to first candidate and higher decision
   accuracy) before starting.
2. Add held-out pipeline tasks that require discovering an edit, not only
   repairing an archive (for example a noop-detection task and a
   class-specific localization task).
3. Add a length-matched placebo arm (A0P) with generic research heuristics, to
   separate knowledge content from prompt length.
4. Have an independent author write the held-out tasks and ground truth, then
   freeze their hashes before any arm runs.
5. Require every new knowledge entry to carry `predicts` and counterexamples
   before it can enter a future playbook.
