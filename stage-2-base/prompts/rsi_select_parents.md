# RSI V1 generation planning

You are selecting the starting population for generation {{generation}}.

You are not running a new candidate search here. Use only real recorded evidence:
evaluated model versions, Mechanism Episodes, knowledge, claims and data views.

## Population

{{population}}

## Active knowledge

{{knowledge}}

## Claims

{{claims}}

## Data views

{{data_views}}

## Required decision

Propose exactly {{workers}} starting researchers. Each must have:

- a real evaluated parent version;
- one track: {{tracks}};
- a rationale that explains why this parent and this question follow from the
  previous generation's successes, failures, counterexamples or unresolved errors;
- one data view that changes what evidence the next generation sees. If no data
  view exists, create one with `propose_data_view` before proposing the plan, and
  attach its id. A data view may select error types/classes and group real cases;
  it must not change ground truth.

You may:
- continue from one improved version with multiple independent questions;
- use several different historical versions;
- keep W000 as a control branch;
- choose a version whose global P/R is not best but whose local mechanism or
  failure evidence is valuable.

If an improved evaluated version exists, do not put every researcher back on
W000. If you do, explain the concrete control value and the unresolved question.

Do not use the already-exposed Pilot-01 holdout as an independent final blind set.
It has participated in feedback. Use it only as a diagnostic; future final
validation needs fresh data.

Call `propose_generation_plan` with the full plan. The host will validate that
every parent exists and has real evaluation evidence. A rejected plan returns the
reason; repair it rather than inventing metrics.
