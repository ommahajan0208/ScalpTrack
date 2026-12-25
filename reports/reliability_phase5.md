# Phase 5 reporting policy

Implemented 2026-12-20. The shared abstention policy and development tooling are
available. Real-data score-family selection, new thresholds and independent
confirmation remain pending the Phase 4 frozen candidate and qualified
development data. No measured accuracy or false-report improvement is claimed.

## Runtime behavior

`decision_policy.decide(scores, ood_result, eligibility, policy)` checks input
eligibility and domain support, OOD similarity, enabled class thresholds, then
ambiguity. Exactly one passing class produces `match`; zero produces `no_match`;
multiple produces `ambiguous`. OOD and unsupported inputs return `ood` and
`unavailable`. Only `match` exposes `predicted_label` and `reported_label`.
Rankings live in `research_ranked_labels` and `research_nearest_label`.
The ambiguous candidate set is alphabetic, without condition-specific guidance.
Healthy reporting stays disabled, including for compatible legacy scorers that
produce a healthy score. The policy emits a decision trace.

The v3 adapter preserves saved score production and numerical thresholds, and
explicitly marks them `v3_legacy_thresholds_research_only`. It applies singleton
abstention in the app and CLI. These old thresholds have not passed TARGET-002;
they are not represented as newly validated policy thresholds. The separate
`legacy_decision` comparator preserves historical highest-accepted behavior.
Existing historical evidence is not regenerated or rewritten.

The runtime policy identity changes to `singleton_abstention_v1`, invalidating
previous session analyses. Active model bytes, old thresholds, configuration and
split membership are preserved. Full-image legacy inference remains research
mode. Crops return classification unavailable until their reporting domain is
supported; measurements and exact cropped-pixel provenance remain available.
Small crops also abstain before embedding.

UI, CLI, JSON, CSV and PNG consume the same result. Non-match records have null
public labels. Exports retain policy rules, historical threshold support (clearly
separate from independent support), score semantics and input identity. Fixed
strong-match cutoffs and global minimum-threshold claims were removed. Empirical
percentiles are not certified conformal values, clinical disease probabilities
or a validated confidence scale.

## Development experiment

`configs/reporting_policy.yaml` is an additive, preregistered Phase 5 definition;
the frozen Phase 3 protocol remains intact. `scripts/develop_reporting_policy.py`
writes intent, source/config/protocol/candidate hashes and manifest identities
before fitting or reading development images. A destination must be new.
The command requires a matching TRAIN-only Phase 4 candidate, and accepts only
frozen validation and separately ingested external-development records. Test
and sealed confirmation images are never opened. Group overlaps fail closed.

Two score families are evaluated: the calibrated Phase 4 head and a rebuilt
legacy MatchScorer. For the latter, a deterministic TRAIN group fold is reserved
for final reference CDF fitting. It is excluded from head fitting and weight
selection. On the remaining TRAIN groups, three-way grouped CV assigns disjoint
head-fit, reference-CDF and weight-selection roles. Similarity weights 0/10/20
are compared by equal-group macro-F1; ties choose the smaller weight. The fixed
logistic recipe uses C=0.03 and the existing class-balanced weighting. Every
allocation and weight result is saved. Reference construction requires enough
independent groups to support these boundaries and otherwise fails.
Self-referenced v3 validation percentiles remain historical evidence and are
excluded from family selection.

For each class/domain the selector evaluates every observed score threshold
and an explicit disabled/null sentinel. Equal-group weights drive precision,
recall and FPR; support counts unique accepted groups. Selection maximizes recall
subject to precision >=0.80, FPR <=0.10 and at least five accepted groups, then
breaks ties by higher precision and higher threshold. Infeasible classes disable
reporting. Complete curves, failed constraints and reasons are persisted.

OOD development uses observed similarities plus a reject-all sentinel. It
maximizes supported-condition retention subject to final singleton negative
false reports <=0.10, then lower negative false reports and higher cutoff.
Each domain requires positive examples, genuine healthy negatives and realistic
non-scalp negatives with source provenance. Missing support or zero possible
retention makes the domain unsupported. Eleven historical generic probes do not
qualify as this support. Full images and reviewed native ROIs have independently
selected thresholds and OOD rules. Crop records require qualified review and
native boxes; subject-linked records keep their existing group/role.

Both families persist per-image scores, similarity, expected labels, groups,
sources, effective ROI/pixel hashes, preprocessing, decision traces and public
verdicts. Reports distinguish pre-OOD candidate-set FPR from final displayed-label
FPR, list enabled/disabled classes, coverage, selective accuracy and negative
source breakdowns. Family selection compares eligible-class macro recall, then
selective accuracy, then favors the simpler calibrated head. These are
development selection estimates, without independent performance guarantees.
If neither family has a supported domain with an enabled class, the run is
`unsupported`. Neither outcome promotes a model. Phase 6 still owns confirmation,
the v4 bundle and active-pointer switching.

## Current evidence and remaining work

`outputs/results/reliability/phase5/preparation_final/` records preparation only.
The Phase 4 qualified-review dependency and real-data candidate run remain
pending. No rights-cleared independent positive/negative or reviewed ROI support
has been added by this implementation. TASK-025, TASK-026 and TASK-028 therefore
have implemented algorithms with real-data comparisons/validation still pending.
TASK-024, TASK-027 and TASK-029 are implemented.

Tests cover decision precedence, disabled classes, deterministic thresholds,
duplicate group weighting, missing/invalid support, both score families,
reference/CV isolation, the command's saved research artifacts, unsupported
domains, all five UI verdicts and app/CLI/JSON/CSV/PNG agreement. Synthetic fixtures
validate algorithms and contracts only. No clinical or generalization claim
follows from these tests.

Verification: **279 tests passed** in the full offline suite with real-model
integration. After the final ingestion/ROI interoperability additions, **39
focused policy, ingestion and UI tests passed**; Ruff passed for all Phase 5
code/tests. An additional **52 final UI/CLI/runtime checks passed**, including
offline real-model integration, after the presentation cleanup.
Baseline bundle, sidecar, metrics, manifest, split and configuration hashes were
checked against the Phase 1 snapshot and remain identical.

Verification commands:

```powershell
.venv/Scripts/python.exe -m pytest --run-model-integration --basetemp=.pytest-phase5-final
.venv/Scripts/python.exe scripts/develop_reporting_policy.py --frozen outputs/results/reliability/phase3/protocol --destination outputs/results/reliability/phase5/preparation_final --prepare-only
```
