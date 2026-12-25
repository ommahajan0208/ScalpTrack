# Reliability plan: implementation and release evidence

Phase 6 release software is implemented. The active legacy v3 model is retained.
There is no frozen real-data Phase 4/5 candidate, completed qualified label review,
or independent confirmation set. The Phase 6 release has no independently confirmed performance gain or newly validated thresholds. A later regrouped experiment improved internal top-label macro-F1 from 0.4355 to 0.5008. Its standalone predictor has no release reporting policy. [Regrouped results](corpus_regroup/results.md) Candidate historical/confirmation evaluations
were not run. No active pointer was created and no model was promoted.

2026-12-21 experimental follow-up: a separate [source-study and fixed-geometry
comparison report](reliability_experimental_20261221.md) records autonomous public
SCIN acquisition, case/copy overlap audit and a completed three-seed fixed-recipe
geometry comparison. SCIN head/neck proxy labels are not qualified scalp cases;
the original review, healthy/ROI support and release-confirmation requirements
remain unchanged. These experiments do not promote a model or establish a new
validated reporting policy.

## Current evidence

Preserved historical head accuracy/macro-F1: 0.553766/0.544327; historical
match-score argmax accuracy: 0.527238. These are exposed image-level regression
results, not independent confirmation or selective accuracy. Independent
copy-group counts are train 647, validation 146, historical test 127. Copy groups
are not verified patients. Qualified independent external support remains zero.

All ten legacy condition thresholds remain eligible full-image research rules
under singleton abstention. Healthy reporting is disabled. ROI reporting is
unavailable without qualified development support. Only a singleton match exposes
a public label. Scores are empirical reference percentiles, not clinical
probabilities or validated confidence. Deployment coverage has not been
independently established; no selective-accuracy claim is made without coverage.

## Phase 6 artifacts

- [Preparation report](../outputs/results/reliability/phase6/preparation/report.json):
  candidate absent, all candidate-bound gates unmeasurable, no evaluation consumed.
- [Release command](../scripts/release_reliability.py): prepare, package, evaluate,
  promote and rollback.
- [Bundle/pointer contract](../src/scalptrack/model_release.py): explicit v3/v4
  validation, score recipe, calibrated estimator/reference, per-domain enabled
  flags, thresholds, OOD policy, model content identity, grouping provenance,
  preprocessing, inference fingerprint, protocol and role-manifest digests.
- [Frozen evaluation](../src/scalptrack/reliability_release.py): membership/fold
  validation, one-use confirmation registry, actual app ROI/policy flow, paired
  baseline, and 2,000 whole-group bootstrap replicates.
- [CI workflow](../.github/workflows/tests.yml): default synthetic regressions and
  a separate manual job provisioned with trusted offline model/sample assets.

Packaging binds actual Phase 4 fitting/calibration and Phase 5 decision identities
emitted by new development runs. It refuses unrelated role manifests. Existing
legacy metadata is never converted into v4. New bundles and sidecars are saved in
exclusive directories, loaded again and validated. Canonical estimator state and
array content give stable model identity across fitted scikit-learn joblib round
trips; artifact SHA-256 separately identifies exact saved bytes.

Evaluation freezes artifacts, policies, preprocessing, role digests, source code
identities and evidence digests before opening evaluation images. Candidate-bound
correctness and TRAIN comparison prerequisites must pass before historical or
confirmation data is consumed. Historical head-argmax TARGET-001 is separate from
policy decisions. Confirmation reports separate full-image, ROI, healthy,
unsupported-condition, non-scalp and negative-source results; they include disabled
classes, independent group support, coverage and intervals. Failed inputs remain
in denominators. GATE-007 compares head argmax, separately from selective metrics.

GATE-003 checks all three declared seeds, mean macro-F1 gain >=0.03, and positive
paired interval lower bounds. GATE-004 requires >=20 positive and accepted groups
per enabled class/domain, precision >=0.80, FPR <=0.10, and precision lower bound
>=0.65. GATE-005 requires any-condition negative reports <=0.10 with intervals and
source breakdowns; missing negative kinds are unmeasurable. GATE-006 requires
supported-condition coverage >=0.30 overall, with per-class/domain coverage listed.
GATE-007 requires no more than 0.02 macro-F1 regression with a supporting lower
bound; uncertain comparisons remain inconclusive. Unsupported domains and disabled
classes cannot be advertised as independently validated.

Exclusive registry claims survive failed/interrupted evaluations. Confirmation
groups/content cannot be reused through renamed manifests or changed candidates.
Failed confirmation requires development and new confirmation data. Promotion
requires all seven gates and the exact candidate/contract identity. It validates
the saved bundle, preserves rollback evidence, then atomically replaces one
pointer. Rollback validates the old artifact and restores selection. Streamlit
resources and session identity follow artifact bytes in both directions.

## Verification and limitations

Synthetic tests cover invalid contracts, fitted calibrated estimator round trips,
actual v4 ROI/letterbox inference, role/fold leakage, promotion blocking,
rollback/session identity, missing support, coverage, uncertainty, regression
protection, interrupted claims and reused confirmation. These establish software
invariants, not real-image performance. Offline integration checks the provisioned
legacy backbone, UI/CLI/export equivalence and verdict rendering. The manual CI
job is configured but has not been run on GitHub from this workspace.

Final verification: **310 passed, 3 optional integration tests skipped** in the
default suite; **313 passed** with offline model integration. An additional
focused release/runtime run passed **57 checks**, and the numerical coverage-gate
boundary check passed. Ruff and `git diff --check` passed.

```powershell
.venv/Scripts/python.exe -m pytest --basetemp=.pytest-phase6-final-default -ra
.venv/Scripts/python.exe -m pytest --run-model-integration --basetemp=.pytest-phase6-final-offline -ra
```

The active bundle, sidecar, historical metrics, dataset manifest, split and
configuration were checked against the Phase 1 snapshot and remain byte-identical.
The living plan changes as phases complete; original protocol evidence remains
preserved. Previous evidence: [Phase 3](reliability_phase3.md),
[Phase 4](reliability_phase4.md), [Phase 5](reliability_phase5.md).

Remaining work: qualified review of the 30 training telogen-effluvium groups,
rights-cleared independent positives and realistic healthy/unsupported/non-scalp
negatives, reviewed subject-linked ROI cases, completed frozen model/development
comparisons, and new sealed confirmation. Acquisition targets remain distinct
from achieved support. See [commands and manifest contracts](../docs/development_workflows.md#phase-6-validation-and-release).
