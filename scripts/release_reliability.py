"""Prepare, package, evaluate or promote a frozen reliability candidate offline.

All destinations must be new. Evaluation claims are consumed even on failure.
Never supply untrusted joblib files. Run --help for the separate lifecycle steps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from scalptrack import deep
from scalptrack.config import load_config
from scalptrack.decision_policy import POLICY_VERSION
from scalptrack.model_release import (
    atomic_json,
    digest,
    inference_fingerprint,
    model_content_identity,
    model_directory,
    promote,
    rollback,
    save_candidate,
    sha,
    source_digests,
)
from scalptrack.reliability_release import (
    ROLES,
    claim_evaluation,
    confirmation_report,
    frozen_contract,
    score_manifest,
    summarize,
    validate_roles,
)


def read_roles(directory):
    paths = {role: Path(directory) / f'{role}.csv' for role in ROLES}
    manifests = {role: pd.read_csv(path) for role, path in paths.items()}
    validate_roles(manifests)
    return manifests, {role: sha(path) for role, path in paths.items()}


def prepare(cfg, destination):
    destination.mkdir(parents=True, exist_ok=False)
    active = model_directory(cfg) / 'deep_bundle.joblib'
    atomic_json(destination / 'report.json', {
        'status': 'research_only', 'promoted': False, 'candidate_sha256': None,
        'legacy_artifact_sha256': sha(active) if active.is_file() else None,
        'gates': {f'GATE-00{i}': {'status': 'unmeasurable', 'reason': (
            'candidate_bound_correctness_evidence_required' if i < 3 else
            'completed_train_only_candidate_comparison_required' if i == 3 else
            'new_qualified_sealed_confirmation_required')} for i in range(1, 8)},
        'historical_evaluation': 'not_run_no_frozen_candidate', 'confirmation_evaluation': 'not_run_no_qualified_data',
        'limitations': ['No measured model improvement or independent performance claim.',
                        'Qualified review, frozen Phase 4/5 artifacts and independent data remain prerequisites.']})


def package(cfg, candidate_path, development, roles, destination):
    manifests, role_digests = read_roles(roles)
    candidate = joblib.load(candidate_path)
    report = json.loads((development / 'report.json').read_text(encoding='utf-8'))
    if (candidate.get('artifact_type') != 'research_calibrated_head.v1' or candidate.get('fit_scope') != 'train_only'
            or candidate.get('policy') is not None or candidate.get('promoted') is not False
            or candidate.get('provenance', {}).get('config_sha256') != deep.config_hash(cfg)
            or candidate.get('provenance', {}).get('weights_sha256') != cfg['deep']['weights_sha256']
            or report.get('candidate_sha256') != sha(candidate_path)
            or report.get('protocol_digest') != candidate.get('protocol_digest')
            or report.get('reference_sha256') != sha(development / 'reference_scorer.joblib')):
        raise ValueError('Matching frozen TRAIN candidate and Phase 5 research report required')
    fit_identity = digest(manifests['fit'][['image_id', 'group_id']].sort_values('image_id').to_dict('records'))
    calibration = manifests['calibration']
    if 'calibration_fold' not in calibration:
        raise ValueError('Phase 4 candidate requires the saved group-disjoint calibration-fold manifest')
    calibration_identity = digest(calibration[['calibration_fold', 'image_id', 'group_id', 'role']].sort_values(
        ['calibration_fold', 'image_id']).to_dict('records'))
    decision_identity = digest(manifests['decision'][['image_id', 'group_id', 'roi_domain']].sort_values('image_id').to_dict('records'))
    if (fit_identity != candidate.get('fit_membership_digest')
            or calibration_identity != candidate.get('calibration_membership_digest')
            or decision_identity != report.get('decision_membership_digest')):
        raise ValueError('Role manifests do not match actual fitting/calibration/decision provenance')
    family = report['selected_family']
    policies = report['results'][family]['domain_policies']
    bundle = {
        'bundle_version': '4.0', 'model_id': f"reliability-{sha(candidate_path)[:16]}",
        'backbone': deep.BACKBONE, 'classes': list(candidate['classes']), 'model': candidate['estimator'],
        'match_scorer': joblib.load(development / 'reference_scorer.joblib'),
        'deep_runtime': deep.runtime_compatibility(), 'preprocessing_version': candidate['preprocessing_version'],
        'expected_input_format': {'color_order': 'RGB', 'dtype': 'uint8', 'shape': ['H', 'W', 3]},
        'score_type': family, 'score_recipe': {'head': candidate['recipe'],
            'probability_calibration': {'method': 'sigmoid', 'scope': 'group_disjoint_train_cv', 'ensemble': True,
                                        'membership_digest': candidate['calibration_membership_digest']},
            'reference': json.loads((development / 'reference_recipe.json').read_text(encoding='utf-8'))},
        'reporting_policy': {'version': POLICY_VERSION, 'score_type': family, 'healthy_reporting': False,
                             'research_only': True, 'domain_policies': policies},
        'grouping_provenance': {'unit': 'connected_identity_copy_group', 'patients_verified': False,
                                'unknown_patient_identity': 'copy groups are not verified patients'},
        'inference_config_sha256': inference_fingerprint(cfg), 'training_protocol_digest': candidate['protocol_digest'],
        'calibration_manifest_digest': role_digests['calibration'],
        'decision_manifest_digest': role_digests['decision'], 'data_role_digests': role_digests,
        'source_candidate_sha256': sha(candidate_path), 'development_report_sha256': sha(development / 'report.json')}
    bundle['model_content_sha256'] = model_content_identity(bundle)
    path = save_candidate(bundle, cfg, destination)
    atomic_json(destination / 'report.json', {'status': 'research_only_unevaluated', 'promoted': False,
                                              'candidate_sha256': sha(path), 'frozen_contract_digest': frozen_contract(bundle)})
    return path


def evaluate(cfg, candidate_path, baseline_path, roles, image_root, destination, training_report, correctness):
    bundle = joblib.load(candidate_path)
    deep.validate_bundle(bundle, cfg)
    if bundle['bundle_version'] != '4.0':
        raise ValueError('Evaluation requires a frozen v4 candidate')
    manifests, digests = read_roles(roles)
    if bundle['data_role_digests'] != digests:
        raise ValueError('Role membership changed after packaging')
    for row in manifests['confirmation'].itertuples():
        known = row.expected_label in bundle['classes']
        if (known and pd.notna(row.negative_kind) and row.negative_kind != 'condition') or (
                not known and row.negative_kind not in ('healthy', 'unsupported_condition', 'non_scalp')):
            raise ValueError('Explicit condition/negative label mapping required')
    destination.mkdir(parents=True, exist_ok=False)
    candidate_digest = sha(candidate_path)
    definition = {'candidate_sha256': candidate_digest, 'baseline_sha256': sha(baseline_path),
                  'frozen_contract_digest': frozen_contract(bundle), 'data_role_digests': digests,
                  'training_report_sha256': sha(training_report), 'correctness_sha256': sha(correctness),
                  'bootstrap': {'replicates': 2000, 'seed': 42},
                  'purpose': 'one_time_confirmation_no_model_or_threshold_selection',
                  'sources': source_digests()}
    atomic_json(destination / 'freeze.json', definition)
    training = json.loads(Path(training_report).read_text(encoding='utf-8'))
    correct = json.loads(Path(correctness).read_text(encoding='utf-8'))
    # Evidence must refer to the original candidate used to build this v4 artifact.
    training_ok = (training.get('candidate_sha256') == bundle.get('source_candidate_sha256')
                   and training.get('GATE-003', {}).get('passed') is True
                   and training.get('mean_macro_f1_gain', -1) >= .03
                   and {r.get('seed') for r in training.get('per_seed', [])} == {17, 42, 73}
                   and all(r.get('paired_interval', {}).get('lower') is not None
                           and r['paired_interval']['lower'] > 0
                           and r['paired_interval'].get('replicates') == 2000
                           for r in training.get('per_seed', [])))
    training_matches = training.get('candidate_sha256') == bundle.get('source_candidate_sha256')
    gates = {'GATE-003': {'status': 'passed' if training_ok else 'failed' if training_matches else 'unmeasurable',
                          'evidence': training.get('GATE-003'), 'reason': None if training_ok else 'missing_or_mismatched_training_evidence'}}
    for gate in ('GATE-001', 'GATE-002'):
        passed = (correct.get('candidate_sha256') == candidate_digest
                  and correct.get('gates', {}).get(gate, {}).get('status') == 'passed'
                  and correct.get('source_digests') == definition['sources'])
        gates[gate] = {'status': 'passed' if passed else 'unmeasurable', 'evidence_sha256': sha(correctness)}
    if any(g['status'] != 'passed' for g in gates.values()):
        gates.update({f'GATE-00{i}': {'status': 'unmeasurable', 'reason': 'prerequisite_gates_not_passed'}
                      for i in range(4, 8)})
        atomic_json(destination / 'report.json', {**definition, 'gates': gates, 'status': 'research_only',
            'promoted': False, 'historical_evaluation': 'not_run_prerequisite_gates',
            'confirmation_evaluation': 'not_run_prerequisite_gates'})
        return
    sys.path.insert(0, str(Path(cfg['root'])))
    from app import engine
    res = engine.load_resources(cfg['config_path'], model_path=candidate_path)
    baseline = engine.load_resources(cfg['config_path'], model_path=baseline_path)
    if res.model_error or baseline.model_error:
        raise ValueError(res.model_error or baseline.model_error)
    registry = model_directory(cfg) / 'reliability' / 'evaluation_registry'
    claim_evaluation(registry, candidate_digest, 'historical')
    historical = score_manifest(manifests['historical'], image_root, res, engine, destination / 'historical.jsonl')
    historical_summary = summarize(historical, bundle['classes'])
    from scalptrack.reliability_metrics import metrics
    historical_head = metrics(historical, bundle['classes'], prediction='head_label', include_curve=False)
    f1 = historical_head['macro_f1']
    te_recall = historical_head['per_class'].get('telogen_effluvium', {}).get('recall')
    atomic_json(destination / 'historical_report.json', {
        'reporting_policy': historical_summary, 'image_weighted_head_argmax': historical_head,
        'TARGET-001': {'macro_f1': f1, 'telogen_effluvium_recall': te_recall,
                       'achieved': f1 is not None and f1 >= .60 and te_recall is not None and te_recall >= .40},
        'scope': 'exposed_historical_regression_only_not_optimization_or_independent_evidence'})
    sealed = manifests['confirmation']
    claim_evaluation(registry, candidate_digest, 'confirmation', confirmation_groups=sealed.group_id,
                     confirmation_hashes=sealed.source_sha256)
    predicted = score_manifest(sealed, image_root, res, engine, destination / 'confirmation_candidate.jsonl')
    matched = score_manifest(sealed, image_root, baseline, engine, destination / 'confirmation_baseline.jsonl')
    results = confirmation_report(predicted, matched, bundle)
    gates.update(results['gates'])
    passed = all(check['status'] == 'passed' for check in gates.values())
    atomic_json(destination / 'report.json', {**definition, **results, 'gates': gates,
        'status': 'passed' if passed else 'research_only', 'promoted': False,
        'next_step': 'eligible_for_explicit_promotion' if passed else 'return_to_development_new_confirmation_required'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--destination', type=Path, required=True)
    pack = commands.add_parser('package')
    pack.add_argument('--candidate', type=Path, required=True)
    pack.add_argument('--development', type=Path, required=True)
    pack.add_argument('--roles', type=Path, required=True)
    pack.add_argument('--destination', type=Path, required=True)
    test = commands.add_parser('evaluate')
    for name in ('candidate', 'baseline', 'roles', 'image-root', 'destination', 'training-report', 'correctness'):
        test.add_argument(f'--{name}', type=Path, required=True)
    switch = commands.add_parser('promote')
    switch.add_argument('--candidate', type=Path, required=True)
    switch.add_argument('--report', type=Path, required=True)
    undo = commands.add_parser('rollback')
    undo.add_argument('--record', type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == 'prepare':
        prepare(cfg, args.destination)
    elif args.command == 'package':
        package(cfg, args.candidate, args.development, args.roles, args.destination)
    elif args.command == 'evaluate':
        evaluate(cfg, args.candidate, args.baseline, args.roles, args.image_root,
                 args.destination, args.training_report, args.correctness)
    elif args.command == 'promote':
        print(f'Rollback record: {promote(cfg, args.candidate, args.report)}')
    else:
        rollback(cfg, args.record)


if __name__ == '__main__':
    main()
