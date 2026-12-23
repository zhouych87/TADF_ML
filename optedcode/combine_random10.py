"""Combine completed emission splits with the numerically stabilized gap rerun."""
from pathlib import Path
import argparse
import copy
import hashlib
import json

import pandas as pd

from data_registry import ROOT
from optimize import json_default

TABLES = [
    'outer_metrics.csv', 'outer_predictions.csv', 'outer_test_partitions.csv',
    'inner_candidate_scores.csv', 'component_outer_predictions.csv', 'ensemble_inner_oof.csv',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--emission-source', default='optedcode/results/random10_optimized')
    parser.add_argument('--gap-source', default='optedcode/results/random10_gap_stable')
    parser.add_argument('--output', default='optedcode/results/random10_final')
    args = parser.parse_args()
    emission_source = Path(args.emission_source)
    gap_source = Path(args.gap_source)
    output = Path(args.output)
    if not emission_source.is_absolute():
        emission_source = ROOT / emission_source
    if not gap_source.is_absolute():
        gap_source = ROOT / gap_source
    if not output.is_absolute():
        output = ROOT / output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output is not empty: {output}')
    output.mkdir(parents=True, exist_ok=True)

    emission_manifest = json.loads((emission_source / 'run_manifest.json').read_text(encoding='utf-8'))
    gap_manifest = json.loads((gap_source / 'run_manifest.json').read_text(encoding='utf-8'))
    assert gap_manifest['completed'] and gap_manifest['targets'] == ['gap']
    assert not gap_manifest['partial_evaluation']
    assert emission_manifest['seed'] == gap_manifest['seed']
    assert emission_manifest['outer'] == gap_manifest['outer']
    assert emission_manifest['ensemble'] == gap_manifest['ensemble']
    assert emission_manifest['inner']['random_configurations']['emission'] == 60
    assert gap_manifest['inner']['random_configurations']['gap'] == 80
    assert emission_manifest['generation_manifest']['descriptor_sha256'] == gap_manifest['generation_manifest']['descriptor_sha256']
    assert emission_manifest['generation_manifest']['record_map_sha256'] == gap_manifest['generation_manifest']['record_map_sha256']

    unchanged_dependencies = [
        'optimize.py', 'raw_model_data.py', 'model_zoo.py', 'opt3d_core.py', 'generate_opt3d.py',
        'generate_curated_opt3d.py', 'complete_curated_fallback.py', 'repair_smiles.py',
        'deduplicate_by_molecule.py',
    ]
    for name in unchanged_dependencies:
        assert emission_manifest['code_hashes'][name] == gap_manifest['code_hashes'][name], name

    for table in TABLES:
        emission = pd.read_csv(emission_source / table)
        gap = pd.read_csv(gap_source / table)
        emission = emission[emission.target == 'emission']
        gap = gap[gap.target == 'gap']
        if table == 'outer_metrics.csv':
            assert len(emission) == len(gap) == 10
            assert emission.split.nunique() == gap.split.nunique() == 10
        elif table == 'outer_predictions.csv':
            assert len(emission) == 390 and len(gap) == 370
        elif table == 'outer_test_partitions.csv':
            assert len(emission) == len(gap) == 10
        elif table == 'inner_candidate_scores.csv':
            assert len(emission) == 600 and len(gap) == 800
        pd.concat([emission, gap], ignore_index=True).to_csv(output / table, index=False)

    emission_configs = [item for item in read_jsonl(emission_source / 'selected_configurations.jsonl')
                        if item['target'] == 'emission']
    gap_configs = [item for item in read_jsonl(gap_source / 'selected_configurations.jsonl')
                   if item['target'] == 'gap']
    assert len(emission_configs) == len(gap_configs) == 10
    (output / 'selected_configurations.jsonl').write_text(
        '\n'.join(json.dumps(item, default=json_default) for item in emission_configs + gap_configs),
        encoding='utf-8')

    manifest = copy.deepcopy(gap_manifest)
    manifest['targets'] = ['emission', 'gap']
    manifest['data'] = {
        'emission': copy.deepcopy(emission_manifest['data']['emission']),
        'gap': copy.deepcopy(gap_manifest['data']['gap']),
    }
    manifest['inner']['random_configurations'] = {'emission': 60, 'gap': 80}
    manifest['max_splits_per_target'] = None
    manifest['partial_evaluation'] = False
    manifest['completed'] = True
    manifest['combined_run'] = True
    manifest['lineage'] = {
        'emission': {
            'source_dir': str(emission_source.relative_to(ROOT)),
            'completed_splits': 10,
            'source_run_completed': emission_manifest['completed'],
            'reason': 'All emission splits completed before the unrelated gap PLS candidate failure.',
            'unchanged_dependencies': unchanged_dependencies,
            'original_optimize_random10_sha256': emission_manifest['code_hashes']['optimize_random10.py'],
            'source_files': {name: sha256(emission_source / name)
                             for name in TABLES + ['selected_configurations.jsonl', 'run_manifest.json']},
        },
        'gap': {
            'source_dir': str(gap_source.relative_to(ROOT)),
            'completed_splits': 10,
            'source_run_completed': True,
            'reason': 'All gap splits rerun with training-rank-capped PLS and higher Huber iteration limit.',
            'source_files': {name: sha256(gap_source / name)
                             for name in TABLES + ['selected_configurations.jsonl', 'run_manifest.json']},
        },
    }
    manifest['boundary'] += ' Emission results are reused with unchanged dependencies and independently refit in final validation.'
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({
        'output': str(output), 'emission_splits': 10, 'gap_splits': 10,
        'emission_predictions': 390, 'gap_predictions': 370,
        'emission_candidates': 600, 'gap_candidates': 800,
        'unchanged_emission_dependencies_verified': True,
    }, indent=2))


if __name__ == '__main__':
    main()
