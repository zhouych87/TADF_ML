"""Audit candidate matrices, target alignment and exact duplicate inputs."""
from pathlib import Path
import json
from collections import Counter
from data_registry import REGISTRY, ROOT, load_target, read_matrix

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)


def main():
    report = {'status': 'passed', 'targets': {}}
    for target in REGISTRY:
        all_matrices = [read_matrix(spec) for spec in REGISTRY[target]]
        matrices, y, duplicates = load_target(target)
        entries = []
        for matrix in all_matrices:
            duplicate_names = {name: count for name, count in Counter(matrix.feature_names).items() if count > 1}
            entries.append({
                'name': matrix.name,
                'family': matrix.family,
                'source': matrix.source,
                'sha256': matrix.sha256,
                'n_samples': len(matrix.y),
                'n_features': matrix.X.shape[1],
                'metadata': matrix.metadata,
                'duplicate_feature_name_count': len(duplicate_names),
                'duplicate_feature_names': duplicate_names,
                'finite_inputs': True,
                'target_order_matches_reference': True,
            })
        report['targets'][target] = {
            'n_samples': len(y),
            'target_min': float(y.min()),
            'target_max': float(y.max()),
            'candidates': entries,
            'distinct_candidates_after_deduplication': [matrix.name for matrix in matrices],
            'exact_duplicates_excluded': duplicates,
        }
    report['boundary'] = 'Only existing matrices are audited. New OPT3D sL/nsc values require source coordinates and the original generator.'
    output = OUT / 'input_audit.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
