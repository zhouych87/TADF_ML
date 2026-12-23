"""Reorder grid candidate scores by model parameters, then outer split."""
from pathlib import Path
import csv
import io

from data_registry import ROOT

FILES = [
    ROOT / 'optedcode' / 'results' / 'wlem_extratrees_grid_coarse' / 'inner_candidate_scores.csv',
    ROOT / 'optedcode' / 'results' / 'wlem_extratrees_grid_fine' / 'inner_candidate_scores.csv',
]


def reorder(path):
    with path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    assert fieldnames and 'params_json' in fieldnames and 'split' in fieldnames
    first_occurrence = {}
    for index, row in enumerate(rows):
        first_occurrence.setdefault(row['params_json'], index)
    ordered = sorted(rows, key=lambda row: (first_occurrence[row['params_json']], int(row['split'])))
    assert len(ordered) == len(rows)
    assert sorted((row['split'], row['candidate'], row['params_json']) for row in ordered) == sorted(
        (row['split'], row['candidate'], row['params_json']) for row in rows)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator='\n')
    writer.writeheader()
    writer.writerows(ordered)
    path.write_text(buffer.getvalue(), encoding='utf-8', newline='')
    group_sizes = {}
    for row in ordered:
        group_sizes[row['params_json']] = group_sizes.get(row['params_json'], 0) + 1
    print(f'{path}: {len(rows)} rows, {len(group_sizes)} parameter groups')
    print(f'  10-split groups: {sum(size == 10 for size in group_sizes.values())}; '
          f'other groups: {sum(size != 10 for size in group_sizes.values())}')


if __name__ == '__main__':
    for file_path in FILES:
        reorder(file_path)
