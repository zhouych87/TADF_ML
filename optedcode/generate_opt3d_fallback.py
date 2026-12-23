"""Documented single-conformer fallback for molecules exceeding the full compute budget."""
import json
import numpy as np
import pandas as pd
from rdkit import Chem

from data_registry import ROOT
from generate_opt3d import cache_path, SL_VALUES, MAX_NSC
from opt3d_core import PROTOCOL, generate_optimized_conformer, descriptors_for_molecule

FALLBACK_PROTOCOL = 'ETKDGv3-single-conf-MMFF94s-UFF-max500-runtime-fallback-v1'


def main():
    output = ROOT / 'optedcode' / 'generated' / 'opt3d'
    cache_dir = output / 'cache'
    frames = [pd.read_csv(ROOT / 'optedcode' / 'results' / 'raw_data_audit' / f'{target}_raw_audit.csv')
              for target in ['emission', 'gap']]
    valid = pd.concat(frames)
    canonical_order = list(dict.fromkeys(valid.loc[valid.valid_smiles & valid.finite_target, 'canonical_smiles']))
    pending = [canonical for canonical in canonical_order
               if not cache_path(cache_dir, canonical, num_conformers=10).is_file()]
    print(f'Full-protocol cache missing for {len(pending)} molecules.', flush=True)
    failures = []
    for index, canonical in enumerate(pending, 1):
        try:
            mol, metadata = generate_optimized_conformer(canonical, num_conformers=1, max_iterations=500)
            metadata.update({'protocol': FALLBACK_PROTOCOL, 'full_protocol_requested': PROTOCOL,
                             'fallback': True, 'fallback_reason': 'full 10-conformer calculation exceeded runtime budget',
                             'num_conformers_requested': 1})
            mol.SetProp('ConformerProtocol', FALLBACK_PROTOCOL)
            mol.SetProp('RuntimeFallback', 'True')
            descriptors = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
            if not np.isfinite(descriptors).all():
                raise ValueError('Nonfinite fallback descriptors')
            np.savez(cache_path(cache_dir, canonical, num_conformers=10),
                     descriptors=descriptors, mol_block=np.str_(Chem.MolToMolBlock(mol)),
                     metadata=np.str_(json.dumps(metadata, sort_keys=True)))
            print(f'Fallback {index}/{len(pending)} OK; force_field={metadata["force_field"]}; '
                  f'converged={metadata["converged"]}', flush=True)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            failures.append({'canonical_smiles': canonical, 'error': error})
            print(f'Fallback {index}/{len(pending)} FAILED: {error}', flush=True)
    (output / 'fallback_failures.json').write_text(json.dumps(failures, indent=2), encoding='utf-8')
    print(f'Fallback complete; failures={len(failures)}', flush=True)


if __name__ == '__main__':
    main()
