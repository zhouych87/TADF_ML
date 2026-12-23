"""Complete only unfinished repaired molecules with the declared 3D fallback."""
import json

import numpy as np
import pandas as pd
from rdkit import Chem

from data_registry import ROOT
from generate_opt3d import SL_VALUES, MAX_NSC, cache_path
from opt3d_core import PROTOCOL, generate_optimized_conformer, descriptors_for_molecule
from generate_curated_opt3d import FALLBACK_PROTOCOL

OUTPUT = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'


def main():
    repair = pd.read_csv(ROOT / 'optedcode' / 'curated' / 'SMILES_repair_audit.csv')
    changed = repair[repair.action == 'removed_trailing_question_marks']
    pending = [can for can in changed.canonical_smiles
               if not cache_path(OUTPUT / 'cache', can, 10).is_file()]
    print(f'Repaired molecules without a completed fresh cache: {len(pending)}', flush=True)
    for index, can in enumerate(pending, 1):
        mol, metadata = generate_optimized_conformer(can, num_conformers=1, max_iterations=500)
        metadata.update({
            'protocol': FALLBACK_PROTOCOL,
            'full_protocol_requested': PROTOCOL,
            'fallback': True,
            'runtime_fallback': True,
            'fallback_reason': ('Full 10-conformer batch exceeded the declared 1800-second runtime budget; '
                                'only molecules still lacking a fresh cache received this fallback.'),
            'num_conformers_requested': 1,
            'curated_regeneration': True,
        })
        descriptors = descriptors_for_molecule(mol, SL_VALUES, MAX_NSC)
        if descriptors.shape != (len(SL_VALUES), 8 * MAX_NSC) or not np.isfinite(descriptors).all():
            raise ValueError(f'Invalid fallback descriptors: {can}')
        np.savez(cache_path(OUTPUT / 'cache', can, 10),
                 descriptors=descriptors, mol_block=np.str_(Chem.MolToMolBlock(mol)),
                 metadata=np.str_(json.dumps(metadata, sort_keys=True)))
        print(f'Fallback {index}/{len(pending)} complete: {can} '
              f'force_field={metadata["force_field"]}; converged={metadata["converged"]}', flush=True)
    remaining = [can for can in changed.canonical_smiles
                 if not cache_path(OUTPUT / 'cache', can, 10).is_file()]
    if remaining:
        raise RuntimeError(f'Unfinished repaired molecules: {remaining}')
    print('All 15 repaired molecules now have fresh curated caches.', flush=True)


if __name__ == '__main__':
    main()
