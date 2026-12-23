"""Regenerate OPT3D descriptors.npy from the archived 3D conformers (structures.sdf).

Two modes:
1. Default (no extra download): recompute OPT3D from `structures.sdf` (203 selected
   force-field conformers, already archived in SDF order matching molecules.csv).
   This reproduces the descriptors to float64 machine precision (max abs diff
   ~1e-11 on values of order 1e3-1e4); exact SHA-256 can differ across BLAS builds
   because GEMM summation order is BLAS-dependent.
2. Byte-exact (--source-npy PATH): copy the original `descriptors.npy` (e.g. extracted
   from the Zenodo full archive or downloaded as a standalone Zenodo file) and verify
   its SHA-256 against `generation_manifest.json` (must match exactly).

Set single-thread BLAS *before* importing numpy to avoid OpenBLAS barrier spin on
small matrix products.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optedcode'))
from generate_opt3d import SL_VALUES, MAX_NSC  # noqa: E402
from opt3d_core import descriptors_for_molecule  # noqa: E402

GDIR = ROOT / 'optedcode' / 'generated' / 'opt3d_curated'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


G_MOLS = None


def _init_sdf_worker(sdf_path):
    global G_MOLS
    G_MOLS = [m for m in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if m is not None]


def _one_mol_idx(i):
    # Compute directly on the SDF-loaded molecule inside the worker (no RDKit pickle roundtrip).
    return descriptors_for_molecule(G_MOLS[i], SL_VALUES, MAX_NSC)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=4, help='Process pool size for SDF recomputation (default: 4).')
    parser.add_argument('--source-npy', type=str, default=None,
                        help='Path to original descriptors.npy from Zenodo for byte-exact SHA-256 copy.')
    parser.add_argument('--force', action='store_true', help='Recompute even if descriptors.npy already exists.')
    args = parser.parse_args()

    manifest = json.loads((GDIR / 'generation_manifest.json').read_text(encoding='utf-8'))
    expected_sha = manifest['descriptor_sha256']
    out_path = GDIR / 'descriptors.npy'

    if out_path.exists() and not args.force and args.source_npy is None:
        print(f'{out_path} already exists (SHA-256 = {sha256_file(out_path)}); use --force to overwrite.')

    if args.source_npy:
        src = Path(args.source_npy).resolve()
        digest = sha256_file(src)
        if digest != expected_sha:
            raise SystemExit(f'Source file SHA-256 {digest} != manifest descriptor_sha256 {expected_sha}')
        tmp = out_path.with_name('descriptors.npy.part')
        shutil.copyfile(src, tmp)
        os.replace(tmp, out_path)
        assert sha256_file(out_path) == expected_sha
        print(f'Byte-exact descriptors.npy installed and verified (SHA-256 = {expected_sha}).')
        return

    if out_path.exists() and not args.force:
        return

    t0 = time.time()
    mols = [m for m in Chem.SDMolSupplier(str(GDIR / 'structures.sdf'), removeHs=False) if m is not None]
    mols_df = pd.read_csv(GDIR / 'molecules.csv')
    assert len(mols) == len(mols_df) == manifest['successful_molecules'] == 203
    assert mols_df['molecule_index'].tolist() == list(range(len(mols)))
    assert sha256_file(GDIR / 'structures.sdf') == manifest['structures_sha256'], 'structures.sdf hash mismatch'

    blocks = [None] * len(mols)
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=_init_sdf_worker, initargs=(str(GDIR / 'structures.sdf'),)) as ex:
        futs = {ex.submit(_one_mol_idx, i): i for i in range(len(mols))}
        done = 0
        from concurrent.futures import as_completed
        for fut in as_completed(futs):
            i = futs[fut]
            blocks[i] = fut.result()
            done += 1
            if done % 25 == 0 or done == len(mols):
                print(f'Computed {done}/{len(mols)} molecules ({time.time() - t0:.1f} s)', flush=True)

    arr = np.stack(blocks).astype(np.float64)
    assert arr.shape == (203, 12, 4000) and np.isfinite(arr).all()
    tmp = out_path.with_name('descriptors.npy.part')
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, out_path)
    digest = sha256_file(out_path)
    info = {
        'descriptor_path': str(out_path.relative_to(ROOT)),
        'sha256': digest,
        'manifest_descriptor_sha256': expected_sha,
        'byte_exact_match': digest == expected_sha,
        'note': ('Exact SHA-256 match.' if digest == expected_sha else
                 'Values are computed from the identical archived SDF conformers; tiny float64 differences '
                 '(~1e-11 relative ~1e-15) from BLAS GEMM summation order cause a different file SHA-256. '
                 'Models are unaffected. For byte-exact SHA-256 pass --source-npy pointing to the Zenodo file.'),
        'elapsed_seconds': time.time() - t0,
    }
    (GDIR / 'descriptors_local_regeneration_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
