"""Verify the release data or reproduce the calculations in a separate directory."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
QUICK = {
    'triangle_witnesses': ['triangle-witnesses.json'],
    'goldstone_degrees': ['goldstone-degrees.json'],
}
CORE = {
    **QUICK,
    'seed_words': [],
    'seed_reduction': ['seed-reduction.json'],
    'profile_phases': ['profile-phases.json'],
    'spectator_bubble': ['words.json', 'checks.json'],
    'spectator_triangle': ['triangle-words.json.gz'],
    'cycle_sources': ['higher-cycle-checks.json'],
    'cycle_words': ['higher-cycle-word-checks.json', 'cycle4-target-words.json.gz', 'cycle5-target-words.json.gz'],
    'fermat_periods': ['fermat-cycle-checks.json'],
    'physical_flags': ['physical-flag-checks.json'],
    'goldstone_folded': ['symbolic_verification.json'],
    'goldstone_contact': ['local_proof_result.txt'],
    'goldstone_profiles': ['goldstone-profile-checks.json'],
    'kinematic_checks': ['kinematic-checks.json'],
}
FULL = {
    **CORE,
    'elliptic_extension': ['unbalanced-extension-checks.json'],
    'goldstone_quadrature': ['goldstone-checks.json'],
}


def verify_files():
    manifest = json.loads((ROOT/'checksums.json').read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Release checksum mismatch: {name}')
    print(f'Checked {len(manifest)} distributed data, input and figure files.',flush=True)


def read(path):
    if path.suffix == '.txt':
        return path.read_text()
    if path.suffix == '.gz':
        with gzip.open(path,'rt') as source:
            return json.load(source)
    return json.loads(path.read_text())


def compare(name, path):
    actual, expected = read(path/name), read(DATA/name)
    if isinstance(actual,dict) and 'checks' in actual:
        # Numeric checks use the tolerances in the generating scripts.
        # Require the same set of successful individual checks as in the release.
        def checks(d):
            return Counter((row['name'],row['passed']) for row in d['checks'])
        if actual['all_pass'] and all(row['passed'] for row in actual['checks']) and checks(actual)==checks(expected):
            return
    elif name=='seed-reduction.json':
        if float(actual['quadrature_absolute_error']) < 1e-38 and {
            k:v for k,v in actual.items() if k!='quadrature_absolute_error'
        } == {k:v for k,v in expected.items() if k!='quadrature_absolute_error'}:
            return
    elif actual == expected:
        return
    raise ValueError(f'Generated result differs from the release: {name}')


def run(jobs, output):
    output.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, SIMPCORR_OUTPUT=str(output), PYTHONOPTIMIZE='', PYTHONDONTWRITEBYTECODE='1')
    for script, names in jobs.items():
        print(f'Running {script}',flush=True)
        subprocess.run([sys.executable,str(ROOT/'calculations'/f'{script}.py')],env=env,check=True)
        for name in names:
            compare(name,output)
    print(f'Passed {len(jobs)} calculation programs.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','core','all'],nargs='?',default='verify')
    args=parser.parse_args()
    verify_files()
    if args.mode=='verify':
        with tempfile.TemporaryDirectory() as folder:
            run(QUICK,Path(folder))
    else:
        run(CORE if args.mode=='core' else FULL, ROOT/'generated')


if __name__=='__main__':
    main()
