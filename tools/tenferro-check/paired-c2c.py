"""Diagnostic only. Run under taskset -c 0-15 on xeon6226r-cpu, with a fresh output path."""
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


CELLS = [(n, dtype) for n in (32, 64) for dtype in ('f32', 'f64')]


def load_set(path, arm):
    values = {cell: [] for cell in CELLS}
    with path.open() as f:
        for row in csv.DictReader(f):
            series = values[int(row['n']), row['precision']]
            ns = int(row['ns'])
            if row['backend'] != arm or int(row['sample']) != len(series) or ns <= 0:
                raise ValueError(f'{path}: invalid sample {row}')
            series.append(ns)
    if any(len(series) != 7 for series in values.values()):
        raise ValueError(f'{path}: expected 7 chronological samples per cell')
    return values


def run(binary, pinned, out):
    if os.sched_getaffinity(0) != set(range(16)):
        sys.exit('start the observer with taskset -c 0-15')
    turbo = Path('/sys/devices/system/cpu/intel_pstate/no_turbo')
    tool = Path(__file__).resolve().parent
    def git(*args):
        return subprocess.check_output(['git', '-C', tool, *args], text=True).strip()
    # An empty new directory is invisible to git status, so check the path itself.
    inside = out.resolve().is_relative_to(Path(git('rev-parse', '--show-toplevel')).resolve())
    if inside or git('status', '--porcelain', '--untracked-files=normal'):
        sys.exit('record from a clean checkout with the output directory outside the checkout')
    out.mkdir(exist_ok=False)
    metadata = {'head': git('rev-parse', 'HEAD'), 'host': os.uname().nodename,
                'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                'lock_sha256': hashlib.sha256((tool/'Cargo.lock').read_bytes()).hexdigest(),
                'guard_sha256': hashlib.sha256(pinned.read_bytes()).hexdigest()}
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    values = {'T0': [], 'tenferro': []}
    for index in range(6):
        for arm in (('T0', 'tenferro') if index % 2 == 0 else ('tenferro', 'T0')):
            if turbo.read_text().strip() != '1':
                print('INCONCLUSIVE: turbo is not disabled', file=sys.stderr)
                return 2
            stem = out / f'{index}-{arm}'
            affinity = stem.with_suffix('.affinity')
            with stem.with_suffix('.csv').open('x') as output, stem.with_suffix('.guard').open('x') as guard:
                child = subprocess.run(['timeout', '-k', '5s', '120s', pinned, '16', '--', binary, arm],
                    stdout=output, stderr=guard,
                    env={**os.environ, 'PINNED_IDLE_SECONDS': '3', 'PINNED_MAX_BUSY': '0.05',
                         'PINNED_RETRIES': '1', 'PINNED_WAIT': '0', 'RAYON_NUM_THREADS': '1',
                         'OMP_NUM_THREADS': '1', 'A4_AFFINITY_FILE': str(affinity.resolve())})
            if child.returncode == 75:
                print(f'INCONCLUSIVE: idle guard rejected {stem.name}; see {stem}.guard', file=sys.stderr)
                return 2
            if child.returncode:
                sys.exit(f'{stem.name}: guarded command exited {child.returncode}; see {stem}.guard')
            if (turbo.read_text().strip() != '1' or affinity.read_text().strip() != '16'
                    or 'idle before and after' not in stem.with_suffix('.guard').read_text()):
                print(f'INCONCLUSIVE: missing turbo-off/idle/affinity witness at {stem}', file=sys.stderr)
                return 2
            values[arm].append(load_set(stem.with_suffix('.csv'), arm))
    noisy = False
    for cell in CELLS:
        medians = []
        for arm, runs in values.items():
            sets = [run[cell] for run in runs]
            starts = [statistics.median(s) for s in sets]
            spreads = []
            for samples, median in zip(sets, starts):
                q1, _, q3 = statistics.quantiles(samples, n=4, method='inclusive')
                spreads.append((q3 - q1) / (2 * median))
            within = max(spreads)
            cross = (max(starts) - min(starts)) / (2 * statistics.median(starts))
            noisy |= max(within, cross) > 0.05
            medians.append(statistics.median(v for s in sets for v in s))
            print(*cell, arm, f'median_ms={medians[-1]/1e6:.6f} set_median_range_ms={min(starts)/1e6:.6f}..{max(starts)/1e6:.6f} within={within:.4f} cross={cross:.4f}')
        print(*cell, f'diagnostic_ratio={medians[1]/medians[0]:.4f}')
    print('INCONCLUSIVE: noise ceiling exceeded' if noisy else 'Diagnostic complete (not a campaign gate verdict)')
    return 2 if noisy else 0


if __name__ == '__main__':
    binary, pinned, output = map(Path, sys.argv[1:])
    sys.exit(run(binary.resolve(strict=True), pinned.resolve(strict=True), output))
