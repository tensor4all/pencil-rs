"""Diagnostic only. Run under taskset -c 0-15 on xeon6226r-cpu, with a fresh output path."""
import csv
import os
from pathlib import Path
import statistics
import subprocess
import sys


def run(binary, pinned, out):
    if os.sched_getaffinity(0) != set(range(16)):
        sys.exit('start the observer with taskset -c 0-15')
    turbo = Path('/sys/devices/system/cpu/intel_pstate/no_turbo')
    out.mkdir(exist_ok=False)
    values = {}
    for index in range(6):
        for arm in (('T0', 'tenferro') if index % 2 == 0 else ('tenferro', 'T0')):
            if turbo.read_text().strip() != '1':
                sys.exit('INCONCLUSIVE: turbo is not disabled')
            stem = out / f'{index}-{arm}'
            with stem.with_suffix('.csv').open('x') as output, stem.with_suffix('.guard').open('x') as guard:
                child = subprocess.run([pinned, '16', '--', binary, arm], stdout=output, stderr=guard,
                               env={**os.environ, 'PINNED_IDLE_SECONDS': '3', 'PINNED_MAX_BUSY': '0.05',
                                    'PINNED_RETRIES': '1', 'PINNED_WAIT': '0', 'RAYON_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
            if child.returncode == 75:
                print(f'INCONCLUSIVE: idle guard rejected {stem.name}; see {stem}.guard', file=sys.stderr)
                return 2
            child.check_returncode()
            if turbo.read_text().strip() != '1' or 'idle before and after' not in stem.with_suffix('.guard').read_text():
                sys.exit(f'INCONCLUSIVE: missing turbo-off/idle witness at {stem}')
            with stem.with_suffix('.csv').open() as source:
                for row in csv.DictReader(source):
                    key = (int(row['n']), row['precision'], arm, index)
                    series = values.setdefault(key, [])
                    if row['backend'] != arm or int(row['sample']) != len(series) or int(row['ns']) <= 0:
                        sys.exit(f'invalid sample: {row}')
                    series.append(int(row['ns']))
    noisy = False
    for n in (32, 64):
        for dtype in ('f32', 'f64'):
            medians = []
            for arm in ('T0', 'tenferro'):
                sets = [values[n, dtype, arm, i] for i in range(6)]
                if any(len(s) != 7 for s in sets):
                    sys.exit('missing samples')
                starts = [statistics.median(s) for s in sets]
                spreads = []
                for samples, median in zip(sets, starts):
                    q1, _, q3 = statistics.quantiles(samples, n=4, method='inclusive')
                    spreads.append((q3 - q1) / (2 * median))
                within = max(spreads)
                cross = (max(starts) - min(starts)) / (2 * statistics.median(starts))
                noisy |= max(within, cross) > 0.05
                medians.append(statistics.median(v for s in sets for v in s))
                print(n, dtype, arm, f'median_ms={medians[-1]/1e6:.6f} set_median_range_ms={min(starts)/1e6:.6f}..{max(starts)/1e6:.6f} within={within:.4f} cross={cross:.4f}')
            print(n, dtype, f'diagnostic_ratio={medians[1]/medians[0]:.4f}')
    print('INCONCLUSIVE: noise ceiling exceeded' if noisy else 'Diagnostic complete (not a campaign gate verdict)')
    return 2 if noisy else 0


if __name__ == '__main__':
    binary, pinned, output = map(Path, sys.argv[1:])
    sys.exit(run(binary.resolve(strict=True), pinned.resolve(strict=True), output))
