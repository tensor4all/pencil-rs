#!/usr/bin/env python3
"""Export the pinned TLC graphs and compare JSONL graphs independently of state IDs."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile


PIN = '1e8f11ba2713026b74e611e5c9432bfe8653507c'
JAR_SHA = '936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88'
BASELINE = {
    'P2pOverlap3Ranks': (27, 7946),
    'P2pOverlap3RanksIdleRank': (27, 3160),
    'P2pOverlap3RanksSkipSelf': (27, 3995),
    'P2pOverlap3RanksSparse': (27, 4464),
    'CollectiveCrossApi3Ranks': (60, 660),
    'CollectiveGather1Rank': (18, 158),
    'CollectiveGather3Ranks': (1296, 10022),
    'CollectiveRemap3Ranks': (352, 6304),
}

# The view contains every variable in vars order. Rank-indexed functions become
# tuples, and sets of ranks become membership vectors. Both encodings are injective.
COMMON = r'''
Vec(f) == [i \in 1..NRank |-> f[i-1]]
Bits(S) == Vec([r \in Ranks |-> r \in S])
'''
P2P = r'''
Matrix(f) == Vec([r \in Ranks |-> Bits(f[r])])
ReferenceView == <<Init, AllDone, Vec(preflightOk), Vec(reserveOk), Vec(pc),
  Matrix(postedRecv), Matrix(postedSend), Matrix(completedRecv), Matrix(completedSend),
  Vec(cbOutcome), Vec(localStatus), Vec(outcome),
  <<AbsCommStarted, Vec(AbsRecvDone), Vec(AbsCbDone), Vec(AbsSendWaitStarted),
    Vec(AbsSendDone), Vec(AbsReturned)>>>>
'''
COLLECTIVE = r'''
ReferenceView == <<Init, Finished, Vec(api), <<fault.at, Bits(fault.bad)>>,
  root, Bits(nonempty), batches, Vec(pc), Vec(outcome), round, rejected, Bits(packed),
  wrote, writes, duplicated, seedSent, Bits(payloads), cursor,
  Vec([r \in Ranks |-> Vec(incoming[r])]),
  Vec([r \in Ranks |-> IF AtCollective(r) THEN <<Observe(r).phase, Observe(r).wire>> ELSE <<>>]),
  IF AtCollective(0) /\ Phase \in {"indices", "values"} THEN
    Vec([s \in Ranks |-> Vec([d \in Ranks |-> <<Sent(s,d), Expected(d,s)>>])]) ELSE <<>>,
  IF duplicated /\ NeedSeed /\ ~seedSent THEN <<Send(First), Receive(First)>>
  ELSE IF duplicated /\ cursor < P /\ cursor # root THEN <<Send(cursor), Receive(cursor)>>
  ELSE <<>>>>
'''


def canonical(value):
    return json.dumps(value, separators=(',', ':'))


def read_dot(dot, p2p):
    nodes, edges, abstract = {}, set(), {}
    # Only tuples of numbers, strings and booleans occur in ReferenceView.
    for line in dot.read_text().splitlines():
        if match := re.fullmatch(r'(-?\d+) \[label=("(?:\\.|[^"\\])*").*\];?', line):
            key, label = match.groups()
            text = json.loads(label).replace('<<', '[').replace('>>', ']')
            payload = text.strip()[1:-1].strip().removeprefix('snapshot |->')
            value = json.loads(payload.replace('TRUE', 'true').replace('FALSE', 'false'))
            if p2p:
                milestones = value.pop()
                # The four remaining contract variables are direct projections.
                abstract[key] = canonical([value[2], value[3], value[9], value[11], milestones])
            else:
                abstract[key] = canonical(value[:19])  # All variables, no derived wire observations.
            nodes[key] = value
        elif match := re.fullmatch(r'(-?\d+) -> (-?\d+) \[(.*)\];', line):
            src, dst, attrs = match.groups()
            label = re.search(r'label="(\w+)"', attrs)
            if label:
                edges.add((src, label[1], dst))
            elif 'style="dashed"' not in attrs or src != dst:
                raise ValueError(f'unrecognized TLC edge: {line}')
        elif re.match(r'-?\d+ (?:\[|->)', line):
            raise ValueError(f'unrecognized TLC row: {line}')
    # The stuttering closure is implicit at every vertex. Keep explicit terminal loops.
    projected = {(abstract[s], abstract[t]) for s, _, t in edges}
    return nodes, edges, projected


def export(root, jar, cfg, edit=None):
    p2p = cfg.startswith('P2p')
    model = 'P2pOverlapProtocol' if p2p else 'CollectiveProtocol'
    module = model + '.tla'
    text = (root / 'Impl' / module).read_text()
    if edit:
        old, new = edit
        if text.count(old) != 1:
            raise ValueError('mutation anchor missing or ambiguous')
        text = text.replace(old, new)
    size = 'Cardinality(Ranks)' if p2p else 'P'
    view = f'NRank == {size}\n' + COMMON + (P2P if p2p else COLLECTIVE)
    # TLC pretty-prints a top-level tuple as assignments to unrelated variable names.
    view += '\nGraphView == [snapshot |-> ReferenceView]\n'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / module).write_text(text.rstrip().rstrip('=') + view + '\n====\n')
        (work / 'run.cfg').write_text((root / 'Impl' / (cfg + '.cfg')).read_text() + '\nVIEW GraphView\n')
        cmd = ['java', f'-Djava.io.tmpdir={tmp}', f'-DTLA-Library={root}/Spec:{work}',
               '-cp', str(jar), 'tlc2.TLC', '-cleanup', '-view', '-workers', '1', '-dump',
               'dot,actionlabels', 'graph.dot', '-config', 'run.cfg', module]
        run = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode or 'Model checking completed. No error has been found.' not in run.stdout:
            raise RuntimeError(run.stdout[-3000:])
        nodes, edges, projected = read_dot(work / 'graph.dot', p2p)
    counts = sum(v[0] for v in nodes.values()), len(nodes)
    if counts != BASELINE[cfg] or len(set(map(canonical, nodes.values()))) != len(nodes):
        raise ValueError(f'{cfg}: unexpected or collapsed states: {counts}')
    if {s for s, _, t in edges if s == t} != {s for s, v in nodes.items() if v[1]}:
        raise ValueError(f'{cfg}: terminal self-loops disagree with completion predicate')
    print(f'{cfg}: {counts[0]} initial, {counts[1]} states, {len(edges)} explicit edges')
    return nodes, edges, projected


def graph(nodes, edges):
    states = {k: canonical(v) for k, v in nodes.items()}
    if not states or not edges or len(set(states.values())) != len(states):
        raise ValueError('empty graph or duplicate states')
    return set(states.values()), {(states[s], label, states[t]) for s, label, t in edges}


def load(path):
    nodes, edges = {}, set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if len(row) == 2 and row[0] not in nodes:
                nodes[row[0]] = row[1]
            elif len(row) == 3:
                edges.add(tuple(row))
            else:
                raise ValueError(f'{path}: invalid or duplicate row: {line}')
    return graph(nodes, edges)


def controls(root, jar):
    for cfg, old, new in [
        ('P2pOverlap3Ranks', r'postedRecv EXCEPT ![r] = @ \cup {MinSet(rem)}',
         r'postedRecv EXCEPT ![r] = @ \cup {IF r = 0 /\ postedRecv[r] = {} THEN 1 '
         r'ELSE IF r = 0 /\ postedRecv[r] = {1} THEN 0 ELSE MinSet(rem)}'),
        ('CollectiveCrossApi3Ranks', '"header", "MAX", "u64", 10', '"header", "MAX", "u64", 5'),
    ]:
        ns, es, projected = export(root, jar, cfg)
        ms, fs, changed = export(root, jar, cfg, (old, new))
        if projected != changed or graph(ns, es) == graph(ms, fs):
            raise ValueError(f'{cfg}: negative control failed')
        print(f'{cfg}: detected mutation despite identical projected edges')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ['export', 'negative-controls']:
        p = sub.add_parser(command)
        p.add_argument('jar', type=Path)
        if command == 'export':
            p.add_argument('out', type=Path)
    p = sub.add_parser('compare')
    p.add_argument('reference', type=Path)
    p.add_argument('candidate', type=Path)
    args = parser.parse_args()
    if args.command == 'compare':
        ref, candidate = load(args.reference), load(args.candidate)
        for name, left, right in zip(['states', 'edges'], ref, candidate):
            if left != right:
                raise SystemExit(f'{name}: {len(left-right)} missing, {len(right-left)} extra; '
                                 f'example: {next(iter(left ^ right))}')
        print(f'{args.reference.name}: identical concrete states and edges')
        return
    jar = args.jar.resolve()
    if hashlib.sha256(jar.read_bytes()).hexdigest() != JAR_SHA:
        parser.error('expected the pinned TLC v1.7.4 jar')
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.check_output(['git', 'archive', PIN, 'spec/tla'],
                                          cwd=Path(__file__).resolve().parents[2])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter='data')
        root = Path(tmp) / 'spec/tla'
        if args.command == 'negative-controls':
            controls(root, jar)
            return
        args.out.mkdir(parents=True, exist_ok=True)
        for cfg in BASELINE:
            nodes, edges, _ = export(root, jar, cfg)
            with (args.out / f'{cfg}.jsonl').open('w') as out:
                for row in [*nodes.items(), *sorted(edges)]:
                    print(canonical(row), file=out)


if __name__ == '__main__':
    main()
