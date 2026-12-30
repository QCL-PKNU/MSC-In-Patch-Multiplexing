"""Reproduce the full-layout paper data, or collect an independent fixed-N run.

``analyze`` uses the compact exact sufficient statistics shipped with the paper.
``prepare`` / ``run`` create new, isolated samples. No AI or network calls occur.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import sys

import numpy as np

from . import statistics

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'reproduction/experiments'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def _sync_directory(path):
    handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _mkdir(path):
    path = Path(path)
    if not path.exists():
        _mkdir(path.parent)
        path.mkdir(exist_ok=True)
        _sync_directory(path.parent)


def write(path, value):
    path = Path(path)
    _mkdir(path.parent)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    _sync_directory(path.parent)


def save_arrays(path, value):
    path = Path(path)
    _mkdir(path.parent)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    _sync_directory(path.parent)


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return dict(values)


def csv_write(path, rows):
    _mkdir(Path(path).parent)
    if not rows:
        Path(path).write_text('')
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _paired(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['d'], row['D'], row['p']), {})[row['method']] = row
    return [statistics.comparison(pair['Gidney'], pair['Multiplexing'])
            for _, pair in sorted(groups.items()) if set(pair) == {'Gidney', 'Multiplexing'}]


def precision_report(comparisons):
    rows = []
    for row in comparisons:
        width = .1 if row['p'] == .001 else .2
        metrics = {}
        for prefix, key in (('cost', 'cost_ratio'), ('rounds', 'rounds_ratio')):
            value, lower, upper = row[key], row[prefix+'_low95'], row[prefix+'_high95']
            defined = all(x is not None and math.isfinite(x) and x > 0 for x in (value, lower, upper))
            metrics[prefix] = dict(point=value, low95=lower, high95=upper,
                target_met=bool(defined and lower >= (1-width)*value and upper <= (1+width)*value))
        rows.append(dict(d=row['d'], D=row['D'], p=row['p'], target_relative_width=width,
                         metrics=metrics, target_met=all(v['target_met'] for v in metrics.values())))
    return dict(rows=rows, all_targets_met=all(r['target_met'] for r in rows),
                confidence='pointwise 95%; not simultaneous across cells',
                intervals_clipped=False, outcome_dependent_extension=False)


def analyze(data=DATA, output=None):
    """Recalculate every mean and confidence interval from exact integer totals."""
    source = Path(data) / 'sufficient_statistics.json'
    payload = read(source)
    rows = [statistics.finalize_record(arm['statistics'], arm['metadata']) for arm in payload['arms']]
    comparisons = _paired(rows)
    report = precision_report(comparisons)
    if output is not None:
        output = Path(output)
        csv_write(output/'records.csv', rows)
        csv_write(output/'comparisons.csv', comparisons)
        write(output/'precision_targets.json', report)
        write(output/'provenance.json', dict(source_sha256=digest(source),
            source='published sufficient statistics', independent_new_samples=0,
            arms=len(rows), comparisons=len(comparisons), pointwise_confidence=.95))
    return rows, comparisons, report


def _source_hashes():
    from . import _sampling, _models, _conditioned, _certificates, _upstream_desaturation
    modules = (sys.modules[__name__], statistics, _sampling, _models,
               _conditioned, _certificates, _upstream_desaturation)
    from . import circuits
    source_root = Path(__file__).resolve().parents[1]
    paths = {Path(module.__file__).resolve() for module in (*modules, circuits)}
    # Include the retained decoder and geometry helper closure. Pinning these
    # packages also catches a changed lazy import before a later block uses it.
    for package in ('cultiv', 'gen', 'latte'):
        paths.update((source_root/package).rglob('*.py'))
    return {str(path.relative_to(source_root)): digest(path) for path in sorted(paths)}


def _versions():
    import stim, pymatching, scipy
    return dict(numpy=np.__version__, stim=stim.__version__, pymatching=pymatching.__version__,
                scipy=scipy.__version__, python=sys.version.split()[0])


def _cell_key(cell):
    return f"d{cell['d']}/D{cell['D']}/p{cell['p']:04d}/{cell['method']}"


def _input_identity(case):
    """Pin the frozen scientific inputs independently of absolute file paths."""
    value = dict(d=case['d'], D=case['D'], p=case['p'], method=case['method'],
        prefix=str(case['prefix']), groups=case['groups'], timing=case['timing'],
        tails=[dict(circuit=str(t['circuit']), profile=t['profile'], rep=t['rep']) for t in case['tails']],
        references={str(k): str(v) for k, v in case['references'].items()},
        metadata=case['decoder_metadata'])
    if case.get('full_circuit') is not None:
        value['full_circuit'] = str(case['full_circuit'])
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()).encode()).hexdigest()


def prepare(output, *, data=DATA, distances=(3, 5), final_distances=(15, 19, 23, 27, 31),
            rates=(.001, .002, .003, .004), methods=('Gidney', 'Multiplexing'),
            shots=None, published_counts=False, seed=None, block_size=None):
    """Freeze counts, inputs and seeds before collecting a single observation."""
    from .circuits import load_case
    output = Path(output).resolve()
    if not set(distances) <= {3, 5} or not set(final_distances) <= {15, 19, 23, 27, 31}:
        raise ValueError('Unsupported d or D in the requested selection')
    if not set(rates) <= {.001, .002, .003, .004}:
        raise ValueError('The full-layout published grid uses p=.001,.002,.003,.004')
    if not set(methods) <= {'Gidney', 'Multiplexing'}:
        raise ValueError('Unsupported method')
    if (output/'plan.json').exists():
        raise FileExistsError('A plan already exists; resume it instead of replacing it')
    if shots is None and not published_counts:
        raise ValueError('Specify --shots for a small independent run or --published-counts')
    if shots is not None and (shots <= 0 or published_counts):
        raise ValueError('Use a positive --shots count, independently of --published-counts')
    frozen = read(Path(data)/'fixed_plan.json')
    rates = {round(p*10000) for p in rates}
    cells = []
    for original in frozen['cells']:
        if (original['d'] not in distances or original['D'] not in final_distances
                or original['p'] not in rates or original['method'] not in methods):
            continue
        c = dict(original)
        c.pop('model', None)
        c['shots'] = original['shots'] if published_counts else shots
        c['block_size'] = block_size or min(original['block_size'], c['shots'])
        if c['block_size'] <= 0:
            raise ValueError('Block size must be positive')
        c['blocks'] = math.ceil(c['shots']/c['block_size'])
        case = load_case(c['d'], c['D'], c['p']/10000, c['method'])
        c['input_identity'] = _input_identity(case)
        cells.append(c)
    if not cells:
        raise ValueError('The requested parameters select no published conditions')
    root_seed = seed or secrets.token_hex(16)
    if int(root_seed, 16) < 0:
        raise ValueError('Seed must be a nonnegative hexadecimal integer')
    plan = dict(schema=1, study='full-layout-independent-reproduction',
        created_at=datetime.now(timezone.utc).isoformat(), seed=root_seed,
        software=_versions(), source_sha256=_source_hashes(), cells=cells,
        published_plan_sha256=digest(Path(data)/'fixed_plan.json'),
        total_attempts=sum(c['shots'] for c in cells),
        total_blocks=sum(c['blocks'] for c in cells),
        fixed_N=True, pooled_with_published=False, outcome_dependent_extension=False,
        small_run=not published_counts, gap_db=20, memory_cycles=10,
        ai_calls=False, precision_guaranteed=False)
    write(output/'plan.json', plan)
    return plan


def _verify_plan(output):
    plan = read(Path(output)/'plan.json')
    if plan['source_sha256'] != _source_hashes() or plan['software'] != _versions():
        raise ValueError('Pinned software changed; do not resume into different semantics')
    assert plan['fixed_N'] and not plan['pooled_with_published'] and not plan['outcome_dependent_extension']
    return plan


def _block_home(output, cell, part):
    return Path(output)/'cells'/_cell_key(cell)/f'b{part:06d}'


def _verify_block(output, cell, part, plan_hash):
    folder = _block_home(output, cell, part)
    record = read(folder/'committed.json')
    if record['plan_sha256'] != plan_hash or record['cell'] != _cell_key(cell) or record['part'] != part:
        raise ValueError('Block belongs to a different fixed plan')
    for name, expected in record['files_sha256'].items():
        if digest(folder/name) != expected:
            raise ValueError(f'Checkpoint integrity failure: {folder/name}')
    return record


def _run_cell(task):
    output, cell, plan = task
    from .circuits import load_case
    from ._models import ModelStore
    from . import _sampling
    output = Path(output)
    plan_hash = digest(output/'plan.json')
    case = load_case(cell['d'], cell['D'], cell['p']/10000, cell['method'])
    if _input_identity(case) != cell['input_identity']:
        raise ValueError('Frozen circuit inputs changed since planning')
    models = ModelStore(case, output/'model_cache'/_cell_key(cell))
    for part in range(cell['blocks']):
        if (output/'STOP_REQUESTED').exists():
            return False
        home = _block_home(output, cell, part)
        if (home/'committed.json').exists():
            _verify_block(output, cell, part, plan_hash)
            continue
        count = min(cell['block_size'], cell['shots']-part*cell['block_size'])
        seed = _sampling.block_seed(plan['seed'], case, part)
        raw_path, decoded_path = home/'raw.npz', home/'decoded.npz'
        if (home/'sampled.json').exists():
            sampled = read(home/'sampled.json')
            if sampled != dict(seed=seed, plan_sha256=plan_hash, raw_sha256=digest(raw_path), shots=count):
                raise ValueError('Sample checkpoint integrity failure')
            raw = arrays(raw_path)
        else:
            raw = _sampling.sample(case, models, count, seed)
            save_arrays(raw_path, raw)
            write(home/'sampled.json', dict(seed=seed, plan_sha256=plan_hash,
                                          raw_sha256=digest(raw_path), shots=count))
        raw_hash = digest(raw_path)
        def checkpoint(key, value):
            path = home/'certificates'/f'{key}.json'
            if value is None:
                if not path.exists():
                    return None
                saved = read(path)
                if saved['raw_sha256'] != raw_hash or saved['plan_sha256'] != plan_hash:
                    raise ValueError('Certificate belongs to another raw sample or plan')
                encoded = json.dumps(saved['certificate'], sort_keys=True).encode()
                if hashlib.sha256(encoded).hexdigest() != saved['certificate_sha256']:
                    raise ValueError('Certificate checkpoint integrity failure')
                return saved['certificate']
            write(path, dict(raw_sha256=raw_hash, plan_sha256=plan_hash, certificate=value,
                certificate_sha256=hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()))
        if (home/'decoded.json').exists():
            marker = read(home/'decoded.json')
            if marker != dict(raw_sha256=raw_hash, decoded_sha256=digest(decoded_path), plan_sha256=plan_hash):
                raise ValueError('Decoded checkpoint integrity failure')
            decoded = arrays(decoded_path)
        else:
            decoded = _sampling.decode(case, models, raw, checkpoint)
            save_arrays(decoded_path, decoded)
            write(home/'decoded.json', dict(raw_sha256=raw_hash,
                decoded_sha256=digest(decoded_path), plan_sha256=plan_hash))
        stats, stages = _sampling.account(case, raw, decoded)
        assert stats['n'] == count
        files = [raw_path, decoded_path, home/'sampled.json', home/'decoded.json',
                 *sorted((home/'certificates').glob('*.json'))]
        write(home/'committed.json', dict(cell=_cell_key(cell), part=part, seed=seed,
            plan_sha256=plan_hash, statistics=stats, stages=stages,
            files_sha256={str(f.relative_to(home)): digest(f) for f in files}))
    return True


def status(output):
    output = Path(output)
    if not (output/'plan.json').exists():
        return dict(prepared=False, completed=False)
    plan = read(output/'plan.json')
    completed = list((output/'cells').glob('**/committed.json'))
    return dict(prepared=True, completed=(output/'completed.json').exists(),
                paused=(output/'STOP_REQUESTED').exists(), completed_blocks=len(completed),
                total_blocks=plan['total_blocks'], total_attempts=plan['total_attempts'])


def release(output):
    from .circuits import load_case
    from . import _sampling
    output = Path(output)
    plan = _verify_plan(output)
    plan_hash = digest(output/'plan.json')
    rows, arms = [], []
    for cell in plan['cells']:
        case = load_case(cell['d'], cell['D'], cell['p']/10000, cell['method'])
        if _input_identity(case) != cell['input_identity']:
            raise ValueError('Circuit changed before final raw reaccounting')
        records = [_verify_block(output, cell, part, plan_hash) for part in range(cell['blocks'])]
        for part, record in enumerate(records):
            folder = _block_home(output, cell, part)
            audited, stages = _sampling.account(case, arrays(folder/'raw.npz'), arrays(folder/'decoded.npz'))
            if audited != record['statistics'] or stages != record['stages']:
                raise ValueError('Final raw reaccounting differs from the committed counters')
        aggregate = statistics.merge_stats(r['statistics'] for r in records)
        assert aggregate['n'] == cell['shots']
        metadata = dict(d=cell['d'], D=cell['D'], p=cell['p']/10000, N=cell['N'],
            method=cell['method'], sample_origin='new-independent-fixed-N', pooled_with_prior=False,
            **{key: sum(r['stages'][key] for r in records) for key in ('ic', 'escape', 'memory')})
        rows.append(statistics.finalize_record(aggregate, metadata))
        arms.append(dict(metadata=metadata, statistics=aggregate))
    comparisons = _paired(rows)
    report = precision_report(comparisons)
    home = output/'release'
    csv_write(home/'records.csv', rows)
    csv_write(home/'comparisons.csv', comparisons)
    write(home/'sufficient_statistics.json', dict(schema=1, arms=arms))
    write(home/'precision_targets.json', report)
    write(output/'completed.json', dict(completed=True, plan_sha256=plan_hash,
        total_attempts=plan['total_attempts'], total_blocks=plan['total_blocks'],
        precision_targets_met=report['all_targets_met'], small_run=plan['small_run'],
        raw_reaccounting_verified=True,
        files_sha256={str(f.relative_to(output)): digest(f) for f in home.iterdir() if f.is_file()}))
    return rows, comparisons


def run(output, *, workers=1, resume=False, max_cells=None):
    output = Path(output).resolve()
    if workers < 1:
        raise ValueError('workers must be positive')
    plan = _verify_plan(output)
    _mkdir(output)
    with (output/'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/'completed.json').exists():
            completed = read(output/'completed.json')
            assert completed['plan_sha256'] == digest(output/'plan.json')
            for name, expected in completed['files_sha256'].items():
                assert digest(output/name) == expected
            return 0
        if (output/'STOP_REQUESTED').exists():
            if not resume:
                return 75
            (output/'STOP_REQUESTED').unlink()
            _sync_directory(output)
        old_handlers = {}
        def pause(_signum, _frame):
            write(output/'STOP_REQUESTED', dict(reason='signal'))
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, pause)
        try:
            cells = plan['cells'][:max_cells] if max_cells else plan['cells']
            tasks = [(str(output), cell, plan) for cell in cells]
            if workers == 1:
                for task in tasks:
                    if not _run_cell(task):
                        return 75
            else:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    if not all(pool.map(_run_cell, tasks)):
                        return 75
            if max_cells and max_cells < len(plan['cells']):
                return 75
            if (output/'STOP_REQUESTED').exists():
                return 75
            release(output)
            return 0
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('analyze', 'prepare', 'run', 'status', 'stop'))
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--d', type=int, nargs='+', choices=(3, 5))
    parser.add_argument('--D', type=int, nargs='+', choices=(15, 19, 23, 27, 31))
    parser.add_argument('--p', type=float, nargs='+', choices=(.001, .002, .003, .004))
    parser.add_argument('--method', nargs='+', choices=('Gidney', 'Multiplexing'))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--shots', type=int)
    selection.add_argument('--published-counts', action='store_true')
    parser.add_argument('--block-size', type=int)
    parser.add_argument('--seed', help='Hexadecimal seed; otherwise generated and frozen in the plan')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'analyze':
        rows, comparisons, report = analyze(args.data, args.out)
        print(json.dumps(dict(arms=len(rows), comparisons=len(comparisons), new_samples=0,
                             precision_targets_met=report['all_targets_met'])))
        return 0
    if args.out is None:
        parser.error('--out is required for independent experiment state')
    if args.command == 'status':
        print(json.dumps(status(args.out)))
        return 0
    if args.command == 'stop':
        if not (args.out/'plan.json').exists():
            parser.error('No prepared experiment at --out')
        write(args.out/'STOP_REQUESTED', dict(reason='explicit stop'))
        return 0
    explicit_settings = any(value is not None for value in
        (args.d, args.D, args.p, args.method, args.shots, args.block_size, args.seed)) or args.published_counts
    if args.command == 'run' and (args.out/'plan.json').exists() and explicit_settings:
        parser.error('Existing plans are immutable; omit selection/count/seed settings when resuming')
    if args.resume and not (args.out/'plan.json').exists():
        parser.error('--resume requires an existing plan')
    if args.command == 'prepare' or not (args.out/'plan.json').exists():
        prepare(args.out, data=args.data, distances=args.d or [3, 5],
                final_distances=args.D or [15, 19, 23, 27, 31],
                rates=args.p or [.001, .002, .003, .004],
                methods=args.method or ['Gidney', 'Multiplexing'], shots=args.shots,
                published_counts=args.published_counts, seed=args.seed, block_size=args.block_size)
    if args.command == 'prepare':
        print(json.dumps(status(args.out)))
        return 0
    return run(args.out, workers=args.workers, resume=args.resume)


if __name__ == '__main__':
    raise SystemExit(main())
