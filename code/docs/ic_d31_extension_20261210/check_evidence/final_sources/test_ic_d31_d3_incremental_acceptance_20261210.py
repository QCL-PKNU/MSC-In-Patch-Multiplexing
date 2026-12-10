"""Freeze and accept D31 d3 canonical circuits independently in four workers.

Run only through collab.sh check. The available-only selector never publishes
canonical_acceptance.json. The complete selector reuses verified identical
parts and publishes only after all eighteen canonical jobs have passed the
same digest, exact signed-channel and rotated hardware checks as the original
D31 canonical acceptance test. A frozen source is never replaced by a later
passing attempt. Existing circuit audits are consumed without changing them.
"""
from pathlib import Path
import fcntl
import hashlib
import json
import multiprocessing

import stim

import ic_d31_extension_20261210 as ex
import test_ic_d31_validation_20261210 as baseline
import test_ic_d5_d23_recheck_20261209 as exact_checker
import test_ic_edge_first_validation_20261207 as v


LAYOUT = ex.OUT / 'layouts/d3_D31.json'
OUT = ex.OUT / 'validation/d3_D31'
PARTS = OUT / 'canonical_parts'
EXPECTED_CANONICAL = 18


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _relative(path):
    return str(path.relative_to(ex.ROOT))


def _preserve_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == data, f'Frozen artifact differs: {path}'
    else:
        path.write_bytes(data)


def _preserve_json(path, value):
    if path.exists():
        assert ex.read(path) == value, f'Frozen evidence differs: {path}'
    else:
        ex.write(path, value)


def _code_hashes():
    paths = {Path(__file__).resolve(), Path(ex.__file__).resolve(),
        Path(baseline.__file__).resolve(), Path(exact_checker.__file__).resolve(),
        Path(v.__file__).resolve(), Path(ex.study.__file__).resolve(),
        Path(ex.study.atlas.__file__).resolve(),
        *sorted((ex.ROOT / 'code/src').rglob('*.py')),
        *sorted((ex.ROOT / 'code/src').rglob('*.json'))}
    return {_relative(path): ex.study.sha(path) for path in sorted(paths)}


def _context():
    layout = ex.read(LAYOUT)
    jobs = layout['canonical_jobs']
    assert (layout['d'], layout['D']) == (3, 31)
    assert len(jobs) == len(set(jobs)) == EXPECTED_CANONICAL
    assert set(jobs) == {site['job'] for site in layout['layout']['selected']}
    assert layout['layout']['N'] == len(layout['layout']['selected']) == 4 * len(jobs)
    return dict(layout_sha256=ex.study.sha(LAYOUT),
        source_script_sha256=ex.study.sha(__file__), source_code_sha256=_code_hashes())


def _check_context(context):
    assert ex.study.sha(LAYOUT) == context['layout_sha256']
    assert ex.study.sha(__file__) == context['source_script_sha256']
    assert _code_hashes() == context['source_code_sha256']


def _verify_frozen_source(jobid, context):
    folder = PARTS / f'{jobid:04d}'
    selection = ex.read(folder / 'selection.json')
    assert (selection['d'], selection['D'], selection['job']) == (3, 31, jobid)
    assert all(selection[key] == value for key, value in context.items())
    source = ex.ROOT / selection['accepted_source']
    source.resolve(strict=True).relative_to(ex.ROOT)
    circuit_source = source.with_suffix('.stim')
    assert set(selection['source_sha256']) == {_relative(source), _relative(circuit_source)}
    for path in (source, circuit_source):
        assert ex.study.sha(path) == selection['source_sha256'][_relative(path)]
    # selection.json is written before snapshots. An interrupted copy can be
    # resumed from that same pinned source, never by selecting another attempt.
    _preserve_bytes(folder / 'source.json', source.read_bytes())
    _preserve_bytes(folder / 'source.stim', circuit_source.read_bytes())
    assert ex.study.sha(folder / 'source.json') == selection['source_sha256'][_relative(source)]
    assert ex.study.sha(folder / 'source.stim') == selection['source_sha256'][_relative(circuit_source)]
    row = ex.read(folder / 'source.json')
    assert (row['d'], row['D'], row['job']) == (3, 31, jobid)
    assert row['completed'] and row['passed']
    return selection, row


def _freeze_available(jobid, context):
    folder = PARTS / f'{jobid:04d}'
    if (folder / 'selection.json').exists():
        _verify_frozen_source(jobid, context)
        return True
    for path in sorted((ex.OUT / 'attempts/d3').glob(f'j{jobid:04d}_*/result.json')):
        data = path.read_bytes()
        try:
            row = json.loads(data)
        except json.JSONDecodeError:
            # An active worker may be replacing its progress JSON. It cannot
            # provide an acceptable completed witness in this observation.
            continue
        if not (row.get('completed') and row.get('passed')):
            continue
        assert (row['d'], row['D'], row['job']) == (3, 31, jobid)
        circuit_path = path.with_suffix('.stim')
        circuit_data = circuit_path.read_bytes()
        sources = {_relative(path): _sha_bytes(data),
                   _relative(circuit_path): _sha_bytes(circuit_data)}
        assert all(ex.study.sha(ex.ROOT / name) == digest for name, digest in sources.items())
        selection = dict(d=3, D=31, job=jobid, accepted_source=_relative(path),
            source_sha256=sources, **context)
        _preserve_json(folder / 'selection.json', selection)
        _verify_frozen_source(jobid, context)
        return True
    return False


def _verify_part(jobid, context):
    selection, row = _verify_frozen_source(jobid, context)
    folder = PARTS / f'{jobid:04d}'
    part = ex.read(folder / 'exact_part.json')
    assert part['completed'] and (part['d'], part['D'], part['job']) == (3, 31, jobid)
    assert all(part[key] == value for key, value in context.items())
    assert part['selection_sha256'] == ex.study.sha(folder / 'selection.json')
    assert part['source_sha256'] == selection['source_sha256']
    assert part['circuit_sha256'] == row['circuit_sha256']
    assert set(part['exact_signed_channel']) == set('XYZ')
    assert all(value['holds'] and not value['opposite_holds']
               for value in part['exact_signed_channel'].values())
    layout = ex.read(LAYOUT)
    sites = [site for site in layout['layout']['selected'] if site['job'] == jobid]
    assert part['rotated_site_indices'] == [site['index'] for site in sites]
    destination = OUT / f'jobs/{jobid:04d}.json'
    expected_row = dict(row, accepted_source=selection['accepted_source'],
        accepted_source_sha256=selection['source_sha256'][selection['accepted_source']])
    assert ex.read(destination) == expected_row
    for path, digest in part['copied_evidence_sha256'].items():
        assert ex.study.sha(ex.ROOT / path) == digest
    assert set(part['copied_evidence_sha256']) == {
        _relative(destination), _relative(destination.with_suffix('.stim'))}
    assert destination.with_suffix('.stim').read_bytes() == (folder / 'source.stim').read_bytes()
    return part


def _accept_job(task):
    jobid, context = task
    ex.configure()
    _check_context(context)
    folder = PARTS / f'{jobid:04d}'
    if (folder / 'exact_part.json').exists():
        part = _verify_part(jobid, context)
        _check_context(context)
        return dict(job=jobid, reused=True, exact_part_sha256=ex.study.sha(folder / 'exact_part.json'))
    selection, row = _verify_frozen_source(jobid, context)
    circuit = stim.Circuit((folder / 'source.stim').read_text())
    assert ex.study.atlas.cmp.digest(circuit) == row['circuit_sha256']
    example, initial, final = v.saved_example(row, circuit)
    exact = exact_checker.exact_channel(example, initial, final, row['audit']['complete_channel'])
    sites = [site for site in ex.read(LAYOUT)['layout']['selected'] if site['job'] == jobid]
    for site in sites:
        used = {30 + 1j ** site['turn'] * (q - 30) for q in example.required_qubits}
        assert used <= ex.study.allocation(31)
        if row['origin_xy'] != [0, 0]:
            assert used <= ex.make_surface_code(31, 31).used_set
    _check_context(context)
    _verify_frozen_source(jobid, context)
    destination = OUT / f'jobs/{jobid:04d}.json'
    _preserve_json(destination, dict(row, accepted_source=selection['accepted_source'],
        accepted_source_sha256=selection['source_sha256'][selection['accepted_source']]))
    _preserve_bytes(destination.with_suffix('.stim'), (folder / 'source.stim').read_bytes())
    part = dict(completed=True, d=3, D=31, job=jobid, **context,
        selection_sha256=ex.study.sha(folder / 'selection.json'),
        source_sha256=selection['source_sha256'], circuit_sha256=row['circuit_sha256'],
        exact_signed_channel=exact, rotated_site_indices=[site['index'] for site in sites],
        copied_evidence_sha256={_relative(path): ex.study.sha(path)
            for path in (destination, destination.with_suffix('.stim'))})
    _preserve_json(folder / 'exact_part.json', part)
    _verify_part(jobid, context)
    return dict(job=jobid, reused=False, exact_part_sha256=ex.study.sha(folder / 'exact_part.json'))


def _run(*, require_complete):
    PARTS.mkdir(parents=True, exist_ok=True)
    # Separate selectors must not compete to freeze sources or publish parts.
    with (PARTS / 'driver.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        context = _context()
        layout = ex.read(LAYOUT)
        jobs = layout['canonical_jobs']
        _preserve_bytes(PARTS / 'driver_source.py', Path(__file__).read_bytes())
        _preserve_bytes(PARTS / 'layout.json', LAYOUT.read_bytes())
        _preserve_json(PARTS / 'source_code_sha256.json', context['source_code_sha256'])
        # Earlier progress/summary records also pin the completed part bytes.
        # Do this before replacing progress metadata for the next selector.
        for name in ('available_progress.json', 'available_summary.json',
                     'complete_progress.json', 'complete_summary.json'):
            prior_path = PARTS / name
            if prior_path.exists():
                prior = ex.read(prior_path)
                assert all(prior[key] == value for key, value in context.items())
                for record in prior.get('parts', []):
                    assert record['job'] in jobs
                    path = PARTS / f"{record['job']:04d}/exact_part.json"
                    assert ex.study.sha(path) == record['exact_part_sha256']
        available = [jobid for jobid in jobs if _freeze_available(jobid, context)]
        remaining = [jobid for jobid in jobs if jobid not in available]
        mode = 'complete' if require_complete else 'available'
        records = []
        summary = dict(mode=mode, check_completed=False,
            canonical_acceptance_published=False, canonical_jobs=jobs,
            available_at_start=available, remaining_jobs=remaining, **context)
        ex.write(PARTS / f'{mode}_progress.json', dict(summary, parts=records))
        if available:
            with multiprocessing.get_context('spawn').Pool(4) as pool:
                for record in pool.imap_unordered(_accept_job,
                        [(jobid, context) for jobid in available]):
                    records.append(record)
                    ex.write(PARTS / f'{mode}_progress.json', dict(summary, parts=records))
        _check_context(context)
        parts = {jobid: _verify_part(jobid, context) for jobid in available}
        for record in records:
            path = PARTS / f"{record['job']:04d}/exact_part.json"
            assert ex.study.sha(path) == record['exact_part_sha256']
        summary.update(check_completed=True, accepted_canonical_jobs=available,
            accepted_sites=sum(site['job'] in parts for site in layout['layout']['selected']),
            parts=sorted(records, key=lambda record: record['job']))
        ex.write(PARTS / f'{mode}_summary.json', summary)
        if not require_complete:
            return
        assert not remaining, f'D31 d3 canonical sources remain unvalidated: {remaining}'
        assert len(parts) == EXPECTED_CANONICAL
        sources = {}
        for part in parts.values():
            for path, digest in part['source_sha256'].items():
                assert path not in sources or sources[path] == digest
                sources[path] = digest
        acceptance = dict(completed=True,
            exact_signed_channels={str(jobid): parts[jobid]['exact_signed_channel'] for jobid in jobs},
            source_sha256=sources, **context,
            canonical_parts_sha256={_relative(PARTS / f'{jobid:04d}/exact_part.json'):
                ex.study.sha(PARTS / f'{jobid:04d}/exact_part.json') for jobid in jobs})
        _preserve_json(OUT / 'canonical_acceptance.json', acceptance)
        summary['canonical_acceptance_published'] = True
        summary['canonical_acceptance_sha256'] = ex.study.sha(OUT / 'canonical_acceptance.json')
        ex.write(PARTS / f'{mode}_summary.json', summary)


def test_01_accept_available_canonical():
    _run(require_complete=False)


def test_02_complete_canonical_acceptance():
    _run(require_complete=True)
