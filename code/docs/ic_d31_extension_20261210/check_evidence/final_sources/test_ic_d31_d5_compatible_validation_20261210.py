"""Validate the explicit final d5 D31 selection without choosing a layout.

Before running, the coordinating process must create
code/docs/ic_d31_extension_20261210/compatible/selection.json containing:
  {"source_layout": "<project-relative or absolute JSON path>",
   "source_sha256": "<SHA-256 of the exact source bytes>",
   "reason": "<selection rationale>"}
The source is frozen byte-for-byte. Original 28-site artifacts are untouched.
Each test can be selected separately through collab.sh check.
"""
from pathlib import Path
import shutil

import stim

import ic_d31_extension_20261210 as ex
import ic_d5_spaced_branches_20261209 as branches
import test_ic_edge_first_validation_20261207 as v
from test_ic_d5_d23_recheck_20261209 import exact_channel


OUT = ex.OUT / 'compatible'
SELECTION = OUT / 'selection.json'
LAYOUT = OUT / 'layouts/d5_D31.json'
VALIDATION = OUT / 'validation/d5_D31'


def _selection():
    selection = ex.read(SELECTION)
    source = Path(selection['source_layout'])
    if not source.is_absolute():
        source = ex.ROOT / source
    source = source.resolve(strict=True)
    source.relative_to(ex.ROOT)
    assert source != LAYOUT.resolve(), 'Select a source proposal, not the destination.'
    assert ex.study.sha(source) == selection['source_sha256']
    assert selection['reason'].strip()
    proposal = ex.read(source)
    assert proposal['d'] == 5 and proposal['D'] == 31
    assert proposal['layout']['N'] == len(proposal['layout']['selected'])
    assert set(proposal['canonical_jobs']) == {s['job'] for s in proposal['layout']['selected']}
    return selection, source, proposal


def _frozen_layout():
    selection, source, proposal = _selection()
    assert LAYOUT.read_bytes() == source.read_bytes()
    frozen = ex.read(OUT / 'frozen_selection.json')
    assert frozen['selection_sha256'] == ex.study.sha(SELECTION)
    assert frozen['source_sha256'] == frozen['frozen_layout_sha256'] == ex.study.sha(LAYOUT)
    assert frozen['source_layout'] == str(source.relative_to(ex.ROOT))
    return proposal


def test_01_freeze_selected_layout():
    selection, source, proposal = _selection()
    LAYOUT.parent.mkdir(parents=True, exist_ok=True)
    if LAYOUT.exists():
        assert LAYOUT.read_bytes() == source.read_bytes()
    else:
        shutil.copyfile(source, LAYOUT)
    frozen = dict(
        completed=True, d=5, D=31, N=proposal['layout']['N'],
        canonical_jobs=proposal['canonical_jobs'],
        source_layout=str(source.relative_to(ex.ROOT)), source_sha256=ex.study.sha(source),
        frozen_layout=str(LAYOUT.relative_to(ex.ROOT)), frozen_layout_sha256=ex.study.sha(LAYOUT),
        selection_file=str(SELECTION.relative_to(ex.ROOT)), selection_sha256=ex.study.sha(SELECTION),
        selection_reason=selection['reason'], exact_source_bytes_preserved=True,
        layout_selected_by_this_driver=False,
        source_script_sha256=ex.study.sha(__file__))
    path = OUT / 'frozen_selection.json'
    if path.exists():
        assert ex.read(path) == frozen
    else:
        ex.write(path, frozen)


def test_02_parallel_ic_million(monkeypatch):
    _frozen_layout()
    ex.configure()
    monkeypatch.setattr(v, 'LAYOUTS', OUT / 'layouts')
    monkeypatch.setattr(v, 'OUT', OUT / 'validation')
    v.test_parallel_ic_million(5, 31)
    ic = ex.read(VALIDATION / 'ic_million.json')
    assert ic['completed'] and ic['shots'] == 1_000_000
    assert ic['layout_sha256'] == ex.study.sha(LAYOUT)
    _frozen_layout()


def test_03_accept_canonical():
    layout = _frozen_layout()
    ex.configure()
    sources, exact = {}, {}
    for jobid in layout['canonical_jobs']:
        choices = []
        for path in (ex.OUT / 'attempts/d5').glob(f'j{jobid:04d}_*/result.json'):
            row = ex.read(path)
            if row.get('completed') and row.get('passed'):
                choices.append((path, row))
        assert choices, f'd5 job{jobid} still unvalidated'
        path, row = sorted(choices, key=lambda item: str(item[0]))[0]
        assert (row['d'], row['D'], row['job']) == (5, 31, jobid)
        circuit_path = path.with_suffix('.stim')
        circuit = stim.Circuit(circuit_path.read_text())
        assert ex.study.atlas.cmp.digest(circuit) == row['circuit_sha256']
        example, initial, final = v.saved_example(row, circuit)
        exact[str(jobid)] = exact_channel(example, initial, final,
                                         row['audit']['complete_channel'])
        for site in layout['layout']['selected']:
            if site['job'] != jobid:
                continue
            used = {30 + 1j ** site['turn'] * (q - 30) for q in example.required_qubits}
            assert used <= ex.study.allocation(31)
            if row['origin_xy'] != [0, 0]:
                assert used <= ex.make_surface_code(31, 31).used_set
        destination = VALIDATION / f'jobs/{jobid:04d}.json'
        ex.write(destination, dict(row,
            accepted_source=str(path.relative_to(ex.ROOT)),
            accepted_source_sha256=ex.study.sha(path)))
        shutil.copyfile(circuit_path, destination.with_suffix('.stim'))
        sources[str(path.relative_to(ex.ROOT))] = ex.study.sha(path)
        sources[str(circuit_path.relative_to(ex.ROOT))] = ex.study.sha(circuit_path)
    ex.write(VALIDATION / 'canonical_acceptance.json', dict(
        completed=True, exact_signed_channels=exact, source_sha256=sources,
        layout_sha256=ex.study.sha(LAYOUT), selection_sha256=ex.study.sha(SELECTION),
        source_script_sha256=ex.study.sha(__file__)))
    _frozen_layout()


def test_04_all_winners_and_adaptive_trials(monkeypatch):
    layout = _frozen_layout()
    acceptance = ex.read(VALIDATION / 'canonical_acceptance.json')
    assert acceptance['completed'] and acceptance['layout_sha256'] == ex.study.sha(LAYOUT)
    assert acceptance['selection_sha256'] == ex.study.sha(SELECTION)
    ex.configure()
    monkeypatch.setattr(v, 'LAYOUTS', OUT / 'layouts')
    monkeypatch.setattr(v, 'OUT', OUT / 'validation')
    branches.test_all_winners_in_full_parallel_layout(5, 31)
    result = ex.read(VALIDATION / 'branch_validation.json')
    assert result['completed']
    assert result['N'] == result['validated_branches'] == layout['layout']['N']
    assert result['unresolved_branches'] == result['trials_with_unresolved_winner'] == 0
    assert result['adaptive_trials'] == 10_000
    assert result['layout_sha256'] == ex.study.sha(LAYOUT)
    _frozen_layout()
