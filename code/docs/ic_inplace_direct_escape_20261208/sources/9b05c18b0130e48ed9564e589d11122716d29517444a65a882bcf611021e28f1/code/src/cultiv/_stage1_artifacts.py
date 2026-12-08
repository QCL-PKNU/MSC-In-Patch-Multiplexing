"""Stage-1 candidate-circuit-validation artifact contract, round 2 (plan-12 R11, plan-14/15/16).

Closed inventory under ``code/assets/gen/lifetime_cost/packing_stage1_r2/`` (``packing_stage1/`` of
impl-01 is superseded, kept byte-for-byte and excluded from ``verify``):

* ``stage1_contract.json.gz``          R1 output contract, R2 static winner records, h2, h3 (R8)
* ``stage1_r2_escape_outputs.json.gz`` R2 actual Escape output extraction for every (dcolor, corner)
* ``stage1_cell_d{d}_{env}_c{c}.json.gz`` x24  final per-cell classification (R3-R6, R9)
* ``stage1_best_d3_{env}_c{c}.json.gz`` x12    class best-path full checks (R3, R5, R6, R10, R14, R15, slices)
* ``stage1_slices_d3_{env}_c{c}.json.gz`` x12  slice diagnostics of the fail:R6 source windows
* ``stage1_opp_d3_{env}_c{c}_p{k}.json.gz``    per-path R7 evidence (parts of OPP_PART_SIZE paths)
* ``stage1_fixtures.json``             R4/R6 gate fixtures, R7 fixtures, R14 controls, closures, ...
* ``stage1_layout_d3.svg`` / ``stage1_layout_d5.svg`` and ``stage1_manifest.json``

Verdicts are re-derived, never read: ``derive_row`` applies (1) evidence validation of every check
record the path used (status-specific required fields, G_tool, propagation premises, ``r14_check`` /
``r15_check`` evidence errors, R3 consumers) -- any error makes the path ``tool_failure`` with the
scientific evidence kept as secondary -- and (2) the R9 priority to the valid candidate results.
Cells end on one of two terminal paths: ``best_integrated`` (evaluable cells: the best artifact's
generation id is recorded) or ``input_contract_not_applicable`` (no best, no path evaluated).  The
recheck regenerates d3 rect c0/c1/c2 through the pure pipeline (pending cell -> best -> integration)
and compares both the final cell and the best with the stored ones.  Deep re-checks on the actual
circuits (``run_deep_checks``): the m3 evidence (certificate rows, signed flows) of every analysed
window and the OPP evidence of every completed path.
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from cultiv import _packing_artifacts as pa
from cultiv import _phase1_artifacts as p1

SCHEMA_VERSION = 2
STAGE1_DIR = p1.CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'packing_stage1_r2'
SUPERSEDED_DIR = p1.CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'packing_stage1'
MANIFEST_NAME = 'stage1_manifest.json'
CONTRACT_NAME = 'stage1_contract.json.gz'
R2_NAME = 'stage1_r2_escape_outputs.json.gz'
FIXTURES_NAME = 'stage1_fixtures.json'
SCOPE_CHANGE_SHA256 = 'a5be91154abb2f25db05d79ec0e8ecb36b2b65c44d68165ea2ed8695884b7d53'
STATUS_LINES = {
    'stage': 'stage1_candidate_circuit_validation',
    'scope_change': f'candidate_validation_first_no_transfer_followup (user-approved proposal sha256 {SCOPE_CHANGE_SHA256})',
    'no_transfer_certification': 'unresolved_followup',
    'adopted_candidates': 'none',
    'full_goal_complete': 'false',
    'stage2_implementation_approved': 'false',
    'input_contract': 'k1_contract_kept; cells violating it are unresolved:input_contract pending the user decision',
    'superseded_artifacts': 'packing_stage1/ (impl-01) superseded, preserved unmodified, excluded from verify',
}
STAGE1_SOURCES = (
    'cultiv/_packed_contract.py',
    'cultiv/_construction/_packed_certification.py',
    'cultiv/_construction/_packed_normalisation.py',
    'cultiv/_construction/_packed_realisation.py',
    'cultiv/_construction/_packed_normalisation_run_test.py',
    'cultiv/_stage1_artifacts.py',
)
FINGERPRINT_FILES = tuple(pa.FINGERPRINT_FILES) + STAGE1_SOURCES
VOLATILE_KEYS = frozenset({'timing', 'seconds', 'generated_at', 'integrated_best_generation_id'})
FORBIDDEN_LABELS = ('instance', 'adopted', 'common_interface_instance', 'successful_packing', 'success')
CELLS = tuple((d, env, c) for d in (3, 5) for env in ('rect', 'square_a', 'square_b') for c in range(4))
D3_CELLS = tuple(x for x in CELLS if x[0] == 3)
OPP_PART_SIZE = 360
RECHECK_CELLS = ((3, 'rect', 0), (3, 'rect', 1), (3, 'rect', 2))
INTEGRATION_REASON_INPUT_CONTRACT = ('R2: k_tile/S_act contract violated; no path evaluated; '
                                     'best evidence not applicable')


def cell_name(d: int, env: str, c: int) -> str:
    return f'stage1_cell_d{d}_{env}_c{c}.json.gz'


def best_name(d: int, env: str, c: int) -> str:
    return f'stage1_best_d{d}_{env}_c{c}.json.gz'


def slices_name(d: int, env: str, c: int) -> str:
    return f'stage1_slices_d{d}_{env}_c{c}.json.gz'


def opp_parts(c: int) -> int:
    from cultiv._construction import _packed_normalisation as pn
    n = pn.EXPECTED_PATH_COUNTS[c]
    return (n + OPP_PART_SIZE - 1) // OPP_PART_SIZE


def opp_name(d: int, env: str, c: int, k: int) -> str:
    return f'stage1_opp_d{d}_{env}_c{c}_p{k}.json.gz'


def svg_name(d: int) -> str:
    return f'stage1_layout_d{d}.svg'


def inventory() -> list[str]:
    out = [CONTRACT_NAME, R2_NAME] + [cell_name(*x) for x in CELLS]
    out += [best_name(*x) for x in D3_CELLS] + [slices_name(*x) for x in D3_CELLS]
    out += [opp_name(*x, k) for x in D3_CELLS for k in range(opp_parts(x[2]))]
    return out + [FIXTURES_NAME] + [svg_name(d) for d in (3, 5)]


def parse_name(name: str) -> tuple[str, tuple]:
    for kind, fn in (('cell', cell_name), ('best', best_name), ('slices', slices_name)):
        for x in CELLS:
            if name == fn(*x):
                return kind, x
    for x in D3_CELLS:
        for k in range(opp_parts(x[2])):
            if name == opp_name(*x, k):
                return 'opp', (*x, k)
    return name, ()


def expected_inputs(name: str) -> dict[str, Any] | None:
    from cultiv import _packed_contract as pc
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _packed_normalisation as pn
    base = {'envelopes': {k: list(v) for k, v in pc.ENVELOPES.items()}, 'dsurface': pc.pp.DSURFACE,
            'noise_model': 'M2: ideal measurements, X_ERROR+Z_ERROR per active qubit per slice', 'noise_p': cert.NOISE_P,
            'schedule': {'r_mid': cert.R_MID, 'r_end': cert.R_END}, 'escape': {'basis': 'Y', 'r_growing': 'dcolor', 'r_end': 5}}
    if name in (CONTRACT_NAME, R2_NAME):
        return {**base, 'dcolors': [3, 5], 'corners': [0, 1, 2, 3]}
    if name == FIXTURES_NAME:
        return {**base, 'fixtures': sorted(cert.r7_fixture_channels())}
    kind, x = parse_name(name)
    if kind in ('cell', 'best', 'slices'):
        d, env, c = x
        return {**base, 'kind': kind, 'dcolor': d, 'envelope': env, 'corner': c, 'path_count': pn.EXPECTED_PATH_COUNTS[c],
                'reg_variants': len(pn.REG_VARIANTS), 'grow_schedules': list(pn.GROW_SCHEDULES),
                'br_variants': len(pn.BR_VARIANTS)}
    if kind == 'opp':
        d, env, c, k = x
        return {**base, 'kind': kind, 'dcolor': d, 'envelope': env, 'corner': c, 'part': k, 'part_size': OPP_PART_SIZE}
    return None


def source_fingerprint() -> dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        digest = p1.sha256_file(p1.SRC_ROOT / rel)
        files[rel] = digest
        h.update(rel.encode())
        h.update(digest.encode())
    return {'files': files, 'combined': h.hexdigest()}


def canonical(x: Any) -> Any:
    return json.loads(p1.dumps(x))


def envelope(*, artifact: str, inputs: dict[str, Any], data: Any, generator: str) -> dict[str, Any]:
    return {
        'schema_version': SCHEMA_VERSION, 'artifact': artifact, 'status': 'completed',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'generation_id': p1.new_generation_id(), 'generator': generator, 'metrics_dir': p1.metrics_dir(),
        'versions': p1.versions(), 'source_fingerprint': source_fingerprint(),
        'status_lines': dict(STATUS_LINES), 'inputs': canonical(inputs), 'data': data,
    }


def write(name: str, data: Any, *, generator: str, directory: Path | str = STAGE1_DIR) -> str:
    """Write one inventory JSON artifact; returns its envelope generation id."""
    inputs = expected_inputs(name)
    if inputs is None:
        raise ValueError(f'not an inventory JSON artifact: {name}')
    Path(directory).mkdir(parents=True, exist_ok=True)
    payload = envelope(artifact=name.split('.')[0], inputs=inputs, data=canonical(data), generator=generator)
    p1.write_artifact(Path(directory) / name, payload)
    return payload['generation_id']


def write_svg(name: str, text: str, *, directory: Path | str = STAGE1_DIR) -> str:
    raw = text.encode()
    p1.atomic_write_bytes(Path(directory) / name, raw)
    return p1.sha256_bytes(raw)


def read_data(name: str, directory: Path | str = STAGE1_DIR) -> Any:
    return p1.read_artifact(Path(directory) / name)['data']


def summary_table(directory: Path | str = STAGE1_DIR) -> dict[str, Any]:
    directory = Path(directory)
    rows = {}
    for d, env, c in CELLS:
        path = directory / cell_name(d, env, c)
        if not path.exists():
            continue
        data = p1.read_artifact(path)['data']
        st = data['cell_status']
        rows[f'd{d}/{env}/c{c}'] = {'status': st['status'], 'technical_counts': st['technical_counts'],
                                    'fail_R4_by_classification_and_source': st.get('fail_R4_by_classification_and_source'),
                                    'propagated': st.get('propagated'), 'best_path_secondary': st.get('best_path_secondary'),
                                    'b': data['b'], 'input_contract': data['input_contract'],
                                    'integration': data.get('integration'), 'integration_path': data.get('integration_path'),
                                    'best_paths': {k: {'path': v['best_path'], 'technical': v.get('best_technical')}
                                                   for k, v in data.get('classes', {}).items()}}
    common = {}
    for d in (3, 5):
        for env in ('rect', 'square_a', 'square_b'):
            sts = [rows.get(f'd{d}/{env}/c{c}', {}).get('status') for c in range(4)]
            common[f'd{d}/{env}'] = ('common_output_candidates_validated' if all(s == 'candidate_validated' for s in sts)
                                     else {f'c{c}': s for c, s in enumerate(sts)})
    return {'cells': rows, 'common_output': common}


def build_manifest(directory: Path | str = STAGE1_DIR, *, generator: str = 'build_manifest') -> dict[str, Any]:
    directory = Path(directory)
    entries = []
    for name in inventory():
        path = directory / name
        entry: dict[str, Any] = {'name': name, 'present': path.exists()}
        if path.exists():
            entry['sha256'] = p1.sha256_file(path)
            if not name.endswith('.svg'):
                try:
                    payload = p1.read_artifact(path)
                    entry.update(artifact=payload.get('artifact'), status=payload.get('status'),
                                 generation_id=payload.get('generation_id'), generator=payload.get('generator'),
                                 fingerprint=payload.get('source_fingerprint', {}).get('combined'))
                except Exception as ex:
                    entry.update(status='unreadable', error=f'{type(ex).__name__}: {ex}')
        entries.append(entry)
    manifest = {
        'schema_version': SCHEMA_VERSION, 'artifact': 'stage1_manifest',
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'generation_id': p1.new_generation_id(), 'generator': generator, 'metrics_dir': p1.metrics_dir(),
        'versions': p1.versions(), 'source_fingerprint': source_fingerprint(), 'status_lines': dict(STATUS_LINES),
        'entries': entries, 'summary': summary_table(directory),
    }
    p1.write_artifact(directory / MANIFEST_NAME, manifest)
    return manifest


# ── labels ────────────────────────────────────────────────────────────────

def _walk_strings(x: Any, path: str = ''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _walk_strings(k, f'{path}/<key>')
            yield from _walk_strings(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _walk_strings(v, f'{path}[{i}]')
    elif isinstance(x, str):
        yield path, x


def label_problems(name: str, data: Any) -> list[str]:
    out = []
    for path, s in _walk_strings(data):
        low = s.lower()
        if low in FORBIDDEN_LABELS or low.startswith('instance') or low == 'adopted':
            out.append(f'{name}: forbidden label {s!r} at {path}')
    return out


# ── stage 1: evidence validation of check records ─────────────────────────

SEGMENT_FIELDS = ('key', 'G_tool', 'C', 'S_R', 'classification', 'terminal', 'd_win', 'schedule', 'p3')
FULL_WINDOW_FIELDS = ('G_tool', 'C', 'S_R', 'classification', 'terminal', 'd_win', 'schedule', 'R5_terminal', 'k_steps')
INVALID_FIELDS = ('key', 'segments', 'variant', 'status', 'reason', 'invalid')
R14_FIELDS = ('schedule', 'n_gate_records', 'records_checked', 'primitive_failures', 'primitives_ok', 'violations',
              'resources_ok', 'flow_space', 'logical_flows', 'physical_ok')
R14_STORED_FIELDS = ('ok', 'candidate_result', 'evidence_errors')
R15_FIELDS = ('positive_control_identical', 'counts', 'dem_deterministic', 'noiseless_samples_zero',
              'error_continuity', 'negatives', 'flows', 'schedule')
R15_JUNCTION_NEGATIVES = frozenset({'offset', 'drop_record', 'reinit'})
R15_Y_NEGATIVES = frozenset({'sign_flip', 'prep_record_mismapping', 'out_of_span_parity', 'emitted_records_dropped'})
R15_DELTA_FIELDS = ('in_detector_span', 'compiler_frame_sign', 'parities', 'parity_matches_sign', 'ok')


G_TOOL_FIELDS = ('i_rank_equation', 'ii_detectors_independent', 'iii_all_independent', 'iv_preparation',
                 'v_noiseless_parities', 'vi_C_S_R', 'vii_terminal', 'ok', 'failed')
G_TOOL_I_FIELDS = ('M_B', 'random_B', 'rank_body', 'D', 'O_present', 'T_rel', 'ok')
G_TOOL_VI_FIELDS = ('C_m1', 'C_m2', 'C_m3', 'S_R_m1', 'S_R_m2', 'm2_seed_stable', 'm3_evidence', 'm3_problems', 'ok')
G_TOOL_VII_FIELDS = ('first_deterministic', 'C_XX', 'O_present_bases', 'expected_bases', 'ok')


def gate_tool_errors(w: dict[str, Any]) -> list[str]:
    """Every G_tool item (i)-(vii) of an analysed window: required fields, each item's own result
    re-derived from its stored quantities, and ``ok`` / ``failed`` re-derived from the items (review F1).
    The record-space ranks, preparation tableau signs and noiseless parities are stored results of the
    generator's computation; their consistency (not a re-simulation) is checked here, the m3 certificate
    rows and signed flows are re-checked on the actual circuit by ``deep_check_jobs``."""
    from cultiv._construction import _packed_certification as cert
    g = w.get('G_tool')
    if not isinstance(g, dict):
        return ['G_tool missing']
    miss = [f for f in G_TOOL_FIELDS if f not in g]
    if miss:
        return [f'G_tool field {f} missing' for f in miss]
    i, iv, vi, vii = g['i_rank_equation'], g['iv_preparation'], g['vi_C_S_R'], g['vii_terminal']
    if not isinstance(i, dict) or any(f not in i for f in G_TOOL_I_FIELDS):
        return ['G_tool (i) fields missing']
    if not isinstance(iv, dict) or any(f not in iv for f in ('tracker_group', 'tableau_signs', 'ok')):
        return ['G_tool (iv) fields missing']
    if not isinstance(vi, dict) or any(f not in vi for f in G_TOOL_VI_FIELDS) or not isinstance(vi['m3_evidence'], dict):
        return ['G_tool (vi) fields missing']
    if not isinstance(vii, dict) or any(f not in vii for f in G_TOOL_VII_FIELDS):
        return ['G_tool (vii) fields missing']
    out = []
    if i['ok'] != (i['M_B'] - i['random_B'] == i['rank_body']):
        out.append('G_tool (i): ok differs from M_B - random_B = rank_body')
    terminal = w.get('terminal') or []
    n_o = sum(1 for t in terminal if t.get('class') == 'O_present')
    n_t = sum(1 for t in terminal if t.get('class') == 'T_rel')
    if i['D'] != w.get('n_detectors') or i['O_present'] != n_o or i['T_rel'] != n_t:
        out.append('G_tool (i): D / O_present / T_rel differ from the window record')
    for k in ('ii_detectors_independent', 'iii_all_independent', 'v_noiseless_parities'):
        if not isinstance(g[k], bool):
            out.append(f'G_tool {k} is not a boolean result')
    if iv['ok'] != (iv['tracker_group'] is True and iv['tableau_signs'] is True):
        out.append('G_tool (iv): ok differs from tracker_group and tableau_signs')
    ev = vi['m3_evidence']
    want_keys = {f'{a}->{q}' for a in 'XZ' for q in cert.Q_COLS}
    if set(ev) != want_keys or not all(isinstance(v, dict) for v in ev.values()):
        out.append('G_tool (vi): m3 evidence keys incomplete')
        return out
    m3p = sorted(k for k, v in ev.items()
                 if v.get('exists') is None or (v.get('exists') is False and not (v.get('certificate') and v.get('certificate_verified'))))
    cm3 = {a: [q for q in cert.Q_COLS if ev[f'{a}->{q}'].get('exists') is True] for a in 'XZ'}
    if sorted(vi['m3_problems']) != m3p:
        out.append('G_tool (vi): m3_problems differ from the m3 evidence')
    if canonical(vi['C_m3']) != canonical(cm3):
        out.append('G_tool (vi): C_m3 differs from the m3 evidence')
    vi_ok = (vi['C_m1'] == vi['C_m2'] == vi['C_m3'] and vi['S_R_m1'] == vi['S_R_m2']
             and vi['m2_seed_stable'] is True and not m3p)
    if vi['ok'] != vi_ok:
        out.append('G_tool (vi): ok differs from the m1/m2/m3 agreement')
    cm1 = vi['C_m1'] or {'X': [], 'Z': []}
    first_det = bool(terminal) and terminal[0].get('kind') == 'deterministic'
    want_b = sorted(b for b in 'XZ' if b in cm1.get(b, []))
    o_b = sorted(t['basis'] for t in terminal if t.get('class') == 'O_present')
    if (vii['first_deterministic'] != first_det or vii['C_XX'] != ('X' in cm1.get('X', []))
            or vii['expected_bases'] != want_b or vii['O_present_bases'] != o_b
            or vii['ok'] != (first_det == ('X' in cm1.get('X', [])) and o_b == want_b)):
        out.append('G_tool (vii): terminal items differ from the window record / C')
    reasons = [k for k in ('i_rank_equation', 'iv_preparation', 'vi_C_S_R', 'vii_terminal') if g[k].get('ok') is not True]
    reasons += [k for k in ('ii_detectors_independent', 'iii_all_independent', 'v_noiseless_parities') if g[k] is not True]
    if list(g['failed']) != reasons or g['ok'] != (not reasons):
        out.append(f'G_tool ok / failed differ from its items (re-derived failed {reasons})')
    return out


def window_record_errors(w: Any, kind: str) -> list[str]:
    """Status-specific required fields and internal consistency of one stored window record
    (``kind`` 'segment' or 'full').  A legitimate ``tool_failure`` / ``invalid`` record needs no C or
    d_win; an analysed record (ok / fail_R4) needs G_tool passed, C / S(R) agreeing over m1/m2/m3,
    the recomputed classification, D/O_present/T_rel labels and verified certificate rows."""
    from cultiv._construction import _packed_certification as cert
    if not isinstance(w, dict) or not w:
        return ['empty window record']
    status = w.get('status')
    allowed = ('ok', 'fail_R4', 'tool_failure', 'invalid') if kind == 'segment' else ('ok', 'fail_R4', 'tool_failure')
    if status not in allowed:
        return [f'window status {status!r} not in {allowed}']
    if status == 'invalid':
        out = [f'invalid record: field {f} missing' for f in INVALID_FIELDS if f not in w]
        if w.get('reason') != 'construction_invalid' or not w.get('invalid'):
            out.append('invalid record without construction_invalid reason / violation')
        return out
    if status == 'tool_failure':
        out = ['tool_failure record without key'] if kind == 'segment' and not w.get('key') else []
        if not w.get('reason') and not (w.get('G_tool') or {}).get('failed'):
            out.append('tool_failure record without a reason or failed G_tool item')
        return out
    fields = SEGMENT_FIELDS if kind == 'segment' else FULL_WINDOW_FIELDS
    out = [f'analysed record: field {f} missing' for f in fields if f not in w]
    if out:
        return out
    out = gate_tool_errors(w)
    if out:
        return out
    g = w['G_tool']
    if not g.get('ok') or g.get('failed'):
        return ['verdict from a window whose G_tool failed']
    vi = g.get('vi_C_S_R', {})
    if not (vi.get('C_m1') == vi.get('C_m2') == vi.get('C_m3') == w.get('C')
            and vi.get('S_R_m1') == vi.get('S_R_m2') == w.get('S_R')):
        out.append('C / S(R) differ between m1, m2, m3 and the stored value')
    cls = cert.classify_map(w.get('C') or {'X': [], 'Z': []}, w.get('S_R'))['classification']
    if cls != w.get('classification'):
        out.append(f'classification {w.get("classification")!r} != recomputed {cls!r}')
    if (status == 'fail_R4') != (cls != 'identity'):
        out.append(f'status {status!r} inconsistent with the classification')
    if status == 'ok' and not (w.get('G_lp') and w.get('G_obs')):
        out.append('ok window without G_lp / G_obs')
    for t in w.get('terminal', []):
        det = t.get('kind') == 'deterministic'
        want = ('O_present' if t['basis'] in (w.get('C') or {}).get(t['basis'], []) else 'T_rel') if det else 'random'
        if t.get('class') != want:
            out.append(f'terminal {t["basis"]} labelled {t.get("class")!r}, expected {want!r}')
    i = g.get('i_rank_equation', {})
    n_o = sum(1 for t in w.get('terminal', []) if t.get('class') == 'O_present')
    n_t = sum(1 for t in w.get('terminal', []) if t.get('class') == 'T_rel')
    if i.get('O_present') != n_o or i.get('T_rel') != n_t or w.get('n_T_rel') != n_t:
        out.append('O_present/T_rel counts differ from the terminal labels')
    for k, ev in vi.get('m3_evidence', {}).items():
        if ev.get('exists') is False and not (ev.get('certificate') and ev.get('certificate_verified')):
            out.append(f'absent flow {k} without verified certificate rows')
    return out


def window_problems(tag: str, w: dict[str, Any], kind: str = 'segment') -> list[str]:
    return [f'{tag}: {e}' for e in window_record_errors(w, kind)]


def _needs(b: dict[str, int]) -> dict[str, int]:
    return {'X': b['Z'], 'Z': b['X']}


def _below(w: dict[str, Any], b: dict[str, int]) -> list[str]:
    """Observables with a value below the requirement backed by a re-injected witness (exact values are
    always re-injected)."""
    needs = _needs(b)
    return [o for o in 'XZ' if w.get('d_win', {}).get(o, {}).get('value') is not None
            and w['d_win'][o]['value'] < needs[o] and w['d_win'][o].get('witness_verified') is True]


def _r6_ok(w: dict[str, Any], b: dict[str, int]) -> bool:
    """A window is valid fail:R6 evidence: G_lp, G_obs, degraded, and every listed below-baseline
    observable has a verified witness below the requirement."""
    below = w.get('below_baseline') or []
    if not below or w.get('protection') != 'degraded' or not w.get('G_lp') or not w.get('G_obs'):
        return False
    return sorted(below) == _below(w, b)


def _protection(w: dict[str, Any], b: dict[str, int]) -> str:
    needs = _needs(b)
    if _below(w, b):
        return 'degraded'
    if all(w.get('d_win', {}).get(o, {}).get('status') == 'exact' and w['d_win'][o].get('value') is not None
           and w['d_win'][o]['value'] >= needs[o] for o in 'XZ'):
        return 'protected'
    return 'not_determined'


def _certificates(win: dict[str, Any]) -> dict[str, Any]:
    ev = win.get('G_tool', {}).get('vi_C_S_R', {}).get('m3_evidence', {})
    return {k: v.get('certificate') for k, v in ev.items() if v.get('exists') is False}


def r14_check(rec: Any, initial_live_data: Iterable[Any], stages: Sequence[dict[str, Any]], centres: dict,
              env_sites: Any, classification: str, *, stored_errors: bool = True) -> tuple[list[str], dict | None]:
    """Shared R14 predicate (plan-15/16): ``(evidence_errors, candidate_result)``.  Evidence errors (tool
    errors): missing fields, tool_failure status, schedule / record-count mismatch, flow-space mismatch,
    identity logical frames missing or flipped, a wrong not-applicable reason, primitive failures or
    resource violations differing from the record-by-record reconstruction (initial occupancy =
    ``initial_live_data``), stored booleans differing from the recomputation.  Candidate result:
    ``{'physical_ok': ...}`` (a valid False is fail:R14)."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _packed_realisation as pr
    if not isinstance(rec, dict) or not rec:
        return ['R14 record missing'], None
    if rec.get('status') == 'tool_failure':
        return [f'R14 tool_failure: {rec.get("reason")}'], None
    fields = R14_FIELDS + (R14_STORED_FIELDS if stored_errors else ())
    missing = [f for f in fields if f not in rec]
    if missing:
        return [f'R14 field {f} missing' for f in missing], None
    errs: list[str] = []
    meta = cert.schedule_meta(stages)
    if canonical(rec['schedule']) != canonical(meta):
        errs.append('R14 schedule differs from the path S_cand')
    if rec['records_checked'] != meta['n_meas'] or rec['n_gate_records'] != meta['n_meas']:
        errs.append('R14 record counts differ from n_meas')
    fs = rec['flow_space'] or {}
    if not fs.get('equal') or not fs.get('signed_sample_ok'):
        errs.append('R14 gate / ideal flow space mismatch')
    lf = rec['logical_flows']
    if classification == 'identity':
        if not all(isinstance(lf, dict) and isinstance(lf.get(k), dict) and lf[k].get('has_flow') is True
                   and lf[k].get('flipped') is False for k in 'XZ'):
            errs.append('R14 identity window without signed gate logical flows X/Z')
    elif canonical(lf) != {'status': 'not_applicable', 'reason': f'R4:{classification}'}:
        errs.append('R14 non-identity window with a wrong not-applicable reason')
    fails = pr.primitive_failures(pr.measurement_records(stages, centres))
    if canonical(rec['primitive_failures']) != canonical(fails):
        errs.append('R14 primitive_failures differ from the record-by-record reconstruction')
    viol = pr.resource_violations(initial_live_data, stages, centres, env_sites)
    if canonical(rec['violations']) != canonical(viol):
        errs.append('R14 violations differ from the resource reconstruction')
    phys = not fails and not viol
    if rec['primitives_ok'] != (not fails) or rec['resources_ok'] != (not viol) or rec['physical_ok'] != phys:
        errs.append('R14 stored booleans differ from the recomputation')
    if stored_errors:
        if canonical(rec['evidence_errors']) != canonical(errs):
            errs.append('R14 stored evidence_errors differ from the recomputation')
        if rec['ok'] != (phys and not errs) or canonical(rec['candidate_result']) != {'physical_ok': phys}:
            errs.append('R14 stored ok / candidate_result differ from the recomputation')
    return errs, (None if errs else {'physical_ok': phys})


def r15_check(rec: Any, classification: str, path_meta: dict[str, Any]) -> tuple[list[str], str | None]:
    """Shared R15 predicate: ``(evidence_errors, candidate_result)`` with candidate_result in
    {'pass', 'fail:R15', 'not_applicable'}.  Evidence errors: missing / empty required keys, tool_failure,
    schedule mismatch, positive control not identical, a negative control not rejected, Y sign flip not
    rejected, a non-identity record other than ``not_applicable:R4:<classification>``, an identity window
    reported not applicable.  Candidate failures (fail:R15): determinism, noiseless samples, error
    continuity, X/Z flows, signed Y, Delta."""
    if not isinstance(rec, dict) or not rec:
        return ['R15 record missing'], None
    if classification != 'identity':
        if canonical(rec) != {'status': 'not_applicable', 'reason': f'R4:{classification}'}:
            return ['R15 non-identity record other than not_applicable:R4:<classification>'], None
        return [], 'not_applicable'
    if rec.get('status') == 'tool_failure':
        return [f'R15 tool_failure: {rec.get("reason")}'], None
    if rec.get('status') == 'not_applicable':
        return ['R15 not_applicable on an identity window'], None
    missing = [f for f in R15_FIELDS if f not in rec or rec[f] in ({}, None)]
    if missing:
        return [f'R15 field {f} missing or empty' for f in missing], None
    errs: list[str] = []
    if canonical(rec['schedule']) != canonical(path_meta):
        errs.append('R15 schedule differs from the path S_cand')
    if rec['positive_control_identical'] is not True:
        errs.append('R15 positive control not identical')
    neg = rec['negatives']
    if set(neg) != R15_JUNCTION_NEGATIVES or not all(v.get('rejected') is True for v in neg.values()):
        errs.append('R15 junction negatives incomplete or not rejected')
    ec = rec['error_continuity']
    lx = [k for k in ec if k.startswith('logical_X_weight_')]
    lz = [k for k in ec if k.startswith('logical_Z_weight_')]
    if len(ec) != 3 or len(lx) != 1 or len(lz) != 1 or 'syndrome_X_single' not in ec:
        errs.append('R15 error_continuity keys incomplete')
    fl = rec['flows']
    if not isinstance(fl, dict) or fl.get('status') == 'tool_failure' or not all(isinstance(fl.get(k), dict) for k in 'XZY'):
        errs.append('R15 flows X/Z/Y missing')
    else:
        y = fl['Y']
        if not all(k in y for k in ('signed', 'sign_flipped_rejected', 'delta', 'negatives')) or not all(
                k in (y.get('delta') or {}) for k in R15_DELTA_FIELDS):
            errs.append('R15 Y fields incomplete')
        else:
            if y['sign_flipped_rejected'] is not True:
                errs.append('R15 Y sign flip not rejected')
            # Delta re-derived from its own evidence (review F2): the parity of the difference records must be
            # the one fixed by the compiler frame's signed flow, and ok needs detector-span membership too
            dl = y['delta']
            s_c = dl['compiler_frame_sign']
            pm = s_c in (1, -1) and dl['parities'] == [0 if s_c == 1 else 1]
            if dl['parity_matches_sign'] is not pm:
                errs.append('R15 Y delta parity_matches_sign differs from its sign and parities')
            if not isinstance(dl['in_detector_span'], bool) or dl['ok'] is not (dl['in_detector_span'] and pm):
                errs.append('R15 Y delta ok differs from its detector-span / parity evidence')
            yn = y['negatives']
            if set(yn) != R15_Y_NEGATIVES or not all(v.get('rejected') is True for v in yn.values()):
                errs.append('R15 Y negatives incomplete or not rejected')
    if errs:
        return errs, None
    ok = (rec['dem_deterministic'] is True and rec['noiseless_samples_zero'] is True
          and all(ec[k].get('detectors_fired') == 0 and ec[k].get('observable_flipped') is True for k in lx + lz)
          and (ec['syndrome_X_single'].get('detectors_fired') or 0) > 0
          and all(fl[k].get('has_flow') is True and not fl[k].get('has_flow_sign_flipped') for k in 'XZ')
          and fl['Y']['signed'] is True and fl['Y']['delta']['ok'] is True)
    return [], ('pass' if ok else 'fail:R15')


def _window_science(w: dict[str, Any], b: dict[str, int]) -> tuple[list[str], list[dict[str, Any]]]:
    """Scientific items of an analysed full window (fail:R4 / fail:R5 / fail:R6 / not_determined / pass)."""
    from cultiv._construction import _packed_certification as cert
    errs: list[str] = []
    cls = cert.classify_map(w['C'], w['S_R'])['classification']
    if cls != 'identity':
        return errs, [{'source': 'full_window', 'technical': 'fail:R4', 'classification': cls, 'C': w['C'],
                       'S_R': w['S_R'], 'm3_certificates': _certificates(w)}]
    items: list[dict[str, Any]] = []
    t5 = w.get('R5_terminal') or {}
    if not t5.get('equal') or any(k != 1 for k in w.get('k_steps') or []):
        items.append({'source': 'full_window', 'technical': 'fail:R5', 'missing': t5.get('missing'),
                      'extra': t5.get('extra'), 'rank_intersection': t5.get('rank_intersection'),
                      'k_steps': w.get('k_steps')})
    prot = _protection(w, b)
    if w.get('protection') != prot or (prot == 'degraded' and not _r6_ok(w, b)):
        errs.append(f'full window protection {w.get("protection")!r} differs from the recomputed {prot!r}')
    elif prot == 'degraded':
        items.append({'source': 'full_window', 'technical': 'fail:R6', 'below_baseline': w.get('below_baseline'),
                      'd_win': {o: {kk: w['d_win'][o].get(kk) for kk in ('status', 'value', 'witness_verified')}
                                for o in 'XZ'}})
    else:
        items.append({'source': 'full_window', 'technical': 'pass' if prot == 'protected' else 'not_determined',
                      'protection': prot})
    return errs, items


def derive_full_verdict(chk: Any, b: dict[str, int], ctx: Callable[[], dict[str, Any]] | None) -> dict[str, Any]:
    """Two-stage verdict of one full-check record, never reading its stored verdict.  ``ctx()`` gives the
    path's S_cand, centres, envelope sites and the winner input data (only needed for stage 'all')."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _packed_normalisation as pn
    errs: list[str] = []
    items: list[dict[str, Any]] = []
    w = chk.get('window') if isinstance(chk, dict) else None
    werr = window_record_errors(w, 'full') if w else ['full window missing']
    errs += [f'full window: {e}' for e in werr]
    if not werr and w.get('status') == 'tool_failure':
        errs.append(f'full window tool_failure: {w.get("reason") or (w.get("G_tool") or {}).get("failed")}')
    cls = None
    if not errs:
        e, items = _window_science(w, b)
        errs += e
        cls = w['classification']
    if isinstance(chk, dict) and chk.get('stage') == 'all' and not werr and w.get('status') != 'tool_failure':
        c = ctx()
        meta = c['meta']
        if canonical(chk.get('path_schedule')) != canonical(meta):
            errs.append('path_schedule differs from the path S_cand')
        r14, r15 = chk.get('R14'), chk.get('R15')
        consumers = {'R4_R6_window': w.get('schedule'), 'R14': (r14 or {}).get('schedule')}
        if cls == 'identity':
            consumers['R15'] = (r15 or {}).get('schedule')
        r3 = pn.schedule_consistency(meta, consumers)
        if not r3['ok'] or canonical(chk.get('R3')) != canonical(r3):
            errs.append(f'R3 schedule mismatch or stored R3 differs (mismatches {r3["mismatches"]})')
        e14, c14 = r14_check(r14, c['initial_live_data'], c['stages'], c['centres'], c['env_sites'], cls)
        errs += e14
        if c14 is not None:
            items.append({'source': 'R14', 'technical': 'pass' if c14['physical_ok'] else 'fail:R14',
                          'n_primitive_failures': len(r14['primitive_failures']), 'n_violations': len(r14['violations'])})
        e15, c15 = r15_check(r15, cls, meta)
        errs += e15
        if c15 in ('pass', 'fail:R15'):
            items.append({'source': 'R15', 'technical': c15})
    if errs:
        verdict = 'tool_failure'
    else:
        fails = [it['technical'] for it in items if it['technical'] != 'pass']
        verdict = min(fails, key=pn.TECHNICAL_PRIORITY.index) if fails else 'pass'
    return {'verdict': verdict, 'evidence_errors': errs, 'items': items, 'classification': cls}


def _propagation_errors(row: dict[str, Any], segs: dict[str, Any], b: dict[str, int],
                        seg_errs: dict[str, list[str]]) -> list[str]:
    """Validity and completeness of the stored segment -> path propagation items and the screen."""
    from cultiv._construction import _packed_certification as cert
    out: list[str] = []
    units = row.get('segments', [])
    first_bad = next((i for i, k in enumerate(units) if k not in segs or seg_errs.get(k)
                      or segs[k].get('status') in ('invalid', 'tool_failure')), len(units))
    cands = []
    for k in units[:first_bad]:
        s = segs[k]
        loss = cert.classify_map(s['C'], s['S_R'])['classification'] == 'information_loss'
        if loss or _r6_ok(s, b):
            cands.append(k)
    seen = []
    for it in row.get('propagation', []):
        k = it.get('segment')
        s = segs.get(k)
        seen.append(k)
        if k not in units[:first_bad] or s is None:
            out.append(f'propagation source {k!r} is not an evaluable segment of the path')
            continue
        if not (it.get('p1') is True and (it.get('p2') or {}).get('ok') is True and (it.get('p3') or {}).get('ok') is True
                and canonical(it.get('p3')) == canonical(s.get('p3'))):
            out.append(f'propagation from {k} without (p1)-(p3) evidence')
        if it.get('technical') == 'fail:R4':
            if (cert.classify_map(s['C'], s['S_R'])['classification'] != 'information_loss'
                    or it.get('classification') != 'information_loss' or not it.get('m3_certificates')
                    or canonical(it.get('m3_certificates')) != canonical(_certificates(s))
                    or not all(it['m3_certificates'].values())):
                out.append(f'a non-information-loss / uncertified segment result {k} propagated as fail:R4')
        elif it.get('technical') == 'fail:R6':
            if not _r6_ok(s, b) or canonical(it.get('below_baseline')) != canonical(s.get('below_baseline')):
                out.append(f'fail:R6 propagated from {k} without a verified below-baseline witness on a G_lp/G_obs window')
        else:
            out.append(f'propagation item from {k} with technical {it.get("technical")!r}')
    for sc in row.get('segment_screen', []):
        k = sc.get('segment')
        seen.append(k)
        if k not in units[:first_bad] or (sc.get('p2_ok') and sc.get('p3_ok')):
            out.append(f'segment_screen entry {k!r} without a failed (p2)/(p3)')
        elif sc.get('p3_ok') != (segs[k].get('p3') or {}).get('ok'):
            out.append(f'segment_screen entry {k!r}: p3 differs from the segment record')
    if sorted(seen) != sorted(cands):
        out.append('propagation + segment_screen do not cover exactly the candidate segments')
    return out


def derive_row(row: dict[str, Any], segs: dict[str, Any], full_chk: Any, b: dict[str, int] | None,
               ctx: Callable[[], dict[str, Any]] | None, *, seg_errs: dict[str, list[str]] | None = None,
               full_derived: dict[str, Any] | None = None) -> dict[str, Any]:
    """R9 two-stage path verdict from the stored evidence (shared by generator and verifier)."""
    from cultiv._construction import _packed_normalisation as pn
    seg_errs = seg_errs if seg_errs is not None else {k: window_record_errors(segs.get(k), 'segment')
                                                      for k in row.get('segments', [])}
    errors: list[str] = []
    items: list[dict[str, Any]] = []
    for k in row.get('segments', []):
        s = segs.get(k)
        if s is None:
            errors.append(f'segment {k}: record missing')
            continue
        errors += [f'segment {k}: {e}' for e in seg_errs.get(k, [])]
        if s.get('status') == 'tool_failure' and not seg_errs.get(k):
            errors.append(f'segment {k}: tool_failure: {s.get("reason") or (s.get("G_tool") or {}).get("failed")}')
        if s.get('status') == 'invalid' and not seg_errs.get(k):
            items.append({'source': 'segment_construction', 'technical': 'fail:R5', 'segment': k,
                          'reason': 'construction_invalid', 'invalid': s.get('invalid')})
    prop_errs = _propagation_errors(row, segs, b, seg_errs) if b is not None else []
    errors += prop_errs
    if not prop_errs:
        items += [dict(it, source='segment_propagation') for it in row.get('propagation', [])]
    stage_all_pass = False
    if full_chk is not None:
        fd = full_derived if full_derived is not None else derive_full_verdict(full_chk, b, ctx)
        errors += [f'full checks: {e}' for e in fd['evidence_errors']]
        items += fd['items']
        if canonical(full_chk.get('verdict')) != canonical(fd['verdict']) or \
                canonical(full_chk.get('evidence_errors')) != canonical(fd['evidence_errors']):
            errors.append('stored full-check verdict / evidence_errors differ from the re-derivation')
        stage_all_pass = full_chk.get('stage') == 'all' and fd['verdict'] == 'pass'
    if 'roles' in row:
        items.append({'source': 'row_R2', 'technical': 'fail:R2' if row['roles'] else 'pass',
                      'role_violations': row['roles']})
    if 'Pa' in row:
        pa_ = row['Pa']
        ok = bool(pa_.get('G_in_category_c') and pa_.get('erasure_correctable') and not pa_.get('multi_qubit_U'))
        if pa_.get('pa') != ok:
            errors.append('row Pa boolean differs from its fields')
        items.append({'source': 'row_Pa', 'technical': 'pass' if ok else 'fail:Pa'})
    if errors:
        technical = 'tool_failure'
        reason: Any = {'source': 'evidence_errors', 'errors': errors[:20], 'n_errors': len(errors)}
        secondary = [it for it in items if it['technical'] != 'pass']
    else:
        fails = [it for it in items if it['technical'] != 'pass']
        if fails:
            rep = min(fails, key=lambda it: pn.TECHNICAL_PRIORITY.index(it['technical']))
            technical, reason = rep['technical'], rep
            secondary = [it for it in fails if it is not rep]
        elif stage_all_pass and 'roles' in row and 'Pa' in row:
            technical = 'pass'
            reason = {'source': 'all_evidence', 'evidence': sorted({it['source'] for it in items})}
            secondary = []
        else:
            technical = 'not_determined'
            reason = {'source': 'not_determined', 'why': row.get('full_checks_skipped') or 'full checks not run'}
            secondary = []
    return {'technical': technical, 'technical_reason': reason, 'secondary': secondary,
            'evidence': items, 'evidence_errors': errors}


ROW_DERIVED_FIELDS = ('technical', 'technical_reason', 'secondary', 'evidence', 'evidence_errors')


# ── cell-level semantic checks (R9, R11) ──────────────────────────────────

@functools.lru_cache(maxsize=None)
def _cell(d: int, env: str, c: int) -> Any:
    """The (deterministic) code/segment constructions of a cell, built once per process."""
    from cultiv._construction import _packed_normalisation as pn
    return pn.Cell(d, env, c)


def _cell_ctx(d: int, env: str, c: int) -> Callable[[str], Callable[[], dict[str, Any]]]:
    """Lazy per-path context factory for the verifier (S_cand, centres, envelope sites, W_c data)."""
    from cultiv._construction import _packed_normalisation as pn

    def for_path(pid: str) -> Callable[[], dict[str, Any]]:
        return lambda: pn.path_ctx(_cell(d, env, c), pn.pid_parse(pid))
    return for_path


def integration_problems(name: str, data: dict[str, Any], best_generation_id: str | None | bool = False) -> list[str]:
    """Two terminal paths (plan-16 R11).  ``best_generation_id=False`` skips the id comparison (no best
    file supplied); ``None`` means the best file is absent."""
    rec2 = data.get('R2') or {}
    evaluable = rec2.get('k_tile') == 1 and rec2.get('S_act_equals_S_tile') is True
    out = []
    if data.get('integration') != 'final':
        out.append(f'{name}: integration {data.get("integration")!r} != final')
    if evaluable:
        if data.get('integration_path') != 'best_integrated':
            out.append(f'{name}: evaluable cell with integration_path {data.get("integration_path")!r}')
        if best_generation_id is None:
            out.append(f'{name}: evaluable cell without its best artifact')
        elif best_generation_id is not False and data.get('integrated_best_generation_id') != best_generation_id:
            out.append(f'{name}: integrated_best_generation_id differs from the best artifact')
    else:
        if data.get('integration_path') != 'input_contract_not_applicable' or not data.get('integration_reason'):
            out.append(f'{name}: input_contract cell without the not-applicable terminal path / reason')
        if data.get('integrated_best_generation_id') is not None:
            out.append(f'{name}: input_contract cell with a best generation id')
        if 'classes' in data or 'full_checks' in data:
            out.append(f'{name}: input_contract cell with classes / full_checks')
        if best_generation_id not in (False, None):
            out.append(f'{name}: a best artifact exists for an input_contract cell')
    return out


# ── deep re-checks on the actual circuits (review F1 / F3) ─────────────────
#
# Results are memoised per process by the SHA-256 of the full job (kind, cell, reference and the complete
# stored evidence item), so a repeated verification of identical evidence is not recomputed while any change
# of the evidence is a different job.  The sources are fixed within a process.

_DEEP_RESULTS: dict[str, list[str]] = {}


def _deep_key(job: tuple) -> str:
    return hashlib.sha256(p1.dumps(list(job)).encode()).hexdigest()


def run_deep_checks(jobs: Sequence[tuple]) -> list[list[str]]:
    """Problems of every job (``_packed_normalisation.deep_check_job``); missing results in one parallel batch."""
    from cultiv._construction import _packed_normalisation as pn
    keys = [_deep_key(j) for j in jobs]
    todo: dict[str, tuple] = {}
    for k, j in zip(keys, jobs):
        if k not in _DEEP_RESULTS and k not in todo:
            todo[k] = j
    if todo:
        for k, res in zip(list(todo), pn.parallel_map(pn.deep_check_job, list(todo.values()))):
            _DEEP_RESULTS[k] = res
    return [_DEEP_RESULTS[k] for k in keys]


def m3_jobs(d: int, env: str, c: int, data: dict[str, Any]) -> list[tuple[str, tuple]]:
    """(label, job) for every analysed window of a cell (segment units and full windows): its m3 certificate
    rows and signed flows -- the evidence behind C and hence every classification / G_lp verdict."""
    out = []
    for k, s in data.get('segments', {}).items():
        if isinstance(s, dict) and s.get('status') in ('ok', 'fail_R4'):
            ev = ((s.get('G_tool') or {}).get('vi_C_S_R') or {}).get('m3_evidence')
            out.append((f'segment {k}', ('m3_segment', d, env, c, k, ev)))
    for pid, chk in data.get('full_checks', {}).items():
        w = (chk or {}).get('window') or {}
        if w.get('status') in ('ok', 'fail_R4'):
            ev = ((w.get('G_tool') or {}).get('vi_C_S_R') or {}).get('m3_evidence')
            out.append((f'full window {pid}', ('m3_path', d, env, c, pid, ev)))
    return out


def opp_jobs(d: int, env: str, c: int, data: dict[str, Any]) -> list[tuple[str, tuple]]:
    table = data.get('sets_table', {})
    out = []
    for r in data.get('paths', []):
        if r.get('status') == 'completed':
            ev = dict(r, sets={k: table.get(h, []) for k, h in r.get('sets_ref', {}).items()})
            out.append((r['id'], ('opp', d, env, c, r['id'], ev)))
    return out


def classification_problems(name: str, data: dict[str, Any], r2: dict[str, Any] | None = None,
                            best: dict[str, Any] | None = None,
                            best_generation_id: str | None | bool = False) -> list[str]:
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _packed_normalisation as pn
    out = label_problems(name, data)
    if data.get('transfer_cert') != cert.TRANSFER_CERT:
        out.append(f'{name}: cell transfer_cert {data.get("transfer_cert")!r}')
    if data.get('overall_goal') != 'not_achieved':
        out.append(f'{name}: overall_goal {data.get("overall_goal")!r}')
    cell = data.get('cell', {})
    c = cell.get('corner')
    rows = data.get('paths', [])
    want_ids = [pn.pid_str(p) for p in pn.path_ids(c)] if c in pn.EXPECTED_PATH_COUNTS else None
    if [r.get('id') for r in rows] != want_ids:
        out.append(f'{name}: path ids/count/order differ from the regenerated path list')
    rec2 = data.get('R2') or {}
    evaluable = rec2.get('k_tile') == 1 and rec2.get('S_act_equals_S_tile') is True
    if rec2.get('contract_evaluable') != evaluable:
        out.append(f'{name}: R2 contract_evaluable inconsistent with k_tile / S_act')
    if r2 is not None and canonical(r2) != canonical(rec2):
        out.append(f'{name}: R2 record differs from the R2 artifact')
    if data.get('input_contract') != ('satisfied' if evaluable else 'violated'):
        out.append(f'{name}: input_contract field inconsistent with the R2 evidence')
    out += integration_problems(name, data, best_generation_id)
    if not evaluable:
        if any(r.get('technical') != 'not_evaluated:input_contract' for r in rows):
            out.append(f'{name}: a verdict on an input_contract cell')
        if data.get('cell_status', {}).get('status') != 'unresolved:input_contract':
            out.append(f'{name}: input_contract cell status')
        return out
    segs = data.get('segments', {})
    full = data.get('full_checks', {})
    b = data.get('b') or {}
    seg_errs = {k: window_record_errors(s, 'segment') for k, s in segs.items()}
    ctxf = _cell_ctx(cell.get('dcolor'), cell.get('envelope'), c)
    deep = m3_jobs(cell.get('dcolor'), cell.get('envelope'), c, data)
    for (label, _), probs in zip(deep, run_deep_checks([j for _, j in deep])):
        out += [f'{name}: {label}: {p}' for p in probs]
    full_derived = {}
    for rid, chk in full.items():
        full_derived[rid] = derive_full_verdict(chk, b, ctxf(rid))
    for r in rows:
        rid = r.get('id')
        for fld, want in (('transfer_cert', cert.TRANSFER_CERT), ('overall_goal', 'not_achieved')):
            if r.get(fld) != want:
                out.append(f'{name}: {rid}: {fld} {r.get(fld)!r}')
        if r.get('adoption') not in set(pn.ADOPTION.values()):
            out.append(f'{name}: {rid}: adoption {r.get("adoption")!r}')
        if 'transfer' in json.dumps(r.get('technical_reason'), default=str).lower():
            out.append(f'{name}: {rid}: technical classification cites the unproven no-transfer property')
        der = derive_row(r, segs, full.get(rid), b, ctxf(rid), seg_errs=seg_errs, full_derived=full_derived.get(rid))
        for fld in ROW_DERIVED_FIELDS:
            if canonical(r.get(fld)) != canonical(der[fld]):
                out.append(f'{name}: {rid}: stored {fld} differs from the two-stage re-derivation '
                           f'({str(r.get(fld))[:80]} vs {str(der[fld])[:80]})')
                break
    if rows:
        classes = pn.class_summary(rows)
        if canonical(data.get('classes')) != canonical(classes):
            out.append(f'{name}: classes / best paths / class counts differ from the rows')
        for cls, best_row in pn.class_best(rows).items():
            if 'schedule' in best_row and best_row['id'] not in full:
                out.append(f'{name}: class {cls} best path has no full check')
        expect = pn.cell_status(rows, classes)
        if canonical(data.get('cell_status')) != canonical(expect):
            out.append(f'{name}: cell status / aggregates do not follow from the paths')
    if best is not None:
        if sorted(best.get('classes', {})) != sorted(data.get('classes', {})):
            out.append(f'{name}: best classes differ from the cell classes')
        for cls, chk in best.get('classes', {}).items():
            bp = data.get('classes', {}).get(cls, {}).get('best_path')
            if chk.get('path') != bp or canonical(chk) != canonical(full.get(bp)):
                out.append(f'{name}: best record of class {cls} differs from the cell full check')
    return out


R2_KEYS = tuple(f'd{d}/c{c}' for d in (3, 5) for c in range(4))


def r2_problems(data: dict[str, Any]) -> list[str]:
    out = []
    if sorted(data.get('records', {})) != sorted(R2_KEYS):
        out.append(f'R2 records keys {sorted(data.get("records", {}))} != the eight (dcolor, corner) keys')
    for k, rec in data.get('records', {}).items():
        ev = rec.get('k_tile') == 1 and rec.get('S_act_equals_S_tile') is True
        if rec.get('contract_evaluable') != ev or rec.get('input_contract') != ('satisfied' if ev else 'violated'):
            out.append(f'R2 {k}: contract fields inconsistent with k_tile / S_act')
        if rec.get('S_act_equals_S_tile') != (rec['c']['S_tile_subset_S_act'] and rec['c']['n_extra_generators'] == 0):
            out.append(f'R2 {k}: S_act_equals_S_tile inconsistent with (c)')
        if rec['c']['n_extra_generators'] != len(rec['c']['extra_generators']):
            out.append(f'R2 {k}: extra generator count')
        if rec['a']['k_act'] != rec['Q0'] - rec['a']['rank_S_act'] or not rec.get('seed_independent'):
            out.append(f'R2 {k}: k_act / seed independence')
    return out


def h3_problems(contract: dict[str, Any]) -> list[str]:
    from cultiv import _packed_contract as pc
    h3 = contract.get('h3', {})
    out = []
    if canonical(pc.h3_fixture()) != h3.get('fixture'):
        out.append('h3 fixture differs from recomputation')
    if canonical(pc.h3_records()) != h3.get('records'):
        out.append('h3 records differ from recomputation')
    fx = h3.get('fixture', {})
    if not fx.get('fixture_matches') or not fx.get('all_negatives_rejected') or not h3.get('records', {}).get('a_all_ok'):
        out.append('h3 acceptance flags not satisfied')
    return out


def opp_problems(name: str, data: dict[str, Any], d: int, env: str, c: int, k: int,
                 cell_rows: Sequence[dict[str, Any]] | None) -> list[str]:
    """Path completeness of one OPP part (ids and order of the part, status from the cell: a path with an
    invalid segment is ``not_evaluated_invalid_segment``, every other path ``completed``) and, for every
    completed path, the recomputation on its actual S_cand (sets, GF(2) system, solution or certificate
    rows, signed has_flow; ``verify_opp_evidence`` with stages)."""
    from cultiv._construction import _packed_certification as cert
    from cultiv._construction import _packed_normalisation as pn
    out = label_problems(name, data)
    rows = data.get('paths', [])
    want_ids = [pn.pid_str(p) for p in pn.path_ids(c)[k * OPP_PART_SIZE:(k + 1) * OPP_PART_SIZE]]
    if [r.get('id') for r in rows] != want_ids:
        out.append(f'{name}: path ids/count/order differ from the regenerated path list of the part')
    if cell_rows is None:
        out.append(f'{name}: cell artifact missing for the status cross-check')
    else:
        valid = {r.get('id'): 'schedule' in r for r in cell_rows}
        for r in rows:
            want = 'completed' if valid.get(r.get('id')) else 'not_evaluated_invalid_segment'
            if r.get('status') != want:
                out.append(f'{name}: {r.get("id")}: status {r.get("status")!r} != {want!r}')
    jobs = opp_jobs(d, env, c, data)
    for (pid, _), probs in zip(jobs, run_deep_checks([j for _, j in jobs])):
        out.extend(f'{name}: {pid}: {p}' for p in probs)
    if data.get('transfer_cert') != cert.TRANSFER_CERT:
        out.append(f'{name}: transfer_cert')
    return out


def best_problems(name: str, data: dict[str, Any]) -> list[str]:
    """Labels of a best artifact (its records are cross-checked against the cell by
    ``classification_problems`` and re-derived there)."""
    out = label_problems(name, data)
    from cultiv._construction import _packed_certification as cert
    if data.get('transfer_cert') != cert.TRANSFER_CERT:
        out.append(f'{name}: transfer_cert')
    return out


def _strip(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in VOLATILE_KEYS and not k.endswith('_s')}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _first_diff(a: Any, b: Any, path: str = '') -> str | None:
    if type(a) is not type(b):
        return f'{path} (type {type(a).__name__} vs {type(b).__name__})'
    if isinstance(a, dict):
        if set(a) != set(b):
            return f'{path} (keys {sorted(set(a) ^ set(b))[:5]})'
        for k in a:
            r = _first_diff(a[k], b[k], f'{path}/{k}')
            if r:
                return r
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f'{path} (len {len(a)} vs {len(b)})'
        for i, (x, y) in enumerate(zip(a, b)):
            r = _first_diff(x, y, f'{path}[{i}]')
            if r:
                return r
        return None
    return None if a == b else f'{path} ({str(a)[:60]} vs {str(b)[:60]})'


def regenerate_cells(names: Sequence[str], directory: Path | str = STAGE1_DIR) -> dict[str, tuple[Any, Any]]:
    """Pure recheck: pending cell -> best -> integration for every named cell, from the (separately
    verified) R2 artifact only; returns canonical (final cell, best) per name."""
    from cultiv._construction import _packed_normalisation as pn
    r2 = read_data(R2_NAME, directory)['records']
    jobs = [(*parse_name(n)[1], r2[f'd{parse_name(n)[1][0]}/c{parse_name(n)[1][2]}']) for n in names]
    res = pn.final_cell_pipelines(jobs)
    return {n: (canonical(cell), canonical(best)) for n, (cell, best) in zip(names, res)}


def verify(directory: Path | str = STAGE1_DIR, *, recheck: Iterable[str] = (),
           regenerated: dict[str, tuple[Any, Any]] | None = None) -> p1.VerifyReport:
    """``regenerated`` may carry ``regenerate_cells`` results computed by the caller (one pure
    regeneration shared by several comparisons); missing names are regenerated here."""
    directory = Path(directory)
    details: dict[str, Any] = {'directory': str(directory), 'seconds': {}}
    t_last = [time.time()]

    def lap(key: str) -> None:
        now = time.time()
        details['seconds'][key] = details['seconds'].get(key, 0.0) + round(now - t_last[0], 3)
        t_last[0] = now

    mpath = directory / MANIFEST_NAME
    if not mpath.exists():
        return p1.VerifyReport(False, [f'manifest missing: {mpath}'], details)
    try:
        manifest = p1.read_artifact(mpath)
    except Exception as ex:
        return p1.VerifyReport(False, [f'manifest unreadable: {type(ex).__name__}: {ex}'], details)
    problems: list[str] = []
    fp = source_fingerprint()
    if manifest.get('schema_version') != SCHEMA_VERSION:
        problems.append('manifest schema_version mismatch')
    if manifest.get('status_lines') != STATUS_LINES:
        problems.append('manifest status lines differ')
    if manifest.get('source_fingerprint', {}).get('combined') != fp['combined']:
        problems.append('manifest source fingerprint differs from current sources')
    required = inventory()
    listed = [e['name'] for e in manifest.get('entries', [])]
    if listed != required:
        problems.append('manifest inventory differs from the required inventory')
    present = sorted(p.name for p in directory.iterdir() if p.is_file())
    extra = sorted(set(present) - set(required) - {MANIFEST_NAME})
    if extra:
        problems.append(f'unexpected files in closed inventory: {extra}')
    by_name = {e['name']: e for e in manifest.get('entries', [])}
    payloads: dict[str, dict[str, Any]] = {}
    for name in required:
        path = directory / name
        if not path.exists():
            problems.append(f'{name}: required artifact missing')
            continue
        entry = by_name.get(name)
        if entry is not None and entry.get('sha256') != p1.sha256_file(path):
            problems.append(f'{name}: file sha256 differs from manifest')
        if name.endswith('.svg'):
            continue
        try:
            payload = p1.read_artifact(path)
        except Exception as ex:
            problems.append(f'{name}: unreadable: {type(ex).__name__}: {ex}')
            continue
        payloads[name] = payload
        for k in ('schema_version', 'artifact', 'status', 'generation_id', 'generator', 'versions',
                  'source_fingerprint', 'inputs', 'data', 'status_lines'):
            if k not in payload:
                problems.append(f'{name}: envelope field missing: {k}')
        if payload.get('status') != 'completed':
            problems.append(f'{name}: status {payload.get("status")!r} != completed')
        if payload.get('status_lines') != STATUS_LINES:
            problems.append(f'{name}: status lines differ')
        if payload.get('source_fingerprint', {}).get('combined') != fp['combined']:
            problems.append(f'{name}: source fingerprint differs from current sources')
        if payload.get('inputs') != canonical(expected_inputs(name)):
            problems.append(f'{name}: inputs differ from expected constants')
    lap('file_level')
    r2 = payloads.get(R2_NAME, {}).get('data', {})
    problems.extend(r2_problems(r2))
    lap('r2')
    if CONTRACT_NAME in payloads:
        problems.extend(h3_problems(payloads[CONTRACT_NAME]['data']))
    lap('h3')
    # one parallel batch for every deep re-check (m3 evidence of every analysed window, every OPP path)
    batch = []
    for name, payload in payloads.items():
        kind, x = parse_name(name)
        if kind == 'cell' and x[0] == 3:
            batch += [j for _, j in m3_jobs(*x, payload['data'])]
        elif kind == 'opp':
            batch += [j for _, j in opp_jobs(*x[:3], payload['data'])]
    run_deep_checks(batch)
    lap('deep_rechecks')
    for name, payload in payloads.items():
        kind, x = parse_name(name)
        if kind == 'cell':
            d, env, c = x
            bp = payloads.get(best_name(d, env, c)) if d == 3 else None
            problems.extend(classification_problems(
                name, payload['data'], r2.get('records', {}).get(f'd{d}/c{c}'),
                best=bp['data'] if bp else None, best_generation_id=bp['generation_id'] if bp else None))
        elif kind == 'best':
            problems.extend(best_problems(name, payload['data']))
        elif kind == 'opp':
            d, env, c, k = x
            cp = payloads.get(cell_name(d, env, c))
            problems.extend(opp_problems(name, payload['data'], d, env, c, k, cp['data'].get('paths') if cp else None))
        lap(f'semantic_{kind}')
    if manifest.get('summary') != canonical(summary_table(directory)):
        problems.append('manifest summary differs from the cell artifacts')
    lap('summary')
    names = [n for n in recheck if n in payloads]
    if names:
        try:
            regen = dict(regenerated or {})
            missing = [n for n in names if n not in regen]
            if missing:
                regen.update(regenerate_cells(missing, directory))
            for n in names:
                bn = best_name(*parse_name(n)[1])
                problems.extend(recheck_problems(n, payloads[n]['data'],
                                                 payloads[bn]['data'] if bn in payloads else None, regen[n]))
        except Exception as ex:
            problems.append(f'recheck raised {type(ex).__name__}: {str(ex)[:300]}')
        lap('recheck')
    details['checked'] = sorted(payloads)
    return p1.VerifyReport(not problems, problems, details)


def recheck_problems(name: str, cell: Any, best: Any, regen: tuple[Any, Any]) -> list[str]:
    """Stored final cell and best versus the pure regeneration (volatile and provenance fields excluded)."""
    out = []
    cell_re, best_re = regen
    diff = _first_diff(_strip(canonical(cell)), _strip(cell_re))
    if diff:
        out.append(f'{name}: final cell differs from the pure regeneration at {diff}')
    if best_re is not None or best is not None:
        diff = _first_diff(_strip(canonical(best)), _strip(best_re))
        if diff:
            out.append(f'{best_name(*parse_name(name)[1])}: best differs from the pure regeneration at {diff}')
    return out
