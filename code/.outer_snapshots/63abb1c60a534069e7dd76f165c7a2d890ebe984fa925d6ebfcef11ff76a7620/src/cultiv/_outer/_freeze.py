"""R0 preservation / isolation and R1 internal configuration freeze.

R0
--
``preservation_hashes`` digests the preservation set (internal sources, existing tests, internal artifacts,
the 39-file outer draft, the read-only snapshots, the untracked follow-up context and the protected data).
``code/docs/outer/freeze_record.json`` is written once (never overwritten) by the generator node and every
later check compares the current bytes with it.  The record is cross-checked against three records that were
written independently of this package:

1. ``docs/ic_internal/outer_draft_sha256_start.json`` (39 draft files, plan-19 I0),
2. ``docs/ic_internal_followup_baseline/file_map.json`` (byte-identical ``.txt`` mirrors of original paths),
3. the internal milestone fingerprints (``ic_internal_layout_d*.json`` source fingerprint of the 11
   ``FINGERPRINT_FILES`` and ``ic_internal_stats/provenance.json`` module digests of ``_ic_internal_stats.py``).

The static scan forbids file names containing ``surface_finish`` in this package and calls of the draft
writers / SF_DIR readers (``write``, ``write_svg``, ``build_manifest``, ``writer_lock``, ``_generate``,
``chain_for_cell``, ``read_data``) through any draft module alias.  Registered forks (``_forks.FORKS``) record
the sha256 of the original draft file they copy from; that digest must equal the current draft file.

R1
--
``internal_configuration(d)`` fixes, per dcolor, the paper placement, the master positions, the
active / padding / reserved sets of every IC (hand table d3 15 / 6 / 21, d5 42 / 24 / 66), the B_open split
(last TICK of the merged connected prefix), the IC measurement counts and the sampler's per-IC selection
masks.  ``prefix_projection`` compares the IC prefix of an outer stream (one attempt) with the frozen internal
prefix by the lossless atom projection of the internal milestone (``_ic_internal_packing.restrict``); every
other operation of the attempt must be a spectator outside every IC support, and no operation may touch a
padding site before B_open (padding is reserved space; an outer use needs an explicit ledger entry).
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

import stim

from cultiv._outer import BASELINE_COMMIT, CODE_ROOT, DOC_DIR, REPO_ROOT

FREEZE_RECORD = DOC_DIR / 'freeze_record.json'
OUTER_PKG = Path(__file__).parent
HAND_FOOTPRINT = {3: (15, 6, 21), 5: (42, 24, 66)}
PRESERVATION_GROUPS: dict[str, tuple[str, ...]] = {
    'internal_sources': tuple(f'code/src/{r}' for r in (
        'cultiv/_ic_internal_packing.py', 'cultiv/_ic_internal_packing_run_test.py',
        'cultiv/_decoding/_shared_qubit_sampler.py', 'cultiv/_decoding/_lifetime_sampler.py', 'cultiv/_ic_packing.py',
        'cultiv/_construction/_integration.py', 'cultiv/_construction/_cultivation_stage.py',
        'cultiv/_construction/_injection_stage.py', 'cultiv/_construction/_escape_stage.py',
        'gen/_chunk/_noise.py', 'gen/_chunk/_chunk_compiler.py', 'cultiv/_ic_internal_stats.py')),
    'existing_tests': ('code/src/**/*_test.py', 'code/src/**/test_*.py', 'collab/tests/**/*'),
    'internal_artifacts': ('code/assets/gen/lifetime_cost/ic_internal/**/*', 'code/assets/gen/lifetime_cost/ic_internal_stats/**/*'),
    'outer_draft': ('code/src/cultiv/**/*surface_finish*', 'code/src/cultiv/_construction/_pheno_window*.py',
                    'code/src/cultiv/_construction/_exact_flow.py', 'code/docs/surface_finish_reference/*',
                    'code/assets/gen/lifetime_cost/surface_finish/*'),
    'snapshots': ('code/docs/ic_internal_followup_baseline/**/*', 'code/docs/surface_finish_reference/**/*',
                  'code/docs/ic_internal/**/*'),
    'untracked_context': ('code/docs/outer_followup_context/**/*',),
    'protected': ('circuits/**/*', 'stats.csv', 'code/assets/*.csv', 'code/assets/gen/4corner_e2e_direct_*.csv', 'code/run_*.log'),
}
EXCLUDED_PARTS = ('__pycache__', '.pytest_cache')
OUTER_DRAFT_COUNT = 39
FORBIDDEN_DRAFT_CALLS = frozenset({'write', 'write_svg', 'build_manifest', 'writer_lock', '_generate', 'chain_for_cell', 'read_data'})


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _expand(globs: Iterable[str], root: Path = REPO_ROOT) -> list[Path]:
    out = set()
    for g in globs:
        for p in root.glob(g):
            if p.is_file() and not any(x in p.parts for x in EXCLUDED_PARTS) and '_outer' not in p.relative_to(root).parts[:4]:
                out.add(p)
    return sorted(out)


def preservation_hashes(root: Path = REPO_ROOT) -> dict[str, dict[str, str]]:
    return {grp: {str(p.relative_to(root)): sha256_file(p) for p in _expand(globs, root)}
            for grp, globs in PRESERVATION_GROUPS.items()}


def combined_digest(groups: dict[str, dict[str, str]]) -> str:
    h = hashlib.sha256()
    for grp in sorted(groups):
        for rel in sorted(groups[grp]):
            h.update(f'{grp}\0{rel}\0{groups[grp][rel]}\n'.encode())
    return h.hexdigest()


def build_freeze_record(root: Path = REPO_ROOT) -> dict[str, Any]:
    groups = preservation_hashes(root)
    return {'kind': 'outer R0 freeze record (bytes of the preservation set at the start of the outer work)',
            'baseline_commit': BASELINE_COMMIT, 'groups': groups, 'combined': combined_digest(groups),
            'counts': {g: len(v) for g, v in groups.items()}}


def write_freeze_record_once(path: Path = FREEZE_RECORD) -> dict[str, Any]:
    """Writes the record only if it does not exist (never overwritten); returns the stored record."""
    if path.exists():
        return json.loads(path.read_text())
    rec = build_freeze_record()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + '\n')
    tmp.replace(path)
    return rec


def freeze_problems(record: dict[str, Any], current: dict[str, dict[str, str]] | None = None) -> list[str]:
    cur = current if current is not None else preservation_hashes()
    probs = []
    if combined_digest(record.get('groups', {})) != record.get('combined'):
        probs.append('freeze record: combined digest does not match its own groups (record altered)')
    for grp, files in record.get('groups', {}).items():
        now = cur.get(grp, {})
        for rel in sorted(set(files) | set(now)):
            if files.get(rel) != now.get(rel):
                probs.append(f'{grp}: {rel} {"missing now" if rel not in now else ("added" if rel not in files else "changed")}')
    if len(record.get('groups', {}).get('outer_draft', {})) != OUTER_DRAFT_COUNT:
        probs.append(f"outer draft has {len(record.get('groups', {}).get('outer_draft', {}))} files, expected {OUTER_DRAFT_COUNT}")
    return probs


# ── independent records ───────────────────────────────────────────────────

def independent_record_problems(cur: dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
    cur = cur if cur is not None else preservation_hashes()
    flat = {rel: h for g in cur.values() for rel, h in g.items()}
    out: dict[str, Any] = {}
    # 1. plan-19 I0 start record (paths relative to code/)
    start = json.loads((CODE_ROOT / 'docs' / 'ic_internal' / 'outer_draft_sha256_start.json').read_text())['files']
    p1 = []
    for rel, h in start.items():
        if flat.get(f'code/{rel}') != h:
            p1.append(f'start record: code/{rel}')
    draft_now = {k.removeprefix('code/') for k in cur['outer_draft']}
    if set(start) != draft_now:
        p1.append(f'start record file set differs: {sorted(set(start) ^ draft_now)[:5]}')
    out['outer_draft_start_record'] = {'n': len(start), 'problems': p1}
    # 2. file_map mirrors: an original path that exists now must be byte-identical to its mirror
    fm = json.loads((CODE_ROOT / 'docs' / 'ic_internal_followup_baseline' / 'file_map.json').read_text())['files']
    p2, n_cmp = [], 0
    for orig, mirror in fm.items():
        po, pm = REPO_ROOT / orig, REPO_ROOT / mirror
        if not pm.exists():
            p2.append(f'file_map mirror missing: {mirror}')
            continue
        if po.exists():
            n_cmp += 1
            if sha256_file(po) != sha256_file(pm):
                p2.append(f'file_map: {orig} differs from its mirror')
    out['file_map'] = {'n_entries': len(fm), 'n_compared': n_cmp, 'problems': p2,
                       'note': 'originals later changed by the reviewed internal milestone are compared only through record 3'}
    # 3. internal fingerprints
    p3 = []
    for d in (3, 5):
        js = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'ic_internal' / f'ic_internal_layout_d{d}.json'
        files = json.loads(js.read_text())['source_fingerprint']['files']
        for rel, h in files.items():
            if flat.get(f'code/src/{rel}') != h:
                p3.append(f'ic_internal_layout_d{d} fingerprint: {rel}')
    prov = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'ic_internal_stats' / 'provenance.json'
    if prov.exists():
        epochs = json.loads(prov.read_text())['epochs']
        if flat.get('code/src/cultiv/_ic_internal_stats.py') != epochs[-1]['module_sha256']:
            p3.append('ic_internal_stats provenance: latest attested module digest differs from _ic_internal_stats.py')
    else:
        p3.append('ic_internal_stats provenance.json missing')
    out['internal_fingerprints'] = {'problems': p3}
    out['problems'] = p1 + p2 + p3
    return out


# ── static isolation scan ─────────────────────────────────────────────────

def _draft_aliases(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                if 'surface_finish' in a.name or 'surface_finish' in node.module:
                    names.add(a.asname or a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if 'surface_finish' in a.name:
                    names.add(a.asname or a.name.split('.')[-1])
    return names


def static_scan(pkg: Path = OUTER_PKG) -> dict[str, Any]:
    bad_names = [p.name for p in pkg.rglob('*') if 'surface_finish' in p.name]
    calls = []
    for f in sorted(pkg.glob('*.py')):
        tree = ast.parse(f.read_text())
        aliases = _draft_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and 'surface_finish' in node.module:
                calls += [f'{f.name}: imports {a.name}' for a in node.names if a.name in FORBIDDEN_DRAFT_CALLS]
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in aliases \
                        and fn.attr in FORBIDDEN_DRAFT_CALLS:
                    calls.append(f'{f.name}:{node.lineno}: {fn.value.id}.{fn.attr}()')
                if isinstance(fn, ast.Name) and fn.id in aliases and fn.id in FORBIDDEN_DRAFT_CALLS:
                    calls.append(f'{f.name}:{node.lineno}: {fn.id}()')
    return {'forbidden_file_names': bad_names, 'forbidden_calls': calls}


def fork_problems() -> list[str]:
    from cultiv._outer import _forks
    probs = []
    for name, f in _forks.FORKS.items():
        p = CODE_ROOT / 'src' / f['original_file']
        if not p.exists() or sha256_file(p) != f['original_sha256']:
            probs.append(f'fork {name}: original {f["original_file"]} digest differs from the registered one')
    return probs


def git_diff_against_baseline(groups: Sequence[str] = ('internal_sources', 'existing_tests', 'internal_artifacts',
                                                        'outer_draft', 'snapshots', 'protected')) -> dict[str, Any]:
    """``git diff --stat <baseline> -- <tracked preservation paths>`` (report only; None if git is unavailable)."""
    rec = json.loads(FREEZE_RECORD.read_text()) if FREEZE_RECORD.exists() else build_freeze_record()
    paths = sorted({rel for g in groups for rel in rec['groups'].get(g, {})})
    try:
        out = subprocess.run(['git', '-C', str(REPO_ROOT), 'diff', '--name-only', BASELINE_COMMIT, '--', *paths],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as ex:
        return {'available': False, 'error': str(ex)}
    if out.returncode != 0:
        return {'available': False, 'error': out.stderr.strip()[:300]}
    changed = [x for x in out.stdout.splitlines() if x]
    return {'available': True, 'baseline': BASELINE_COMMIT, 'n_paths': len(paths), 'changed': changed, 'empty': not changed}


# ── R1 internal configuration ─────────────────────────────────────────────

def internal_configuration(d: int) -> dict[str, Any]:
    from cultiv import _ic_internal_packing as ip
    from cultiv import _ic_packing as geo
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    layout = ip.paper_layout(d, s.master_q2i.keys())
    insts = list(s.e2e_ic_instructions)
    n_layers = sum(1 for i in insts if i.name == 'TICK') + 1
    xy = lambda q: [complex(q).real, complex(q).imag]
    rows = {}
    for p in layout.placements:
        sup = ip.ic_support(p)
        rows[p.ic_id] = {'n_active': len(sup['active']), 'n_padding': len(sup['padding']), 'n_reserved': len(sup['reserved']),
                         'active_xy': sorted(xy(q) for q in sup['active']), 'padding_xy': sorted(xy(q) for q in sup['padding']),
                         'bounds_uv': list(sup['bounds_uv']), 'n_ic_measurements': ip.ic_measurement_count(p),
                         'meas_positions_in_merged_prefix': list(s.e2e_ic_meas_positions[p.ic_id]),
                         'selection_mask': [int(x) for x in s.e2e_ic_det_per_corner[p.ic_id]],
                         'placement': {'linear': [xy(x) for x in p.linear], 'translation': xy(p.translation)}}
    return {'dcolor': d, 'master_positions_xy': sorted(xy(geo.canon(q)) for q in s.master_q2i),
            'b_open': {'n_layers': n_layers, 'n_records': sum(ip._count_meas(i) for i in insts),
                       'n_detectors': sum(1 for i in insts if i.name == 'DETECTOR')},
            'ics': rows}


def configuration_problems(cfg: dict[str, Any]) -> list[str]:
    d = cfg['dcolor']
    probs = []
    for ic, row in cfg['ics'].items():
        got = (row['n_active'], row['n_padding'], row['n_reserved'])
        if got != HAND_FOOTPRINT[d]:
            probs.append(f'd{d} IC{ic}: active/padding/reserved {got} != hand {HAND_FOOTPRINT[d]}')
        if len(row['meas_positions_in_merged_prefix']) != row['n_ic_measurements']:
            probs.append(f'd{d} IC{ic}: merged prefix records {len(row["meas_positions_in_merged_prefix"])} != IC measurements')
        pad = {tuple(x) for x in row['padding_xy']}
        for other, r2 in cfg['ics'].items():
            if pad & {tuple(x) for x in r2['active_xy']}:
                probs.append(f'd{d} IC{ic}: padding intersects the active support of IC{other}')
    masks = [set(r['selection_mask']) for r in cfg['ics'].values()]
    if sum(len(m) for m in masks) != len(set().union(*masks)) or len(set().union(*masks)) != cfg['b_open']['n_detectors']:
        probs.append(f'd{d}: selection masks are not a partition of the B_open detectors')
    return probs


ACTIVATING = frozenset({'R', 'RX', 'RY', 'RZ', 'MR', 'MRX', 'MRY', 'MRZ'})


def padding_ledger(layers: Sequence[Sequence], pos_of: dict[int, complex], d: int, b_open: int) -> dict[str, Any]:
    """Per-position ledger of every outer use of IC padding sites over the WHOLE production stream: first layer,
    first operation (must be an initialisation, i.e. a reset that activates the site), number of operations and
    the measurements / final state role.  Any use before B_open, or a first use that is not an initialisation,
    is a violation (undeclared / not activated)."""
    from cultiv import _ic_internal_packing as ip
    from cultiv import _ic_packing as geo
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    layout = ip.paper_layout(d, s.master_q2i.keys())
    pad = {geo.canon(q) for v in layout.padding().values() for q in v}
    rows: dict[str, dict[str, Any]] = {}
    for li, L in enumerate(layers):
        for inst in L:
            if not ip._physical(inst):
                continue
            for t in inst.targets_copy():
                if t.is_combiner or t.is_measurement_record_target:
                    continue
                p = geo.canon(pos_of[t.qubit_value])
                if p not in pad:
                    continue
                key = f'{p.real:g},{p.imag:g}'
                r = rows.setdefault(key, {'first_layer': li, 'first_op': inst.name, 'n_ops': 0, 'n_measurements': 0})
                r['n_ops'] += 1
                if stim.gate_data(inst.name).produces_measurements:
                    r['n_measurements'] += 1
    viol = [f'{k}: first use {r["first_op"]} at layer {r["first_layer"]}' for k, r in rows.items()
            if r['first_layer'] < b_open or r['first_op'] not in ACTIVATING]
    return {'n_padding_sites': len(pad), 'n_used': len(rows), 'rows': rows, 'violations': viol,
            'rule': 'padding is reserved space; an outer use must start with an initialisation after B_open'}


def prefix_projection(attempt_insts: Sequence, attempt_pos_of: dict[int, complex], d: int,
                      declared_padding_use: Iterable[complex] = (), *, noiseless: bool = True) -> dict[str, Any]:
    """Lossless atom projection of one attempt's IC prefix (instructions up to and including the B_open TICK)
    against the frozen internal prefix, for every IC; spectators outside all IC supports; padding untouched."""
    from cultiv import _ic_internal_packing as ip
    from cultiv._outer import _production as prd
    s = prd.sampler(d)
    layout = ip.paper_layout(d, s.master_q2i.keys())
    sup = layout.supports()
    pad = set().union(*layout.padding().values()) - set(declared_padding_use)
    ref_pos = {i: ip.geo.canon(q) for q, i in s.master_q2i.items()}
    gate_only = lambda insts: [i for i in insts if i.name not in ip.ANNOTATIONS or i.name == 'TICK']
    # noiseless gate-level comparison (the outer layered view is noiseless and carries no annotations; the
    # noisy prefix is the sampler's fixed stream verbatim)
    if noiseless:
        at_ref = ip.atomize(gate_only(ip.noiseless(list(s.e2e_ic_instructions))), ref_pos)
        at_new = ip.atomize(gate_only(ip.noiseless(list(attempt_insts))), attempt_pos_of)
    else:   # full contract: noise channels, measurement flips, detectors and records
        # plan-19 R1 (user answer 2026-11-10): the sampler's per-IC open-fragment lines (ip.OPEN_FRAGMENT) leave the
        # literal comparison; their recorded relation is checked by _noisy_projection.cell_fragment_rows (record
        # preservation; contract part pending until the four production)
        at_ref = ip.atomize([i for i in s.e2e_ic_instructions if i.name != 'OBSERVABLE_INCLUDE'], ref_pos)
        at_new = ip.atomize(list(attempt_insts), attempt_pos_of)
    rows, probs = {}, []
    for ic in sup:
        a = ip.restrict(at_new, sup[ic], ic, sup)
        b = ip.restrict(at_ref, sup[ic], ic, sup)
        if noiseless:
            diff = ip.first_canon_diff(a['canon'], b['canon'])
            rows[ic] = {'equal': diff is None, 'first_difference': diff, 'n_atoms': len(a['canon']), 'fails': a['fails'][:3]}
        else:
            # plan-16 R1: producer-based canonical form (record references by producer, lexicographically minimal
            # topological order per TICK); the order-sensitive serial difference is kept as a diagnosis
            from cultiv._outer import _noisy_projection as npj
            cmp_ = npj.compare_restricted(a, b)
            diff = cmp_['canonical_difference']
            rows[ic] = {'equal': cmp_['equal'], 'first_difference': diff, 'serial_difference': cmp_['serial_difference'],
                        'serialisation_only': cmp_['serialisation_only'], 'n_atoms': len(a['canon']), 'fails': a['fails'][:3]}
        if diff is not None or a['fails']:
            probs.append(f'd{d} IC{ic}: projection differs: {diff} {a["fails"][:2]}')
    all_sup = set().union(*sup.values())
    pad_ops = 0
    for inst in attempt_insts:
        if not ip._physical(inst):
            continue
        qs = {attempt_pos_of[t.qubit_value] for t in inst.targets_copy()
              if not (t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target)}
        if qs & pad:
            pad_ops += 1
    if pad_ops:
        probs.append(f'd{d}: {pad_ops} operations on undeclared padding before B_open')
    return {'rows': rows, 'padding_ops_before_b_open': pad_ops, 'support_union': len(all_sup), 'problems': probs}
