"""Acceptance of the ROT normalisation tools (plan-26 R9; metric ``surface_finish_normalisation_tool_mismatch_count``,
shots=4, seed=0, asserted exactly 0).

Reduced hand tables 3x7 (N/S, 6 rows each) and 7x3 (W/E, 6 rows each) with p = 16, the 15x15 spot checks
(N e [0,15+d,59+d',74], W d [44,58,102,117+d'], end cuts [30,44,74,88] / [58,88,102,132]), the excluded 2-arc
and 6-arc combinations per direction, the delta rule (order [0,-1,+1], independent choice, pair re-verified),
RECOLOUR 2x3 (identity map), the 768 domain count (4 x 6 x 8 BR_E x 2 x 2; the odd axis first / last of the
Stage-1 BR definition) with the occupancy filter removing the N direction under a fixed upper neighbour, CUT
keeping the origin, at least one certified reduced ROT and the five negatives.

The odd axis is checked independently of the implementation: the rotation-id grammar round trip and its
rejections, a hand-computed odd-distance walk on a 5x5 workspace whose run-rule validity is derived here from
the slot colours, even-distance de-duplication (``dedup_of``), a label-only odd variant rejected, the P1 cache
key reflecting the odd rule, and the non-adopted comparison against the former colour-forced (384) walk on the
actual 15x15 exchanged P rectangles of both colourings.
"""

import collections
import hashlib
import json
import os
from pathlib import Path

from cultiv._construction import _common_interface as ci
from cultiv._construction import _surface_finish_normalise as sfn

METRIC_SHOTS = 4
METRIC_SEED = 0
_METRICS = collections.Counter()
_PARTS: dict = {}

# R13: byte-identical copy of the pre-optimisation ``_surface_finish_normalise.py`` (plan-13 source), frozen
# before any edit; never edited afterwards (also recorded in code/docs/surface_finish_reference/README.md)
REF_PATH = Path(__file__).with_name('_surface_finish_normalise_ref.py')
REF_SHA256 = '234c6c4f49f833438b5894ff17faf4a47064b925d18879d352853ede2b7344f7'


def _record(name: str, problems: list, report: dict, *, part: str = 'tools',
            report_name: str = 'surface_finish_normalisation_report.json') -> None:
    _PARTS[(name, part)] = len(problems)
    _METRICS[name] = sum(v for (n, _), v in _PARTS.items() if n == name)
    path = os.environ.get('COLLAB_METRICS_FILE')
    if path:
        p = Path(path)
        try:
            metrics = dict(json.loads(p.read_text()).get('metrics', {}))
        except (OSError, ValueError):
            metrics = {}
        metrics.update({k: float(v) for k, v in _METRICS.items()})
        p.write_text(json.dumps({'metrics': metrics, 'shots': METRIC_SHOTS, 'seed': METRIC_SEED}, indent=2) + '\n')
        p.with_name(report_name).write_text(json.dumps({'problems': problems, **report}, indent=1, default=str) + '\n')
    assert not problems, problems[:10]


def test_ref_frozen():
    """The frozen pre-edit reference is unchanged (its SHA-256 is fixed here and in the reference README)."""
    got = hashlib.sha256(REF_PATH.read_bytes()).hexdigest()
    probs = [] if got == REF_SHA256 else [f'frozen reference sha256 {got} != REF_SHA256 {REF_SHA256!r}']
    readme = Path(__file__).parents[3] / 'docs' / 'surface_finish_reference' / 'README.md'
    if REF_SHA256 not in readme.read_text() or not REF_SHA256:
        probs.append('REF_SHA256 not recorded in the reference README')
    _record('surface_finish_normalisation_tool_mismatch_count', probs, {'ref_sha256': got}, part='ref_frozen',
            report_name='surface_finish_normalisation_ref_frozen.json')


# ── R13 equivalence: frozen reference / memoised / memo-disabled ──────────

def ref_module():
    from cultiv._construction import _surface_finish_normalise_ref as ref
    return ref


def _canon_code(code, memo: dict, hash_codes: bool):
    k = id(code)
    if k not in memo:
        body = ['Code', code.name, [repr(q) for q in code.data], repr(code.rect),
                [[str(t.pauli), repr(t.measure)] for t in code.tiles], str(code.logical_x), str(code.logical_z)]
        if hash_codes:
            body = ['Code#', hashlib.sha256(json.dumps(body).encode()).hexdigest()]
        memo[k] = (code, body)            # the object is kept alive so that its id is not reused
    return memo[k][1]


def canon(x, memo: dict | None = None, *, hash_codes: bool = False):
    """Independent canonical form (written for this test, not taken from the implementation): dict insertion
    order, list / tuple order and element types are part of the form; every ``Code`` (in steps, stages and the
    final code) is expanded to name, data order, rect, tiles in order with their measure positions and the
    logical X / Z (or the SHA-256 of that expansion)."""
    memo = {} if memo is None else memo
    if isinstance(x, ci.Code):
        return _canon_code(x, memo, hash_codes)
    if isinstance(x, dict):
        return ['D', [[canon(k, memo, hash_codes=hash_codes), canon(v, memo, hash_codes=hash_codes)] for k, v in x.items()]]
    if isinstance(x, (list, tuple)):
        return ['L' if isinstance(x, list) else 'T', [canon(v, memo, hash_codes=hash_codes) for v in x]]
    if isinstance(x, (set, frozenset)):
        return ['S', sorted(json.dumps(canon(v, memo, hash_codes=hash_codes)) for v in x)]
    if x is None or isinstance(x, (bool, int, float, str)):
        return [type(x).__name__, x]
    return ['R', type(x).__name__, repr(x)]


def canon_str(x, *, hash_codes: bool = False) -> str:
    return json.dumps(canon(x, hash_codes=hash_codes))


def first_diff(a, b, path: str = '') -> str | None:
    """Path of the first difference of two canonical forms."""
    if type(a) is not type(b):
        return f'{path} (type)'
    if isinstance(a, list):
        if len(a) != len(b):
            return f'{path} (length {len(a)} != {len(b)})'
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f'{path}[{i}]')
            if d:
                return d
        return None
    return None if a == b else f'{path} ({str(a)[:60]} != {str(b)[:60]})'


def _segments(mod, p, occupied) -> list:
    return [mod.rot_segments(p, rid, occupied=occupied) for rid in mod.rot_ids()]


def _compare(label: str, ref_obj, others: dict, probs: list, *, hash_codes: bool = False) -> None:
    a = canon(ref_obj, hash_codes=hash_codes)
    for name, obj in others.items():
        b = canon(obj, hash_codes=hash_codes)
        d = first_diff(a, b)
        if d:
            probs.append(f'{label}: ref != {name} at {d}')


FIXTURE_OCC = frozenset((u, v) for u in range(-1, 4) for v in range(4, 12))   # rows above the 3x3 P (as in fixtures())


def test_memo_equivalence_fixture():
    """ref == memo (cold and warm cache) == memo-disabled for all 768 rotation ids (ordered canonical segments)
    on the 3x3 exchanged A and B patches without and with the fixture occupancy, and for domain_counts,
    legacy_comparison, dedup_by_stage_sha (kept order and dedup_of) and the whole fixtures() report."""
    ref = ref_module()
    probs: list = []
    summary: dict = {}
    sfn.memo_clear()
    for colouring in ('A', 'B'):
        p = ci.rect_code(0, 2, 0, 2, colouring, 'exchanged', name='P')
        for occ_name, occ in (('none', frozenset()), ('upper', FIXTURE_OCC)):
            key = f'{colouring}/{occ_name}'
            segs_ref = _segments(ref, p, occ)
            segs_pass1 = _segments(sfn, p, occ)           # the first loop starts from an empty cache
            segs_warm = _segments(sfn, p, occ)            # every prefix now served from the cache
            with sfn.memo_disabled():
                segs_nomemo = _segments(sfn, p, occ)
            if [s['rid'] for s in segs_ref] != [ref.rot_id_str(r) for r in ref.rot_ids()] or len(segs_ref) != 768:
                probs.append(f'{key}: reference domain order / size')
            _compare(f'{key} rot_segments', segs_ref, {'memo_pass1': segs_pass1, 'memo_warm': segs_warm, 'nomemo': segs_nomemo}, probs)
            kept_ref, dd_ref = ref.dedup_by_stage_sha([s for s in segs_ref if s['status'] == 'constructed'])
            for name, segs in (('memo', segs_warm), ('nomemo', segs_nomemo)):
                kept, dd = sfn.dedup_by_stage_sha([s for s in segs if s['status'] == 'constructed'])
                if [s['rid'] for s in kept] != [s['rid'] for s in kept_ref] or list(dd.items()) != list(dd_ref.items()):
                    probs.append(f'{key}: dedup_by_stage_sha differs ({name})')
            summary[key] = {'statuses': dict(collections.Counter(s['status'] for s in segs_ref)), 'kept': len(kept_ref),
                            'dedup_of': len(dd_ref)}
            dc_ref = ref.domain_counts(p, occupied=occ, required=3)
            dc_memo = sfn.domain_counts(p, occupied=occ, required=3)
            with sfn.memo_disabled():
                dc_nomemo = sfn.domain_counts(p, occupied=occ, required=3)
            _compare(f'{key} domain_counts', dc_ref, {'memo': dc_memo, 'nomemo': dc_nomemo}, probs)
            lg_ref = ref.legacy_comparison(p, occupied=occ)
            lg_memo = sfn.legacy_comparison(p, occupied=occ)
            with sfn.memo_disabled():
                lg_nomemo = sfn.legacy_comparison(p, occupied=occ)
            _compare(f'{key} legacy_comparison', lg_ref, {'memo': lg_memo, 'nomemo': lg_nomemo}, probs)
    fx_ref = ref.fixtures()
    fx_memo = sfn.fixtures()
    with sfn.memo_disabled():
        fx_nomemo = sfn.fixtures()
    _compare('fixtures()', fx_ref, {'memo': fx_memo, 'nomemo': fx_nomemo}, probs)
    stats = sfn.memo_stats()
    if not stats['rot_prefix']['hits'] or not stats['_d_prefix_cached']['hits']:
        probs.append(f'the memoised path did not exercise its caches: {stats}')
    _record('surface_finish_normalisation_tool_mismatch_count', probs, {'summary': summary, 'memo_stats': stats},
            part='memo_equivalence_fixture', report_name='surface_finish_memo_equivalence_fixture.json')


def _first_constructed_rid(p, occ=frozenset()):
    with sfn.memo_disabled():
        for rid in sfn.rot_ids():
            if sfn.rot_segments(p, rid, occupied=occ)['status'] == 'constructed':
                return rid
    raise AssertionError('no constructed rotation on the fixture patch')


def test_memo_mutation_isolation():
    """Mutating a returned segment (cold miss and warm hit) never changes a later result."""
    probs: list = []
    p = ci.rect_code(0, 2, 0, 2, 'A', 'exchanged', name='P')
    rid = _first_constructed_rid(p)
    invalid = next(r for r in sfn.rot_ids() if sfn.rot_segments(p, r)['status'] == 'construction_invalid')
    for r in (rid, invalid):
        with sfn.memo_disabled():
            want = canon_str(sfn.rot_segments(p, r))
        sfn.memo_clear()
        for attempt in ('cold', 'warm'):
            seg = sfn.rot_segments(p, r)
            if canon_str(seg) != want:
                probs.append(f'{sfn.rot_id_str(r)} {attempt}: differs before mutation')
            # mutate every mutable container reachable from the result
            for k in ('delta', 'start_cuts', 'end_cuts', 'walk_distances', 'types', 'br_cuts', 'steps', 'stages'):
                v = seg.get(k)
                if isinstance(v, list):
                    if v and isinstance(v[0], list):
                        v[0].append(999)
                    if v and isinstance(v[0], dict):
                        v[0].clear()
                    v.append('mutated')
            if isinstance(seg.get('reset_bases'), dict):
                seg['reset_bases']['mutated'] = 'Q'
            seg['final'] = None
            seg['status'] = 'mutated'
        again = sfn.rot_segments(p, r)
        if canon_str(again) != want:
            probs.append(f'{sfn.rot_id_str(r)}: result changed after mutating earlier returns')
    _record('surface_finish_normalisation_tool_mismatch_count', probs, {'rid': sfn.rot_id_str(rid), 'invalid': sfn.rot_id_str(invalid)},
            part='memo_mutation_isolation', report_name='surface_finish_memo_mutation_isolation.json')


def test_memo_key_negatives():
    """A change of any P attribute read by the prefix or of a variant component is a different cache entry
    (a miss), and the memoised result of the changed input equals its uncached result; r_mid / RECOLOUR and a
    non-clashing occupancy share the prefix (a hit)."""
    import dataclasses
    probs: list = []
    p = ci.rect_code(0, 2, 0, 2, 'A', 'exchanged', name='P')
    rid = _first_constructed_rid(p)
    d_, c_, (sched, sense, odd), r_mid, rc = rid
    other_odd = 'last' if odd == 'first' else 'first'
    other_sense = 'CCW' if sense == 'CW' else 'CW'
    other_sched = 'seq' if sched == 'sync' else 'sync'
    tiles = list(p.tiles)
    j = next(i for i, t in enumerate(tiles) if t.measure is not None)
    moved = dataclasses.replace(tiles[j], measure=(tiles[j].measure[0] + 100, tiles[j].measure[1]))
    variants_p = {
        'name': dataclasses.replace(p, name='P_other'),
        'logical_x': dataclasses.replace(p, logical_x=p.logical_z),
        'logical_z': dataclasses.replace(p, logical_z=p.logical_x),
        'tile_measure': dataclasses.replace(p, tiles=tuple(tiles[:j] + [moved] + tiles[j + 1:])),
        'tile_order': dataclasses.replace(p, tiles=tuple(reversed(tiles))),
        'data_order': dataclasses.replace(p, data=tuple(reversed(p.data))),
    }
    variants_rid = {
        'odd': (d_, c_, (sched, sense, other_odd), r_mid, rc),
        'sense': (d_, c_, (sched, other_sense, odd), r_mid, rc),
        'sched': (d_, c_, (other_sched, sense, odd), r_mid, rc),
        'case': (d_, next(x for x in sfn.CASE_NAMES if x != c_), (sched, sense, odd), r_mid, rc),
        'direction': (next(x for x in sfn.DIRECTIONS if x != d_), c_, (sched, sense, odd), r_mid, rc),
    }
    rows = {}

    def miss_count():
        return sfn.memo_stats()['rot_prefix']['misses']

    def run(label, pp, rr, *, legacy=False, expect_miss=True, occ=frozenset()):
        before = miss_count()
        got = sfn.rot_segments(pp, rr, occupied=occ, legacy_walk=legacy)
        missed = miss_count() > before
        status = got['status']
        if status != 'occupancy_rejected' and missed != expect_miss:
            probs.append(f'{label}: cache {"miss" if missed else "hit"} (expected {"miss" if expect_miss else "hit"})')
        with sfn.memo_disabled():
            want = sfn.rot_segments(pp, rr, occupied=occ, legacy_walk=legacy)
        if canon_str(got) != canon_str(want):
            probs.append(f'{label}: memoised result differs from the uncached result')
        rows[label] = {'status': status, 'miss': missed}

    sfn.memo_clear()
    run('base', p, rid)
    run('base_again', p, rid, expect_miss=False)
    for k, pp in variants_p.items():
        if sfn._p_signature(pp) == sfn._p_signature(p):
            probs.append(f'P signature ignores {k}')
        try:
            run(f'P:{k}', pp, rid)
        except ci.ToolError as ex:            # a modified P may not be a valid input; the key still differs
            rows[f'P:{k}'] = {'status': f'ToolError: {str(ex)[:60]}'}
            try:                              # the uncached path raises the same error (exceptions are never cached)
                with sfn.memo_disabled():
                    sfn.rot_segments(pp, rid)
                probs.append(f'P:{k}: memoised path raised ToolError, uncached path did not')
            except ci.ToolError as ex2:
                if str(ex2) != str(ex):
                    probs.append(f'P:{k}: ToolError differs between memoised and uncached paths')
    for k, rr in variants_rid.items():
        run(f'rid:{k}', p, rr)
    run('legacy_walk', p, rid, legacy=True)
    other_r = next(x for x in sfn.R_MID if x != r_mid)
    run('r_mid_shares_prefix', p, (d_, c_, (sched, sense, odd), other_r, rc), expect_miss=False)
    run('recolour_shares_prefix', p, (d_, c_, (sched, sense, odd), r_mid, not rc), expect_miss=False)
    run('far_occupancy_shares_prefix', p, rid, expect_miss=False, occ=frozenset({(500, 500)}))
    _record('surface_finish_normalisation_tool_mismatch_count', probs, {'rid': sfn.rot_id_str(rid), 'rows': rows},
            part='memo_key_negatives', report_name='surface_finish_memo_key_negatives.json')


def _grammar_problems() -> list:
    probs = []
    ids = sfn.rot_ids()
    if len(ids) != 768 or len({sfn.rot_id_str(r) for r in ids}) != 768:
        probs.append(f'domain size / uniqueness: {len(ids)}')
    for r in ids:
        s = sfn.rot_id_str(r)
        if sfn.rot_id_parse(s) != r or sfn.rot_id_str(sfn.rot_id_parse(s)) != s:
            probs.append(f'round trip fails for {s}')
            break
        if s.count('|') != 3 or len(s.split('|')[1][3:].split(',')) != 3:
            probs.append(f'grammar of {s}')
            break
    for bad in ('Nf|BR:sync,CW|r2|keep',                 # former 2-token form (384 domain)
                'Nf|BR:sync,CW,first,last|r2|keep',      # 4 tokens
                'Nf|BR:sync,CW,mid|r2|keep',             # odd outside {first, last}
                'Nf|BR:fast,CW,first|r2|keep',           # sched outside {sync, seq}
                'Nf|BR:sync,CW,first|r7|keep',           # r_mid outside {2, 15}
                'Qf|BR:sync,CW,first|r2|keep',           # direction outside the domain
                'Nf|BR:sync,CW,first|r2'):               # 3 pipe fields
        try:
            sfn.rot_id_parse(bad)
            probs.append(f'parse accepted {bad!r}')
        except ValueError:
            pass
    return probs


def _hand_walk_problems() -> tuple[list, dict]:
    """5x5 workspace (p = 16, corners 0, 4, 8, 12); one cut from slot position 1 (side L) to the corner 4,
    clockwise, d = 3 (odd).  Hand walks: first [1, 2, 4], last [1, 3, 4].  Run rule derived here from the slot
    colours (a cut at s inside one side is invalid iff colour(s-1) == t_before and colour(s) == t_after);
    t_before = colour(slot 1) makes the start valid, so the 1-slot move at the first step lands on an invalid
    position and only ``last`` is valid."""
    rect = (0, 4, 0, 4)
    slots = ci.side_slots(*rect)
    flat = [sl for s in ci.SIDES for sl in slots[s]]
    side_of = [s for s in ci.SIDES for _ in slots[s]]
    col = [ci.colour_basis(*sl[0], 'A') for sl in flat]
    probs = []
    if len(flat) != 16 or side_of[0:4] != ['L'] * 4 or side_of[4] == 'L':
        probs.append(f'hand fixture geometry assumption broken: {side_of}')
    if not all(col[i] != col[i + 1] for i in range(3)):
        probs.append('hand fixture: side L colours do not alternate')
    tb = col[1]
    ta = 'Z' if tb == 'X' else 'X'

    def valid(s):
        a, b = (s - 1) % 16, s % 16
        return side_of[a] != side_of[b] or not (col[a] == tb and col[b] == ta)

    want = {'first': [1, 2, 4], 'last': [1, 3, 4]}
    want_bad = {o: [(i, s) for i, s in enumerate(w) if not valid(s)] for o, w in want.items()}
    if want_bad['last'] or not want_bad['first'] or want_bad['first'][0] != (1, 2):
        probs.append(f'hand fixture: unexpected independent validity {want_bad}')
    got = {}
    for odd in ('first', 'last'):
        path, bad = sfn.odd_walk(rect, 'A', 1, 4, tb, ta, 'CW', odd)
        got[odd] = {'path': path, 'bad': [list(x) for x in bad]}
        if path != want[odd]:
            probs.append(f'{odd}: walk {path} != hand {want[odd]}')
        if [tuple(x) for x in bad] != want_bad[odd]:
            probs.append(f'{odd}: run-rule violations {bad} != independent {want_bad[odd]}')
    # br_codes rejects the first walk with a reason naming the odd rule, cut and position
    types = (tb, ta, tb, ta)
    starts, ends = [0, 1, 8, 12], [0, 4, 8, 12]          # cuts 0, 2, 3 stay on corners (d = 0)
    try:
        sfn.br_codes(rect, 'A', starts, ends, types, ('sync', 'CW', 'first'))
        probs.append('br_codes accepted the run-rule-violating first walk')
    except sfn.ScheduleInvalid as ex:
        got['first_reason'] = str(ex)
        if 'run rule: odd=first cut 1 pos 2' not in str(ex):
            probs.append(f'first rejection reason: {ex}')
    return probs, {'colours_L': col[:4], 't_before': tb, 'got': got, 'want': want, 'want_bad': want_bad}


def _legacy_table() -> dict:
    """Non-adopted diagnostic: former colour-forced walk (384) vs first / last on the actual 15x15 exchanged P
    rectangles (colouring A: c1, B: c2 / c3)."""
    out = {}
    for colouring in ('A', 'B'):
        p = ci.rect_code(0, 14, 0, 14, colouring, 'exchanged', name=f'P15{colouring}')
        out[colouring] = sfn.legacy_comparison(p)
    return out


def test_normalisation_tools():
    fx = sfn.fixtures()
    probs = [f'check {k} failed' for k, v in fx['checks'].items() if not v]
    if len(sfn.rot_ids()) != 768:
        probs.append('domain size != 768')
    for direction, row in fx['reduced_tables'].items():
        if not row['equal']:
            probs.append(f'{direction}: reduced table differs from the plan hand values: {row}')
    probs += _grammar_problems()
    hw_probs, hw = _hand_walk_problems()
    probs += hw_probs
    # rot_segments level: where exactly one odd rule constructs, the other carries the run-rule reason naming
    # its odd rule (the walk-level case "only the colour-matching side is valid" is the hand fixture above; in
    # the reduced family the list may be empty because every odd-distance start fails the delta rule first)
    oa = fx['odd_axis']
    red = fx['reduced_constructions']
    for k in oa['exactly_one_by_run_rule']:
        for odd in ('first', 'last'):
            row = red[f'{k},{odd}']
            if row['status'] != 'constructed' and f'run rule: odd={odd}' not in str(row['reason']):
                probs.append(f'{k},{odd}: invalid without the run-rule reason')
    # even distances: identical stage SHA, merged by D2 with dedup_of (domain_counts on the same 3x3 P)
    dedup = fx['domain_counts']['dedup_of']
    if not oa['even_distance_merged']:
        probs.append('no even-distance pair merged')
    for k in oa['even_distance_merged']:
        head, var = k.split('|')
        f_id = f'{head}|BR:{var},first|r2|keep'
        l_id = f'{head}|BR:{var},last|r2|keep'
        if red[f'{k},first']['stage_sha'] != red[f'{k},last']['stage_sha']:
            probs.append(f'{k}: even distances with different stage SHA')
        # (the N direction is occupancy-rejected in the domain-count fixture)
        if head[0] != 'N' and (l_id not in dedup or dedup.get(l_id) != dedup.get(f_id, f_id)):
            probs.append(f'{k}: last not merged with first by dedup_of ({dedup.get(l_id)} vs {dedup.get(f_id, f_id)})')
    # label-only odd variant rejected by the semantics fixture; the implementation passes it
    if fx['odd_semantics']['label_only_negative']['ok'] or not fx['odd_semantics']['implementation']['ok']:
        probs.append(f"odd semantics fixture: {fx['odd_semantics']}")
    # P1 cache key reflects the odd rule: different paths -> different keys; identical stages -> same key
    from cultiv._construction import _surface_finish_bundle as sfb
    for k in oa['first_last_differ']:
        if sfb.p1_cache_key({'stage_sha': red[f'{k},first']['stage_sha']}) == sfb.p1_cache_key({'stage_sha': red[f'{k},last']['stage_sha']}):
            probs.append(f'{k}: P1 cache key ignores the odd rule')
    legacy = _legacy_table()
    for colouring, tab in legacy.items():
        if len(tab['rows']) != 96:
            probs.append(f'legacy table {colouring}: {len(tab["rows"])} rows != 96')
        for r in tab['rows']:
            for odd in ('first', 'last'):
                if r[odd] != 'constructed' and not r[f'{odd}_reason']:
                    probs.append(f'legacy table {colouring} {r["key"]} {odd}: invalid without reason')
    report = {'fixtures': fx, 'hand_walk': hw,
              'legacy_384_comparison': {c: {'summary': t['summary'], 'rows': t['rows']} for c, t in legacy.items()}}
    _record('surface_finish_normalisation_tool_mismatch_count', probs, report)
