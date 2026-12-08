"""R3 A3 / R7 diagnosis: production event order vs the draft's timeline model, per cell.

The draft's ``production_timeline_check`` compares the production event signature (block stage completions from
``built['stage_events']``, N_T round completions from ``built['nt_completions']``) with the model signature
(``_surface_finish_timeline.production_timeline`` on LOCAL scheduler layer counts ``stage_layer_counts``).  This
module recomputes both sides independently from the built production and locates the first divergence:

* ``block_layer_counts``: per block stage, the production compilation's layer count (difference of consecutive
  completion layers) against the local-scheduler count of the model;
* ``nt_rounds``: the N_T completions must be every 6 layers from t = 0 (phase fixed at t = 0, never restarted);
* ``merge_wait``: production merge wait against the model's.

Verdict: ``consistent``; ``check_scope_defect_no_interface`` (no IF-3: production compares up to B_conv but the
draft model still appends the merge wait and the N_T rounds completing inside it; inside the production scope model
and production agree -- fixed by the registered fork ``timeline_check_scoped``); ``unexplained`` (reported as such);
``timeline_model_defect`` (production is internally consistent -- N_T 6-periodic, merge wait
matches its own phase -- but the local-scheduler layer counts of some stage differ from the production compilation:
the model, and every C_full window built from it, does not follow production; fixed by the registered fork
``production_block_layers`` which takes the layer counts from the production stream); ``production_defect`` (the
production stream itself breaks the N_T schedule).  The verdict is reproduced from a second, independent build.
"""

from __future__ import annotations

from typing import Any

PERIOD = 6


def production_block_layers(built: dict[str, Any]) -> dict[str, Any]:
    """Fork ``production_block_layers`` (replaces ``_surface_finish_timeline.stage_layer_counts`` for C_full timelines
    of an actual cell): per block stage, the number of layers the PRODUCTION compilation used."""
    conv_seg = next(s for s in built['segments'] if s['label'] == 'conversion')
    start = conv_seg['layers'][0]
    block = [e for e in built['stage_events'] if e['label'] in ('conversion', 'normalisation')]
    completions = [e['layer'] - start for e in block]
    counts = [b - a for a, b in zip([0] + completions[:-1], completions)]
    return {'start': start, 'completions': completions, 'counts': counts, 'kinds': [e['kind'] for e in block]}


def diagnose_built(built: dict[str, Any]) -> dict[str, Any]:
    from cultiv._construction import _surface_finish_circuit as sfc
    from cultiv._construction import _surface_finish_timeline as sft
    comp = built['components']
    stages = list(comp['conv']['stages']) + list(comp['norm']['stages'])
    codes = list(comp['conv']['codes']) + [s['code'] for s in comp['norm']['steps']] + [comp['norm']['final'], comp['nt']]
    if comp['seam'].get('status') == 'ok':
        codes.append(comp['seam']['merged'])
    model_counts = sft.stage_layer_counts(stages, sfc.tile_centres(codes))
    prod = production_block_layers(built)
    out: dict[str, Any] = {'n_stages': len(stages), 'model_counts': model_counts, 'production_counts': prod['counts']}
    diff = [j for j, (a, b) in enumerate(zip(model_counts, prod['counts'])) if a != b]
    if len(model_counts) != len(prod['counts']):
        diff.append(min(len(model_counts), len(prod['counts'])))
    out['first_count_divergence'] = None if not diff else {
        'stage': diff[0], 'kind': prod['kinds'][diff[0]] if diff[0] < len(prod['kinds']) else None,
        'model': model_counts[diff[0]] if diff[0] < len(model_counts) else None,
        'production': prod['counts'][diff[0]] if diff[0] < len(prod['counts']) else None}
    out['n_count_divergences'] = len(diff)
    ntc = sorted(built['nt_completions'])
    gaps = sorted({b - a for a, b in zip(ntc, ntc[1:])})
    out['nt_rounds'] = {'n': len(ntc), 'first': ntc[0] if ntc else None, 'gaps': gaps,
                        'periodic_from_t0': bool(ntc) and gaps == [PERIOD] and ntc[0] % PERIOD == 0}
    phase = prod['start'] % PERIOD
    merge = built['boundaries'].get('merge')
    b_conv = prod['completions'][-1] if prod['completions'] else 0
    out['merge_wait'] = {'production': None if merge is None else merge.get('merge_wait_layers'),
                         'own_phase_rule': (-(phase + b_conv)) % PERIOD, 'interface_built': merge is not None}
    chk = sfc.production_timeline_check(built)
    out['draft_check'] = {k: chk.get(k) for k in ('model_equals_production', 'merge_wait_equal', 'ok')}
    prod_ok = out['nt_rounds']['periodic_from_t0'] and (merge is None or out['merge_wait']['production'] == out['merge_wait']['own_phase_rule'])
    tl_model = sft.production_timeline(stages, model_counts, phase)
    out['model_signature_equal_full'] = _signature_equal(built, tl_model, prod['start'])
    # without IF-3 the production stream ends its comparison at B_conv, while the model still adds the merge wait:
    # compare inside the production scope (events up to B_conv) and list what lies outside it
    scoped = dict(tl_model, groups=[g for g in tl_model['groups'] if g[0]['layer'] <= tl_model['b_conv']])
    beyond = [e for g in tl_model['groups'] if g[0]['layer'] > tl_model['b_conv'] for e in g]
    out['model_signature_equal_in_production_scope'] = _signature_equal(built, scoped, prod['start'])
    out['model_events_beyond_b_conv'] = [{'layer': e['layer'], 'who': e['who']} for e in beyond]
    if not prod_ok:
        verdict = 'production_defect'
    elif diff:
        verdict = 'timeline_model_defect'
    elif out['model_signature_equal_full']:
        verdict = 'consistent'
    elif merge is None and out['model_signature_equal_in_production_scope'] and beyond and all(e['who'] == 'N_T' for e in beyond):
        verdict = 'check_scope_defect_no_interface'
    else:
        verdict = 'unexplained'
    # with the production counts the model reproduces the production signature (the fork's claim)
    tl_fork = sft.production_timeline(stages, prod['counts'], phase) if prod['counts'] and len(prod['counts']) == len(stages) else None
    out['fork_model_equals_production'] = None if tl_fork is None else _signature_equal(built, tl_fork, prod['start'])
    out['verdict'] = verdict
    return out


def scoped_timeline_check(built: dict[str, Any]) -> dict[str, Any]:
    """Fork ``timeline_check_scoped`` of ``production_timeline_check``: without IF-3 the model is compared only inside
    the production scope (events up to B_conv; no merge wait exists); with IF-3 the draft check is unchanged."""
    r = diagnose_built(built)
    ok = r['verdict'] in ('consistent', 'check_scope_defect_no_interface')
    return {'ok': ok, 'verdict': r['verdict'], 'scope': 'B_conv' if r['merge_wait']['production'] is None else 'merge'}


def _signature_equal(built: dict[str, Any], tl: dict[str, Any], start: int) -> bool:
    from cultiv._construction import _surface_finish_timeline as sft
    merge = built['boundaries'].get('merge')
    end_layer = merge['layer'] if merge is not None else built['boundaries']['B_conv']['layer']
    block = [e for e in built['stage_events'] if e['label'] in ('conversion', 'normalisation')]
    evs = [{'layer': e['layer'] - start, 'who': 'block', 'stage': j, 'kind': e['kind']} for j, e in enumerate(block)]
    evs += [{'layer': L - start, 'who': 'N_T', 'kind': 'round'} for L in built['nt_completions'] if start < L <= end_layer]
    evs.sort(key=lambda e: (e['layer'], e['who'] != 'block'))
    groups: list[list[dict[str, Any]]] = []
    for e in evs:
        if groups and groups[-1][0]['layer'] == e['layer']:
            groups[-1].append(e)
        else:
            groups.append([e])
    prod_sig = [tuple((e['who'], e.get('stage'), e['kind']) for e in g) for g in groups]
    return sft.event_signature(tl) == prod_sig


def diagnose(d: int, c: int) -> dict[str, Any]:
    """Two independent builds of the evaluation chain's production; the verdict must reproduce."""
    from cultiv._outer import _production as prd
    chain = prd.evaluation_chain(d, c)
    a = diagnose_built(prd.build(d, c, chain))
    b = diagnose_built(prd.build(d, c, chain))
    keep = ('verdict', 'model_counts', 'production_counts', 'first_count_divergence', 'nt_rounds', 'merge_wait',
            'model_signature_equal_in_production_scope', 'model_events_beyond_b_conv')
    return {'d': d, 'c': c, **a, 'reproduced': all(a[k] == b[k] for k in keep)}
