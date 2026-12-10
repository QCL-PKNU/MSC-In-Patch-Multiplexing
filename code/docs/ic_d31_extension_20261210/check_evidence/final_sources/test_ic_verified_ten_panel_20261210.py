"""Evidence-linked comparison of completed d3/d5 layouts at five final sizes."""
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import json
import shutil

import numpy as np

from cultiv._construction._surface_code import make_surface_code
from test_ic_escape_validation_map_20261208 import hull


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'code/docs/ic_verified_ten_panel_20261210'
PRIOR_CASES = {
    (3, 15): (12, 'ic_d3_d15_spaced_escape_20261209/mixed'),
    (3, 19): (20, 'ic_d3_spaced_scale_20261209'),
    (3, 23): (24, 'ic_d3_d23_central_escape_20261209'),
    (3, 27): (48, 'ic_d27_extension_20261210/compatible'),
    (5, 15): (5, 'ic_d5_spaced_scale_20261209/center'),
    (5, 19): (8, 'ic_d5_spaced_scale_20261209'),
    (5, 23): (16, 'ic_d5_d23_direct_completion_20261209'),
    (5, 27): (20, 'ic_d27_extension_20261210'),
}


def case_folder(d, D):
    if D != 31:
        return ROOT / 'code/docs' / PRIOR_CASES[d, D][1]
    folder = ROOT / 'code/docs/ic_d31_extension_20261210'
    compatible = folder / 'compatible'
    # A retained compatible subset is the final result when present. Do not
    # silently fall back to a superseded proposal if its evidence is unfinished.
    if (compatible / f'layouts/d{d}_D{D}.json').exists():
        return compatible
    return folder


def test_verified_ten_panel_figure():
    OUT.mkdir(exist_ok=True)
    sources = {}

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def record(path):
        sources[str(path.relative_to(ROOT))] = sha(path)
        return sources[str(path.relative_to(ROOT))]

    def read(path):
        record(path)
        return json.loads(path.read_text())

    def verify_source_manifest(manifest):
        assert manifest
        for relative_path, expected in manifest.items():
            path = (ROOT / relative_path).resolve(strict=True)
            path.relative_to(ROOT)
            assert record(path) == expected, relative_path

    cases = []
    rows = []
    for d in (3, 5):
        for D in (15, 19, 23, 27, 31):
            folder = case_folder(d, D)
            lp = folder / f'layouts/d{d}_D{D}.json'
            layout = read(lp)
            vp = folder / f'validation/d{d}_D{D}'
            ic = read(vp / 'ic_million.json')
            branch = read(vp / 'branch_validation.json')
            selected = layout['layout']['selected']
            n = layout['layout']['N']
            if D != 31:
                assert n == PRIOR_CASES[d, D][0]
            assert layout['d'] == d and layout['D'] == D
            assert ic['completed'] and branch['completed']
            assert sha(lp) == ic['layout_sha256'] == branch['layout_sha256']
            assert len(selected) == len(branch['sites']) == branch['validated_branches'] == n
            assert branch['unresolved_branches'] == branch['trials_with_unresolved_winner'] == 0
            assert ic['shots'] == 1_000_000 and branch['adaptive_trials'] == 10_000
            assert all(ic[k] for k in (
                'noisy_per_wire_trace_equal', 'projected_detector_DEM_equal',
                'no_cross_IC_noise_mechanisms', 'nearest_neighbor_CX',
                'no_simultaneous_CX_collisions'))

            if D >= 27:
                exact = read(vp / 'canonical_acceptance.json')
                assert exact['completed']
                verify_source_manifest(exact['source_sha256'])
                if 'layout_sha256' in exact:
                    assert exact['layout_sha256'] == sha(lp)
                assert set(exact['exact_signed_channels']) == {
                    str(j) for j in layout['canonical_jobs']}
                assert all(set(channel) == set('XYZ')
                    for channel in exact['exact_signed_channels'].values())
                assert all(t['holds'] and not t['opposite_holds']
                    for channel in exact['exact_signed_channels'].values()
                    for t in channel.values())

            canonical_faults = {}
            for i, (site, b) in enumerate(zip(selected, branch['sites'])):
                assert b['site'] == i and b['index'] == site['index'] and b['passed']
                assert all(b[k] for k in (
                    'projected_full_DEM_equals_single', 'winner_IC_data_never_reset',
                    'no_cross_IC_fault_terms', 'full_prefix_matches_frozen_IC_run',
                    'ideal_256_shots'))
                jp = vp / 'jobs' / f"{site['job']:04d}.json"
                job = read(jp)
                assert sha(jp) == branch['job_evidence_sha256'][str(jp.relative_to(ROOT))]
                assert job['completed'] and job['passed']
                assert (job['d'], job['D'], job['job']) == (d, D, site['job'])
                assert job['audit']['complete_channel']['quantum_channel_preserved']
                faults = job['audit']['single_faults']
                assert all(faults[k] == 0 for k in (
                    'misdecoded', 'undetected', 'opposite_observable_collisions'))
                canonical_faults[str(site['job'])] = faults
                circuit_sha = record(jp.with_suffix('.stim'))
                assert circuit_sha == b['canonical_circuit_evidence_sha256']
                if D >= 27:
                    accepted_path = ROOT / job['accepted_source']
                    accepted = read(accepted_path)
                    accepted_sha = exact['source_sha256'][job['accepted_source']]
                    assert sha(accepted_path) == accepted_sha == job['accepted_source_sha256']
                    assert job == dict(accepted, accepted_source=job['accepted_source'],
                                       accepted_source_sha256=accepted_sha)
                    accepted_circuit = accepted_path.with_suffix('.stim')
                    assert circuit_sha == exact['source_sha256'][
                        str(accepted_circuit.relative_to(ROOT))] == record(accepted_circuit)
                rows.append(dict(
                    d=d, D=D, label=f'N{i}', job=site['job'],
                    origin_x=site['origin_xy'][0], origin_y=site['origin_xy'][1],
                    turn=site['turn'], IC_verified=True, direct_Escape_verified=True))

            supports = [np.asarray(s['support_xy']) for s in selected]
            gap = min(float(np.abs(a[:, None, :] - b[None, :, :]).sum(axis=2).min())
                for a, b in combinations(supports, 2))
            assert gap >= 2
            assert record(vp / 'branch_trials.npz') == branch['trials_sha256']
            counts = {k: layout['layout'][k] for k in ('corner', 'edge', 'interior')}
            assert sum(counts.values()) == n
            cases.append(dict(
                d=d, D=D, N=n, counts=counts, sites=selected,
                allocation=layout['allocation_xy'], minimum_support_distance=gap,
                verified=n, layout_path=str(lp.relative_to(ROOT)),
                accepted=sum(s['accepted_trials'] for s in branch['sites']),
                accepted_errors=sum(s['accepted_errors'] for s in branch['sites']),
                adaptive_trials=branch['adaptive_trials'], IC_shots=ic['shots'],
                individual_IC_acceptance=ic['individual_acceptance'],
                IC_at_least_one_passed=ic['at_least_one_passed'],
                no_passing_IC=branch['no_passing_IC'], noise_p=branch['noise_p'],
                decoder_gap=branch['gap'], canonical_single_faults=canonical_faults))

    # Preserve the observed stochastic error in the earlier D15 evidence.
    assert next(c for c in cases if (c['d'], c['D']) == (3, 15))['accepted_errors'] == 1

    # Selection history is distinct from the completed circuit evidence above.
    # Read the actual proposal and final layout instead of assuming the pending
    # filtered proposal eventually becomes the displayed verified result.
    d5_d31_history = None
    selection_notes = []
    d31_folder = ROOT / 'code/docs/ic_d31_extension_20261210'
    filtered_summary_path = d31_folder / 'filtered_geometry/summary.json'
    if filtered_summary_path.exists():
        filtered = read(filtered_summary_path)
        diagnostic = read(d31_folder / 'd5_job1169_logical_role_diagnostic.json')
        original = read(d31_folder / 'proposals/d5_D31.json')
        proposal_path = d31_folder / 'filtered_geometry/proposals/d5_D31.json'
        proposal = read(proposal_path)
        for evidence in (filtered, diagnostic):
            assert evidence['completed'] and (evidence['d'], evidence['D']) == (5, 31)
            verify_source_manifest(evidence['source_sha256'])
        assert not diagnostic['fixed_logical_compatibility']['passed']
        assert diagnostic['fixed_right_Z_contains_qubit']
        rejected_job = diagnostic['job']
        assert rejected_job in original['canonical_jobs']
        assert filtered['comparison_to_original']['original_rejected_job'] == rejected_job
        assert filtered['comparison_to_original']['original_proposed_sites'] == original['layout']['N']
        assert filtered['sites'] == proposal['layout']['N']
        assert filtered['canonical_jobs'] == proposal['canonical_jobs']
        verified = next(c for c in cases if (c['d'], c['D']) == (5, 31))
        matches_filtered = sha(ROOT / verified['layout_path']) == sha(proposal_path)
        d5_d31_history = dict(
            original_proposed_sites=original['layout']['N'], rejected_job=rejected_job,
            filtered_eligible_orbits=filtered['filtered_eligible_orbits'],
            original_eligible_orbits=filtered['original_eligible_orbits'],
            filtered_proposed_sites=filtered['sites'],
            filtered_canonical_jobs=filtered['canonical_jobs'],
            verified_sites=verified['verified'], verified_layout=verified['layout_path'],
            verified_layout_is_filtered_proposal=matches_filtered,
            original_rejection_is_location_impossibility_proof=False)
        selection_notes = [
            f"d5 D31 initially proposed {original['layout']['N']} sites; job {rejected_job} encountered a",
            'fixed-right-Z/local flag measurement-ancilla role conflict in the current constructor.',
            f"The fixed-logical compatibility filter retained {filtered['filtered_eligible_orbits']}/"
                f"{filtered['original_eligible_orbits']} finite candidate orbits. Reapplying the same",
            f"count, edge/interior balance and separation objectives selected {filtered['sites']} geometric sites",
            f"with canonical jobs {filtered['canonical_jobs']}. This geometry alone did not certify Escape.",
            (f"The displayed {verified['verified']}-site panel is the fully validated filtered proposal."
                if matches_filtered else
             f"The displayed {verified['verified']}-site panel uses a separately frozen verified layout; "
                'it is not the filtered proposal.'),
            'The rejected orbit is a current-constructor compatibility failure, not a location impossibility proof.',
        ]

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    font = Path('/tmp/NanumGothic-Regular.ttf')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({
        'font.family': font_manager.FontProperties(fname=font).get_name(),
        'pdf.fonttype': 42, 'svg.fonttype': 'path', 'axes.unicode_minus': False})
    green, ink, muted = '#087f5b', '#243449', '#52657b'
    fig, axes = plt.subplots(2, 5, figsize=(30, 16))
    fig.subplots_adjust(left=.048, right=.99, top=.825, bottom=.17,
                        wspace=.035, hspace=.29)
    for ax, r in zip(axes.flat, cases):
        d, D, n = r['d'], r['D'], r['N']
        L = D - 1
        ax.add_patch(Polygon([[-L, 0], [0, -L], [L, 0], [0, L]],
            facecolor='#f7f9fb', edgecolor='#687a90', lw=1.2, zorder=0))
        for tile in make_surface_code(D, D).tiles:
            pts = np.array([[q.real - L, q.imag] for q in tile.data_set])
            if len(pts) >= 3:
                ax.add_patch(Polygon(hull(pts),
                    facecolor='#6994b7' if tile.basis == 'X' else '#d78e8e',
                    edgecolor='none', alpha=.08, zorder=1))
        pts = np.asarray(r['allocation']) - [L, 0]
        ax.scatter(*pts.T, s=2.5, c='#cdd5df', linewidths=0, zorder=2)
        for i, site in enumerate(r['sites']):
            pts = np.asarray(site['support_xy']) - [L, 0]
            outline = hull([(x + dx, y + dy) for x, y in pts
                for dx, dy in ((-.22, -.22), (-.22, .22), (.22, -.22), (.22, .22))])
            ax.add_patch(Polygon(outline, facecolor=green, edgecolor='none',
                                alpha=.17, zorder=3))
            ax.add_patch(Polygon(outline, facecolor='none', edgecolor=green,
                                lw=1.0, zorder=4))
            ax.scatter(*pts.T, s=4.5, c=green, linewidths=0, zorder=5)
            ax.text(*pts.mean(axis=0), f'N{i}', ha='center', va='center',
                fontsize=6.3 if d == 3 else 7.5, fontweight='bold', color='white',
                zorder=6, bbox=dict(boxstyle='round,pad=.12', facecolor=green,
                                   edgecolor=green, lw=.2))
        ax.set_title(f'D = {D}   |   {n}/{n} 검증', fontsize=18,
                     fontweight='bold', pad=28, color=ink)
        k = r['counts']
        ax.text(.5, 1.018, f"코너 {k['corner']} · 변 {k['edge']} · 내부 {k['interior']}",
                transform=ax.transAxes, ha='center', fontsize=11.5, color=muted)
        ax.set(xlim=(-33, 33), ylim=(-33, 33), aspect='equal')
        ax.axis('off')
    for row, d in enumerate((3, 5)):
        box = axes[row, 0].get_position()
        fig.text(.022, (box.y0 + box.y1) / 2, f'd = {d}', ha='center', va='center',
                 rotation=90, fontsize=26, fontweight='bold', color=ink)
    fig.text(.5, .977, 'IC와 같은 자리의 직접 Escape · D = 15, 19, 23, 27, 31',
             ha='center', va='top', fontsize=29, fontweight='bold', color=ink)
    fig.text(.5, .932, '검증을 완료한 대표 배치 10개 · 모든 패널에 동일한 물리 좌표 축척 적용',
             ha='center', fontsize=16, color=muted)
    fig.legend(handles=[
        Patch(facecolor=green, edgecolor=green, alpha=.65,
              label='초록: IC + 같은 상태·같은 자리의 직접 Escape 검증'),
        Line2D([], [], color='#687a90', lw=1.2,
               label='회색선: 최종 surface-code 데이터 경계')],
        loc='upper center', bbox_to_anchor=(.5, .905), ncol=2,
        frameon=False, fontsize=14)
    footer = [
        '초록 영역은 IC의 데이터·측정 보조 큐빗입니다. 한 실행에서는 실제 통과한 승자 한 곳만 최종 D로 직접 Escape합니다.',
        '빈 공간은 불가능 판정이 아닙니다. 위치 수는 검증된 대표 구성으로, 최대 수용량이 아닙니다. N 번호는 패널별 번호입니다.',
        '크기별 탐색 범위·선택 이력이 달라, 이 개수 비교만으로 최대 용량의 증가 법칙을 주장하지 않습니다.',
        '기존 Clifford/Y 대체 회로·단일 오류 기준 및 원본 d=5의 최종 정적 k=2 유지. 실제 T 충실도·전체 회로 거리 D 인증은 별도입니다.',
    ]
    for y, line in zip((.137, .108, .079, .050), footer):
        fig.text(.5, y, line, ha='center', fontsize=12.5, color=muted)
    filename = 'ic_direct_escape_d3_d5_D15_D19_D23_D27_D31'
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{filename}.{ext}', dpi=240, facecolor='white')
    plt.close(fig)

    with (OUT / 'sites.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    record(Path(__file__))
    (OUT / 'summary.json').write_text(json.dumps(dict(
        completed=True, cases=cases, source_sha256=sources,
        all_shown_sites_IC_and_inplace_direct_Escape_verified=True,
        existing_evidence_only=True, common_axis_limits=[-33, 33],
        unrestricted_capacity_claimed=False,
        common_search_coverage_across_sizes_claimed=False,
        d5_D31_selection_history=d5_d31_history,
        rendering_font=dict(path=str(font), sha256=sha(font))), indent=2) + '\n')
    evidence = OUT / 'check_evidence'
    evidence.mkdir(exist_ok=True)
    shutil.copyfile(__file__, evidence / Path(__file__).name)
    report = [
        'Representative IC + in-place direct Escape layouts at five sizes (2026-12-10)', '',
        'Rows: d3,d5. Columns: D15,D19,D23,D27,D31. Common physical coordinate limits [-33,33].',
        'Green marks full IC data/ancilla support with both IC and its same-state in-place Escape validated.',
        'Grey outlines mark final surface DATA boundaries. Original permitted corner protrusions remain.',
        'Each panel is one jointly compatible layout, not a union of overlapping alternatives.',
        'One actual passing IC is selected uniformly as the winner and Escapes to final D in each trial.',
        'Unshaded regions are not proved impossible. Representative counts are not unrestricted maxima.',
        'All panels retain the established physical families and acceptance criteria; search coverage and',
        'selection histories differ across sizes, so these counts alone are not a controlled capacity law.', '',
        'd  D  total  corners  edges  interiors  accepted/10000  accepted_errors',
    ]
    for r in cases:
        k = r['counts']
        report.append(f"{r['d']} {r['D']} {r['N']} {k['corner']} {k['edge']} {k['interior']} "
                      f"{r['accepted']} {r['accepted_errors']}")
    report += [
        '', 'Every layout/job/circuit/trial hash and every winner branch flag was checked before plotting.',
        'The D27/D31 exact signed XYZ source manifests, accepted source jobs and copied circuits were cross-checked.',
        'Each displayed layout has 1000000 IC samples and 10000 adaptive trials in its underlying evidence.',
        'This plotting check adds no circuit experiments or samples and does not merge samples across layouts.',
        'd3 D15 observed one accepted logical error in its stochastic run. Green does not mean zero error rate.',
        'All canonical accepted single-DEM-fault misdecoding/undetected/opposite-observable collision counts are zero.',
        'The full IC prefix, winner-data preservation, noiseless 256-shot behavior, projected full DEM equality,',
        'and absence of cross-IC fault terms were required for every displayed winner.',
        'Scope: Clifford/Y proxy, specified depolarizing model p=1e-4, decoder gap>=20,',
        'ideal zero-duration loser reset, original d5 final static k2. Actual T fidelity and full circuit',
        'distance D are not certified. Zero observed errors are not proof of zero stochastic error probability.',
        'd5 D15 includes one central site, an exception to the four-site C4 orbit layout family.',
        'D27 d3 retains the validated 48-site subset of the earlier 52-site geometric proposal.',
        'Old D15/19/23 allocation includes eight unused padding sites; all previous representative full',
        'circuits fit the standard surface plus original corner hardware construction used at larger D.',
        'No state transport, smaller-L Escape followed by growth, or ideal IC repreparation is implied.',
        'All output is local; no commit or push.',
    ]
    if selection_notes:
        report += ['', *selection_notes]
    (OUT / 'REPORT_EN.txt').write_text('\n'.join(report) + '\n')
