#!/usr/bin/env python3
"""Lifetime-cost data CLI (plan R8).  Layout ``paper`` only in this phase.

    cd code
    .venv/bin/python run_lifetime_cost.py run --layout paper --dcolor 3 --mode multiplex \
        --shots 1024 --out assets/gen/lifetime_cost/paper/d3_multiplex
    .venv/bin/python run_lifetime_cost.py analyze --layout paper --in assets/gen/lifetime_cost/paper/d3_multiplex
    .venv/bin/python run_lifetime_cost.py geometry        # prints the stored Phase-I footprint table
    .venv/bin/python run_lifetime_cost.py tip-interface   # prints the stored Phase-I search statuses

``run`` never overwrites: an existing directory is resumed only if its manifest
matches the requested configuration (see ``cultiv._lifetime_store``).  No
figure is produced and ``run_experiment.py`` is not imported.  Validation of
this project runs only through ``./collab.sh check``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _build_sampler(args, sampler_factory=None):
    from cultiv._decoding._lifetime_sampler import LifetimeCostSampler
    if sampler_factory is not None:
        return sampler_factory(args)
    return LifetimeCostSampler(dcolor=args.dcolor, dsurface=15, basis='Y', r_growing=args.dcolor, r_end=args.r_end,
                               inject_style='unitary', noise_strength=args.noise, layout=args.layout)


def _print_summary(summary: dict) -> None:
    print(f"mode={summary['mode']} layout={summary['layout']} dcolor={summary['dcolor']} shots={summary['shots']} "
          f"ic_pass={summary['ic_pass_attempts']} decoder_ran={summary['decoder_ran']} "
          f"layers={summary['n_layers']} (ic {summary['n_ic_layers']}) bytes/shot={summary['bytes_per_shot']}")
    print('threshold_dB  kept  errors  qubit_rounds_per_kept(original)  (full_rounds)  attempts_per_kept')
    for thr, row in summary['by_threshold'].items():
        o = row['original_last_two_layers']
        f = row['full_rounds']
        fmt = lambda v: 'None' if v is None else f'{v:.1f}'
        print(f"{thr:>12}  {row['kept']:>4}  {row['errors']:>6}  {fmt(o['qubit_rounds_per_kept']):>31}  "
              f"{fmt(f['qubit_rounds_per_kept']):>13}  {fmt(o['attempts_per_kept']):>17}")
    print('representative threshold: undecided (user decision before the real experiment)')


def cmd_run(args, sampler_factory=None) -> int:
    from cultiv._lifetime_store import RunConfig, run
    config = RunConfig(dcolor=args.dcolor, mode=args.mode, shots=args.shots, base_seed=args.seed, layout=args.layout,
                       batch_size=args.batch_size, shots_per_file=args.shots_per_file, r_end=args.r_end,
                       noise_strength=args.noise)
    sampler = _build_sampler(args, sampler_factory)
    out = Path(args.out)
    summary = run(sampler, config, out, resume=not args.no_resume,
                  progress_callback=lambda i, n: print(f'part {i + 1}/{n} written', flush=True))
    _print_summary(summary)
    print(f'wrote {out / "summary.json"}')
    return 0


def cmd_analyze(args) -> int:
    from cultiv._lifetime_store import analyze
    thresholds = None if args.thresholds is None else [int(t) for t in args.thresholds.split(',')]
    summary = analyze(Path(args.input), thresholds)
    if summary['layout'] != args.layout:
        raise SystemExit(f'stored layout {summary["layout"]!r} differs from --layout {args.layout!r}')
    _print_summary(summary)
    if args.json:
        print(json.dumps(summary, indent=1, sort_keys=True, default=str))
    return 0


def cmd_geometry(args) -> int:
    from cultiv import _phase1_artifacts as art
    path = Path(args.artifact) if args.artifact else art.PHASE1_DIR / art.GEOMETRY_ARTIFACT
    payload = art.read_artifact(path)
    print(f"artifact={payload['artifact']} status={payload['status']} generation_id={payload['generation_id']}")
    for d, sec in sorted(payload['data']['dcolor'].items()):
        print(f'dcolor {d}: IC sites {sec["ic"]["active"]} edges {sec["ic"]["edges"]}; P1 feasible={sec["placement_P1"]["feasible"]}')
        print('  layout            corner1  union  out449  out481  outHull  +sites  +edges')
        for cfg in sec['configurations']:
            if cfg['all_corners_compile']:
                print(f"  {cfg['layout']:<17} {cfg['corner1']:<7} {cfg['union_sites']:>5}  {cfg['union_outside_standard449']:>5}  "
                      f"{cfg['union_outside_481_envelope']:>5}  {cfg['union_outside_standard_hull']:>6}  "
                      f"{cfg['added_sites_vs_paper_mirror']:>6}  {cfg['added_edges_vs_paper_mirror']:>6}")
            else:
                print(f"  {cfg['layout']:<17} {cfg['corner1']:<7} (did not compile)")
        print('  sweep (P1):', [(s['dsurface'], 'ok' if s['feasible'] else f"overlap {s['pair_reserved_overlap_total']}")
                               for s in sec['sweep_P1']])
    return 0


def cmd_tip_interface(args) -> int:
    from cultiv import _phase1_artifacts as art
    directory = Path(args.directory) if args.directory else art.PHASE1_DIR
    for label in art.INSTANCE_LABELS:
        path = directory / art.search_artifact_name(label)
        if not path.exists():
            print(f'{label}: artifact missing')
            continue
        payload = art.read_artifact(path)
        s = payload['data']['search']
        inst = payload['data']['instance']
        print(f"{label}: status={s['status']} reason={s.get('termination_reason')} solutions={s.get('solutions_found')} "
              f"complete={s.get('complete_evaluated')} nodes={s.get('nodes_visited')} "
              f"d1/k/logical={s.get('rejected_d1')}/{s.get('rejected_k')}/{s.get('rejected_logical')} "
              f"|M|={inst['counts']['M']} |S|={inst['counts']['S']} fixed_pairs={len(inst['fixed_anticommuting_pairs'])} "
              f"operator_def={inst['operator_def_collisions']['anticommuting_pairs']}/{inst['operator_def_collisions']['role_conflicts']}")
    for code in art.WITNESS_CODES:
        path = directory / art.witness_artifact_name(code)
        if path.exists():
            w = art.read_artifact(path)['data']['witness']
            print(f"witness {code}: X={w['X']['status']}({w['X'].get('weight')}) Z={w['Z']['status']}({w['Z'].get('weight')})")
    print('status: original_inward_d15_objective=INCOMPLETE, inset15_production=not_started')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='generate (or resume) a lifetime record run')
    r.add_argument('--layout', required=True, choices=['paper'])
    r.add_argument('--dcolor', type=int, required=True, choices=[3, 5])
    r.add_argument('--mode', required=True, choices=['single', 'multiplex'])
    r.add_argument('--shots', type=int, required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--batch-size', type=int, default=256)
    r.add_argument('--shots-per-file', type=int, default=256 * 8)
    r.add_argument('--r-end', type=int, default=5)
    r.add_argument('--noise', type=float, default=1e-3)
    r.add_argument('--no-resume', action='store_true')
    a = sub.add_parser('analyze', help='raw-only re-aggregation of a run directory')
    a.add_argument('--layout', required=True, choices=['paper'])
    a.add_argument('--in', dest='input', required=True)
    a.add_argument('--thresholds', default=None, help='comma separated gap thresholds (dB)')
    a.add_argument('--json', action='store_true')
    g = sub.add_parser('geometry', help='print the stored Phase-I footprint table')
    g.add_argument('--artifact', default=None)
    t = sub.add_parser('tip-interface', help='print the stored Phase-I interface search statuses')
    t.add_argument('--directory', default=None)
    return p


def main(argv=None, *, sampler_factory=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'run':
        return cmd_run(args, sampler_factory)
    if args.command == 'analyze':
        return cmd_analyze(args)
    if args.command == 'geometry':
        return cmd_geometry(args)
    if args.command == 'tip-interface':
        return cmd_tip_interface(args)
    raise SystemExit(2)


if __name__ == '__main__':
    sys.exit(main())
