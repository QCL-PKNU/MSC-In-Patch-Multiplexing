"""Investigation runs (plan R15 / step 4).  Generators, not acceptance tests.

Invoked one item at a time through the configured check, e.g.
  ./collab.sh check pytest --target code/src/cultiv/_construction/_inset_tip_interface_run_test.py::test_instance[d3-P1-P15]
  ...::test_witness[hybrid_right_d3_ds15]
  ...::test_candidate_witness[<label>]      (only labels whose search found a solution)
  ...::test_manifest                         (last; builds and verifies the closed inventory)

Each writes one artifact under ``code/assets/gen/lifetime_cost/phase1/``.  The
search outcome (found / exhaustive_no_solution / candidate_limit / node_limit /
fixed_set_inconsistent) is recorded as a fact; nothing here adopts a candidate
and a ``found`` result is a stabilizer-level candidate only.
"""

import time

import pytest

from cultiv import _phase1_artifacts as art
from cultiv._construction import _inset_tip_interface as tip


@pytest.mark.parametrize('label', tip.INSTANCE_LABELS)
def test_instance(label):
    t0 = time.monotonic()
    data = tip.run_instance(label)
    data['seconds'] = round(time.monotonic() - t0, 1)
    generator = f'cultiv/_construction/_inset_tip_interface_run_test.py::test_instance[{label}]'
    payload = art.envelope(artifact='tip_interface_search', inputs=tip.instance_inputs(label), data=data,
                           generator=generator)
    path = art.PHASE1_DIR / art.search_artifact_name(label)
    sha = art.write_artifact(path, payload)
    back = art.read_artifact(path)
    search = back['data']['search']
    assert search['status'] in tip.STATUSES
    inst = back['data']['instance']
    print(f"[instance] {label}: status={search['status']} reason={search.get('termination_reason')} "
          f"solutions={search.get('solutions_found')} complete={search.get('complete_evaluated')} "
          f"nodes={search.get('nodes_visited')} d1={search.get('rejected_d1')} k={search.get('rejected_k')} "
          f"logical={search.get('rejected_logical')} pruned={search.get('pruned_anticommute')} "
          f"|M|={inst['counts']['M']} |S|={inst['counts']['S']} |D_univ|={inst['counts']['D_univ']} "
          f"fixed_pairs={len(inst['fixed_anticommuting_pairs'])} "
          f"opdef={inst['operator_def_collisions']['anticommuting_pairs']}/{inst['operator_def_collisions']['role_conflicts']} "
          f"seconds={data['seconds']} sha256={sha} generation_id={back['generation_id']}")


@pytest.mark.parametrize('code', list(tip.WITNESS_CODES))
def test_witness(code):
    t0 = time.monotonic()
    data = tip.run_witness(code)
    data['seconds'] = round(time.monotonic() - t0, 1)
    generator = f'cultiv/_construction/_inset_tip_interface_run_test.py::test_witness[{code}]'
    payload = art.envelope(artifact='witness', inputs=tip.witness_inputs(code), data=data, generator=generator)
    path = art.PHASE1_DIR / art.witness_artifact_name(code)
    sha = art.write_artifact(path, payload)
    back = art.read_artifact(path)
    for b in ('X', 'Z'):
        row = back['data']['witness'][b]
        assert row['status'] in ('found_verified', 'unknown_within_limits', 'error')
        print(f"[witness] {code} {b}: status={row['status']} weight={row.get('weight')} "
              f"locations={row.get('reported_locations')} message={row.get('message')}")
    print(f'[witness] {code}: seconds={data["seconds"]} sha256={sha} generation_id={back["generation_id"]}')


@pytest.mark.parametrize('label', tip.INSTANCE_LABELS)
def test_candidate_witness(label):
    search_path = art.PHASE1_DIR / art.search_artifact_name(label)
    if not search_path.exists():
        pytest.skip(f'search artifact for {label} not generated yet')
    search_payload = art.read_artifact(search_path)
    n = search_payload['data']['search'].get('solutions_found', 0)
    if n == 0:
        pytest.skip(f'{label}: no stabilizer-level solution recorded (not_applicable(no_solution))')
    t0 = time.monotonic()
    data = tip.candidate_witness_from_search(label, search_payload, 0)
    data['seconds'] = round(time.monotonic() - t0, 1)
    generator = f'cultiv/_construction/_inset_tip_interface_run_test.py::test_candidate_witness[{label}]'
    payload = art.envelope(artifact='witness_candidate', inputs=tip.candidate_witness_inputs(label), data=data,
                           generator=generator)
    path = art.PHASE1_DIR / art.candidate_witness_name(label)
    sha = art.write_artifact(path, payload)
    back = art.read_artifact(path)
    for b in ('X', 'Z'):
        row = back['data']['witness'][b]
        print(f"[candidate-witness] {label} {b}: status={row['status']} weight={row.get('weight')} "
              f"message={row.get('message')}")
    print(f'[candidate-witness] {label}: recheck_problems={data["solution_recheck_problems"]} '
          f'seconds={data["seconds"]} sha256={sha} generation_id={back["generation_id"]}')


def test_manifest():
    manifest = art.build_manifest(generator='cultiv/_construction/_inset_tip_interface_run_test.py::test_manifest')
    report = art.verify()
    for p in report.problems:
        print(f'[manifest] problem: {p}')
    print(f"[manifest] generation_id={manifest['generation_id']} entries={len(manifest['entries'])} "
          f"not_applicable={manifest['not_applicable']} ok={report.ok}")
    assert report.ok, report.problems
