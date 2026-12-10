import ast
import inspect

import pytest
import stim

from cultiv._construction import _surface_finish_circuit as sfc
from cultiv._outer import _four_seam as fs, _four_d4_post as post, _four_d4_retry as retry
from cultiv._outer._four_d4_retry_guard import certify_restart


def test_retry_changes_only_guard_and_certificate():
    def normalize(function):
        tree = ast.parse(inspect.getsource(function))
        body = tree.body[0].body
        if function is post._run:
            body[:] = [n for n in body if not (isinstance(n, ast.If) and ast.unparse(n.test) == 'k')]
        else:
            body[:] = [n for n in body if not (
                isinstance(n, ast.ImportFrom) and n.module == 'cultiv._outer._four_d4_retry_guard'
                or isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in ('restart', "out['restart_certificate']")
                or isinstance(n, ast.If) and ast.unparse(n.test) == "not restart['ok']")]
        return ast.dump(tree)
    assert normalize(post._run) == normalize(retry._run)


def test_public_post_entry_routes_retry_and_preserves_k0(monkeypatch):
    calls = []
    def verified_path(*args, **kwargs):
        calls.append((args, kwargs))
        return {'path': 'complete_retry_guard'}
    monkeypatch.setattr(retry, 'actual_instance', verified_path)
    monkeypatch.setattr(post, '_run', lambda *args, **kwargs: {'path': 'preserved_k0'})
    assert post.actual_instance(3, 0, 'W', k=1, flow=True) == {'path': 'complete_retry_guard'}
    assert calls == [((3, 0, 'W'), {'k': 1, 'flow': True})]
    assert post.actual_instance(3, 0, 'W', k=0)['path'] == 'preserved_k0'
    assert post.actual_instance(3, 0, 'W')['path'] == 'preserved_k0'
    assert len(calls) == 1


def fixture():
    stream = sfc.parse_instructions(stim.Circuit('DEPOLARIZE1(0.1) 0 2\nR 0\nTICK\nM 0\nTICK'))
    fx = {'stream': stream, 'n_ic_layers': 2, 'n_layers': 2}
    sch = fs.production_schedule(fx, {}, {}, 1, side_qubits={'N': {1}})
    return sch, fx


def test_guard_accepts_local_noise_erasure_without_changing_stream():
    sch, fx = fixture()
    before = str(sch['prod'].circuit(noiseless=False))
    result = certify_restart(sch, fx, retained_outputs={0}, neighbour_data={1})
    assert result['ok'], result
    assert result['failed_records'] == 1 and result['local_noise_before_reset'] == 2
    assert result['unretained_noise_only_qubits'] == 1
    assert before == str(sch['prod'].circuit(noiseless=False))


@pytest.mark.parametrize('fault', ['failed_block', 'failed_record', 'future_record', 'retained_noise',
                                  'missing_reset', 'correlated_noise', 'neighbour_reset', 'prefix_coupling'])
def test_guard_rejects_invalid_retry(fault):
    sch, fx = fixture()
    prod = sch['prod']
    retained = {0}
    if fault == 'failed_block':
        prod.stream.blocks[0][1].name = 'X'
    elif fault == 'failed_record':
        prod.add_layers([[fs.sfc_op('CX', [('rec', 0), 0])]], 'fault')
    elif fault == 'future_record':
        prod.add_layers([[fs.sfc_op('DETECTOR', [('rec', prod.stream.n_meas)])]], 'fault')
    elif fault == 'retained_noise':
        retained.add(2)
    elif fault == 'missing_reset':
        prod.stream.blocks[2][1].name = 'X'
    elif fault == 'correlated_noise':
        prod.stream.blocks[2].insert(0, sfc.parse_instructions(stim.Circuit('DEPOLARIZE2(0.1) 0 2')).blocks[0][0])
    elif fault == 'neighbour_reset':
        prod.add_layers([[fs.sfc_op('R', [1])]], 'fault')
    elif fault == 'prefix_coupling':
        prod.stream.blocks[0].append(fs.sfc_op('CX', [0, 1]))
    assert not certify_restart(sch, fx, retained_outputs=retained, neighbour_data={1})['ok']
