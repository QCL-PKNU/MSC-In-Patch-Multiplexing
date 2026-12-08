import json
import os
import hashlib
from pathlib import Path
import pytest

from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer import _four_d4_candidate as candidate
from cultiv._outer import _four_d4_interface as interface


def test_c0w_declared_ideal_instrument_and_p2(tmp_path):
    source = Path(__file__).resolve().parents[3] / 'docs/outer/d4_d3c0W_g3o0kB_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=0, side='W', cand='g3o0kB')
    result = interface.certify_ideal_instrument(built)
    assert result['window']['window_sha256'] == '279838f1fc35587591b6a63b81b6de8997498ead4975f234c547d1bbcfccb04f'
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder / 'd4_c0W_ideal_instrument_and_P2.json').write_text(json.dumps(result, indent=2)+'\n')
    _metrics.record('four_d4_ideal_instrument_mismatch_count', 'd4_c0W_ideal_instrument_and_P2',
                    [] if result['ok'] and result['window_all_pass'] else ['ideal target/split/P2 contract failed'], result)


@pytest.mark.parametrize('c,side,cand', [(1, 'N', 'g3o0kA'), (2, 'N', 'g3o0kB'), (3, 'S', 'g3o0kA')])
def test_other_declared_ideal_instrument_and_p2(tmp_path, c, side, cand):
    source = Path(__file__).resolve().parents[3] / f'docs/outer/d4_d3c{c}{side}_{cand}_distance_candidate_20261118.json'
    built = candidate.rebuild(source, d=3, c=c, side=side, cand=cand)
    result = interface.certify_ideal_instrument(built)
    origin = REPO_ROOT / '.collab/checks/20261118-113838-411257/pytest-outer-diagnostic' / f'd3c{c}{side}_{cand}'
    assert result['window']['window_sha256'] == hashlib.sha256((origin / 'd4_window_ideal.stim').read_bytes()).hexdigest()
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    name = f'd4_c{c}{side}_ideal_instrument_and_P2'
    (folder / (name+'.json')).write_text(json.dumps(result, indent=2)+'\n')
    _metrics.record('four_d4_ideal_instrument_mismatch_count', name,
                    [] if result['ok'] and result['window_all_pass'] else ['ideal target/split/P2 contract failed'], result)
