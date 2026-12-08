"""Read actual adopted round lengths before proposing any new cadence."""

import hashlib
import json
import os
from pathlib import Path

from cultiv._outer import _four_seam as fs, _four_interface as fi


def test_adopted_p_round_lengths(tmp_path):
    rows = []
    for c in range(4):
        gp = fs._cached_patch(3, c)
        wrapper, rc = fs.adopted_gpad_round(3, c, gp)
        layers = fs._circuit_ops(rc['circuit'], {q: q for q in rc['i2k']})
        rows.append({'d': 3, 'c': c, 'P_round_layers': len(layers),
                     'P_round_records': rc['circuit'].num_measurements,
                     'round_digest': wrapper['digest'],
                     'circuit_sha256': hashlib.sha256(str(rc['circuit']).encode()).hexdigest(),
                     'fits_approved_12_layer_stage': len(layers) == 12})
    assert rows[0]['P_round_layers'] == 12
    out = {'scope': 'adopted round length diagnostic; no schedule or physical design change',
           'N_round_layers': fs.PERIOD, 'required_post_rounds_each': fi.R_END,
           'rows': rows, 'physical_acceptance': False}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent if os.environ.get('COLLAB_METRICS_FILE') else tmp_path
    (folder/'d4_actual_p_round_lengths.json').write_text(json.dumps(out, indent=2)+'\n')
