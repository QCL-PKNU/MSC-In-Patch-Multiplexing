"""D4 ideal-interface certificate using the unchanged instrument contract."""

import hashlib
import json

from cultiv._construction import _common_interface as ci
from cultiv._construction import _pheno_window as pwin
from cultiv._construction import _surface_finish_interface as sfi
from cultiv._outer import _four_geometry as fg
from cultiv._outer import _four_interface as fi
from cultiv._outer import _four_d4_p2 as d4p2


def certify_ideal_instrument(built):
    dom, code = built['dom'], built['code']
    result = fi.instrument_case(dom['pw'], dom['nw'], code, dom['side'],
                                window=False, ba=dom['ba'], relabel=dom['relabel'], strip_keys=built['strip'])
    fwd = fi._FWD[dom['side']]
    pt, nt, mt = (fi.transform_code(c, fwd, c.name) for c in (dom['pw'], dom['nw'], code))
    strip = tuple(sorted(fi._map_q(q, fwd) for q in built['strip']))
    spec = sfi.interface_program(fg.measured_code(pt), nt, fg.measured_code(mt), strip,
                                 merge_rounds=fi.MERGE_ROUNDS, r_end=fi.R_END, p_prep=pt)
    window = sfi.build_interface_window(spec, noise=pwin.NOISE_P)
    distance = d4p2.window_distances(window, required=fi.REQUIRED)
    result.update(window=distance, window_all_pass=distance['all_pass'],
                  code_sha256=hashlib.sha256(json.dumps(ci.code_json(code), sort_keys=True).encode()).hexdigest(),
                  physical_acceptance=False,
                  scope='unchanged ideal target/split/original-frame contract plus exact P2; physical production separate')
    return result
