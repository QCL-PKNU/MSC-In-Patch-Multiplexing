"""Snapshot bootstrap hook (generated): installs the hash-verifying finder when OUTER_SNAPSHOT_DIR is set."""
import os as _os
_d = _os.environ.get('OUTER_SNAPSHOT_DIR')
if _d:
    import importlib.util as _u
    import sys as _sys
    _p = _os.path.join(_d, 'src', 'cultiv', '_outer', '_snapshot_bootstrap.py')
    _spec = _u.spec_from_file_location('_outer_snapshot_boot', _p)
    _m = _u.module_from_spec(_spec)
    _sys.modules['_outer_snapshot_boot'] = _m
    _spec.loader.exec_module(_m)
    _m.install(_d)
