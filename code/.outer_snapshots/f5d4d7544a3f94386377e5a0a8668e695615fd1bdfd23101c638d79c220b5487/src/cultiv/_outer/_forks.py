"""Registered forks of draft functions (R0 / R3).

A draft defect is fixed only by a fork registered here: ``{name: {'original_file', 'original_function',
'original_sha256', 'reason', 'audit_item'}}``.  ``original_sha256`` is the digest of the draft file the fork
copies from; ``_freeze.fork_problems`` requires it to equal the current (byte-frozen) draft file.  The call
graph check of ``_audit`` requires that no outer module calls a defective original.
"""

FORKS: dict[str, dict[str, str]] = {}
