"""Outer logical-patch connection of the open IC output (plan "outer", R0-R12).

New namespace, separate from the unaccepted historical outer draft (``*surface_finish*``, 39 files, read-only
imports only) and from the reviewed internal IC milestone (byte-frozen).  Paths:

* code      ``code/src/cultiv/_outer/``          (no file name contains ``surface_finish``)
* artifacts ``code/assets/gen/lifetime_cost/outer/``
* locks     ``code/.outer_locks/``
* docs      ``code/docs/outer/``

Nothing here is an accepted physical result by itself: every status line is derived by ``_artifacts.status``
and ``full_goal_complete`` is true only when every R12 condition holds for an adopted bundle.
"""

from pathlib import Path

CODE_ROOT = Path(__file__).parents[3]
# inside an execution snapshot (``_snapshot``) ``assets`` is a link to the worktree's code root: the repository
# (git, preservation set) is the worktree's, the executed sources are the snapshot's (CODE_ROOT / 'src')
REPO_ROOT = (CODE_ROOT / 'assets').resolve().parent.parent
ARTIFACT_DIR = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'outer'
LOCK_DIR = CODE_ROOT / '.outer_locks'
DOC_DIR = CODE_ROOT / 'docs' / 'outer'
BASELINE_COMMIT = 'c90e179a5914ffbda06c7f1193e75398cfcf35cd'
DCOLORS = (3, 5)
CORNERS = (0, 1, 2, 3)
CELLS = tuple((d, c) for d in DCOLORS for c in CORNERS)
