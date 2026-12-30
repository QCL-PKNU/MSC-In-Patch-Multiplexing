# Supported reproduction environment

The current release is tested with CPython 3.12 on Linux x86_64. Install the root `requirements-lock.txt`, then install this checkout with `pip install --no-deps -e .`. The editable installation retains access to the versioned `reproduction/` inputs; a standalone wheel without these source assets is not the supported workflow.

See README.md for exact commands and publication/REPRODUCING.md for scientific scope. `./collab.sh check publication` executes the release regression suite. Large fixed-N sampling is never started by installation or tests.

The old environment notes and unresolved exploratory checks remain at the previous public commit recorded in publication/REPRODUCING.md. They are not prerequisites of the maintained release.
