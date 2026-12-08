"""Generator of the internal IC layout artifacts (plan-19 I10; part of the source fingerprint).

``./collab.sh check pytest --target code/src/cultiv/_ic_internal_packing_run_test.py`` writes
``code/assets/gen/lifetime_cost/ic_internal/ic_internal_layout_d{3,5}.{json,svg}`` from the current sources;
``_ic_internal_packing_test.py`` re-derives and verifies them.
"""

from cultiv import _ic_internal_packing as ip


def test_generate():
    for d in (3, 5):
        names = ip.write_artifacts(ip.evaluate_default(d))
        assert all((ip.ARTIFACT_DIR / n).exists() for n in names)
