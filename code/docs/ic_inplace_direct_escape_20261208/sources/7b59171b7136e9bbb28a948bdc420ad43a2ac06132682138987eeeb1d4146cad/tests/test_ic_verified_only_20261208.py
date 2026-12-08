"""Render the existing IC-only evidence without changing any frozen layout."""
import json
import test_ic_only_layout_review_20261207 as review


def test_render_current_verified_ic():
    previous_out=review.OUT
    review.OUT=review.DOCS/'ic_verified_only_20261208'
    try:
        # Reconcile circuit hashes, saved million-shot evidence, disjoint
        # footprints, geometry and counts before rendering the six panels.
        review.test_ic_only_layout_review()
        manifest=review.read(review.OUT/'manifest.json')
        contract=review.read(review.DOCS/'ic_inplace_direct_escape_20261208/contract.json')
        for case in manifest['cases']:
            layout,_=review.source_paths(case['d'],case['D'])
            frozen=contract['layouts'][f"d{case['d']}_D{case['D']}"]
            assert review.sha(layout)==frozen['sha256']
        manifest['reconciled_with_current_fixed_layout_contract']=True
        manifest['escape_validation_claimed']=False
        (review.OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    finally:
        review.OUT=previous_out
