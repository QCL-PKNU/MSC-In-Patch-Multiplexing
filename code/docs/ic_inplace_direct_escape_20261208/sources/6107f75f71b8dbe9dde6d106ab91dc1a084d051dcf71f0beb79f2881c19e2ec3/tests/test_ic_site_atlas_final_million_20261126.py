"""Freeze a maximum audited layout and preserve all earlier raw experiments."""
import json
from pathlib import Path
import pytest
import ic_site_atlas_20261126 as atlas
import test_ic_site_atlas_million_20261126 as runs

OUT=atlas.ROOT/'code/docs/ic_site_atlas_final_million_20261126'

def compatible(folder, packing):
    rp=folder/'result.json'
    if not rp.exists():return False
    result=json.loads(rp.read_text())
    manifest=json.loads((folder/'manifest.json').read_text())
    if not result.get('completed') or result['shots']!=1_000_000:return False
    if result['parallel_ICs']!=packing['packing']['lower']:return False
    valid={s['index']:s for s in packing['sites'] if s['status']=='validated'}
    for s in manifest['layout']:
        if s['index'] not in valid:return False
        assert all(valid[s['index']][k]==v for k,v in s.items())
    for name,digest in {**manifest['evidence_sha256'],**manifest['source_sha256']}.items():
        assert runs.sha(atlas.ROOT/name)==digest
    return True

@pytest.mark.parametrize('d,D',[(d,D) for d in (3,5) for D in (15,19,23)],
                         ids=[f'd{d}_D{D}' for d in (3,5) for D in (15,19,23)])
def test_final_million(d,D):
    case=atlas.OUT/f'd{d}_D{D}'
    refinement=json.loads((case/'refinement_summary.json').read_text())
    assert refinement['completed']
    status=json.loads((case/'refinement_status.json').read_text())
    assert status['completed']==status['total']==refinement['total']
    packing=json.loads((case/'atlas_packing.json').read_text())
    assert packing['all_representatives_completed'] and packing['packing']['optimal']
    actual_valid={int(p.stem) for p in (case/'jobs').glob('*.json') if json.loads(p.read_text())['passed']}
    assert actual_valid=={s['job'] for s in packing['sites'] if s['status']=='validated'}
    if d==3 and D in (19,23):
        promotion=atlas.OUT/'native_followup'/f'promoted_d{d}_D{D}.json'
        assert json.loads(promotion.read_text())['completed']
    version=OUT/f"N{packing['packing']['lower']}"
    candidates=[atlas.ROOT/'code/docs/ic_site_atlas_million_20261126'/case.name,OUT/case.name,version/case.name]
    chosen=next((p for p in candidates if compatible(p,packing)),None)
    if chosen is None:
        runs.OUT=version
        runs.test_million(d,D)
        chosen=version/case.name
        assert compatible(chosen,packing)
    atlas.write(case/'selected_experiment.json',dict(
        experiment=str(chosen.relative_to(atlas.ROOT)),
        manifest_sha256=runs.sha(chosen/'manifest.json'),
        result_sha256=runs.sha(chosen/'result.json'),
        final_packing_sha256=runs.sha(case/'atlas_packing.json'),
        scope='Maximum cardinality over the final audited site set; no unrestricted maximum claim.',
        wrapper_sha256=runs.sha(Path(__file__))))
