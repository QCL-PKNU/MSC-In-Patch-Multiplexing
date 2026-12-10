"""Audit all additional search witnesses; rejected witnesses remain recorded."""
import json
import hashlib
import os
from pathlib import Path
from test_ic_distance_graft_audit_20261126 import audit_candidate

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'code/docs/ic_distance_comparison_20261126'


def test_additional_candidate_audits():
    recipes=json.loads((OUT/'d5_extended_graft_search.json').read_text())
    assert recipes
    rows=[]
    for i,recipe in enumerate(recipes):
        row=dict(recipe_index=i,origin_xy=recipe['origin_xy'],audited=False,passed=False)
        if recipe.get('eligible_for_circuit_audit'):
            row['audited']=True
            try:
                digest=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
                cached=OUT/f'd5_extended_{i}_D15_audit.json'
                result=json.loads(cached.read_text()) if cached.exists() else {}
                if result.get('recipe_sha256')!=digest:
                    result=audit_candidate(recipe,15,f'd5_extended_{i}')
                    result['recipe_sha256']=digest
                    cached.write_text(json.dumps(result,indent=2)+'\n')
                row['passed']=result['physical_and_single_fault_gates_passed']
            except Exception as ex:
                row['rejection']=repr(ex)
        rows.append(row)
        text=json.dumps(rows,indent=2)+'\n'
        (OUT/'d5_extended_audit_summary.json').write_text(text)
        (Path(os.environ['COLLAB_METRICS_FILE']).parent/'d5_extended_audit_summary.json').write_text(text)

