"""Restricted repair near actual short-error sites; unchanged final judges."""
import json
from pathlib import Path
from cultiv._outer import REPO_ROOT
from cultiv._outer._four_three_ancilla_relaxed import RelaxedThreeModel
from cultiv._outer._four_three_ancilla_search_test import run_joint_repair


class LocalRepairModel(RelaxedThreeModel):
    def __init__(self, dom, **kwargs):
        super().__init__(dom,**kwargs)
        path = REPO_ROOT/'.collab/checks/20261119-001349-864970/pytest-outer-diagnostic/d5_three_ancilla_incumbents.json'
        roots = [r for r in json.loads(path.read_text())['trials']
                 if r.get('fixed_verification',{}).get('status') == 'rejected_distance']
        selected = set(roots[0]['selected'])
        sites = {tuple(q) for r in roots for error in r['fixed_verification']['distance_rejected'] for q in error['support']}
        mutable = []
        for j,tile in enumerate(dom['zc']):
            support = set(tile.support) | set(dom['centres_of'][j])
            near = any(max(abs(q[0]-p[0]),abs(q[1]-p[1])) <= 2 for q in support for p in sites)
            if near:
                mutable.append(j)
            else:
                self.boolean.solver.add(self.boolean.selected[j] == (j in selected))
        self.repair_scope = {'radius':2,'metric':'Chebyshev','fault_sites':sorted(sites),
                             'mutable_Z_rows':mutable,'fixed_Z_rows':len(dom['zc'])-len(mutable),
                             'restricted_search_only':True,'impossibility_not_claimed':True}

    def solve(self, **kwargs):
        result = super().solve(**kwargs)
        result['local_repair_scope'] = self.repair_scope
        if kwargs.get('checkpoint'):
            path = Path(kwargs['checkpoint']); tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,indent=2)+'\n'); tmp.replace(path)
        return result


def test_repair_near_verified_d5_short_errors():
    run_joint_repair(
        resume_path=REPO_ROOT/'.collab/checks/20261119-012317-049043/pytest-outer-diagnostic/three_joint_repair_budget32.json',
        budgets=(16,32),iterations=8,timeout_seconds=180,model_type=LocalRepairModel)
