"""Rebuilt finite-domain X/Z diagnosis with explicit three-centre Z evidence."""
import json
from pathlib import Path
from cultiv._outer._four_three_ancilla_shared import SharedRelaxedThreeModel
from cultiv._outer import _four_three_ancilla_z as zdomain


class ThreeZModel(SharedRelaxedThreeModel):
    def __init__(self, dom, *, backend='finite_domain'):
        zdomain.validate_domain(dom)
        super().__init__(dom,backend=backend)

    def seed_constraints(self, *args, **kwargs):
        raise ValueError('Z extension requires regenerated semantic conditions, not legacy seed indices')

    def solve(self, **kwargs):
        zdomain.validate_domain(self.dom)
        result = super().solve(**kwargs)
        result['three_Z_domain'] = {
            'manifest_digest':self.dom['three_z_manifest_digest'],
            'original_Z_rows':self.dom['three_z_start'],
            'additional_Z_rows':len(self.dom['three_z_primitives']),
            'source_sha256':zdomain.SOURCE_SHA256,
            'declared_primitives':[{'path':p.path,'supports':p.supports} for p in self.dom['three_z_primitives']],
            'adoption_authorized':False}
        if result.get('selected') is not None:
            result['three_Z_selected_instruments'] = zdomain.validate_selected(
                self.dom,result['selected'],circuits=True)
        if kwargs.get('checkpoint'):
            path=Path(kwargs['checkpoint']);tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
        return result
