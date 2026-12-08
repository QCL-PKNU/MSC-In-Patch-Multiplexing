"""Share physical-X eligibility using explicit Boolean definitions.

Each fresh variable is equivalent to the original eligibility expression.
This changes only expression sharing, never physical choices or final judges.
"""
import json
from pathlib import Path
from cultiv._outer._four_three_ancilla_relaxed import RelaxedThreeModel


class SharedRelaxedThreeModel(RelaxedThreeModel):
    def __init__(self, dom, *, backend='finite_domain'):
        super().__init__(dom,backend=backend)
        b=self.boolean
        self.x_eligibility=self.xselected
        self.xselected=[b.z3.Bool(f'shared_eligible_x{i}',b.context) for i in range(len(self.x_eligibility))]
        b.solver.add(*[var == expression for var,expression in zip(self.xselected,self.x_eligibility)])

    def solve(self, **kwargs):
        result=super().solve(**kwargs)
        result['shared_X_eligibility']={'definitions':len(self.xselected),
            'definition':'fresh Boolean iff original physical-X eligibility',
            'final_acceptance_unchanged':True}
        if kwargs.get('checkpoint'):
            path=Path(kwargs['checkpoint']);tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
        return result
