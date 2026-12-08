"""Restricted local repair around a separately validated physical template.

Template agreement is a search ordering device, never a target isometry or
acceptance proof. Every selected target check stays in its own domain. Native
unchanged X checks remain free, including checks introduced by a different IC.
Only universal/target-bound necessary cuts survive a widened repair budget.
"""

from cultiv._outer import _four_seam as fs


def row_key(tile, centres):
    return tile.pauli, tuple(sorted(centres))


def template_preferences(model, built):
    old = built['dom']
    zkeys = {row_key(old['zc'][j], old['centres_of'][j]) for j in built['selected']}
    xkeys = {row_key(r['tile'], r['centres']) for r in built['xrows']}
    preferences, found_z, found_x = [], set(), set()
    for j, tile in enumerate(model.dom['zc']):
        key = row_key(tile, model.dom['centres_of'][j])
        preferences.append((model.boolean.selected[j], key in zkeys))
        if key in zkeys:
            found_z.add(key)
    for var, row in zip(model.xselected, model.xrows):
        if row['kind'] == 'unchanged':
            continue
        key = row_key(row['tile'], row['centres'])
        preferences.append((var, key in xkeys))
        if key in xkeys:
            found_x.add(key)
    return preferences, {
        'preferred_selected_Z': len(found_z), 'preferred_selected_X': len(found_x),
        'unavailable_template_Z': len(zkeys-found_z), 'unavailable_template_X': len(xkeys-found_x),
        'preference_count': len(preferences), 'target_domain_digest': fs.domain_digest(model.dom),
        'scope': 'restricted heuristic; no source-to-target input or distance equivalence assumed',
        'physical_acceptance': False}


def change_bound(boolean, preferences, maximum):
    if type(maximum) is not int or maximum < 0:
        raise ValueError('nonnegative integer repair budget required')
    z3 = boolean.z3
    literals = [z3.Not(var) if preferred else var for var, preferred in preferences]
    return (z3.PbLe([(v, 1) for v in literals], maximum)
            if literals else z3.BoolVal(True, boolean.context))


def limit_changes(boolean, preferences, maximum):
    boolean.solver.add(change_bound(boolean, preferences, maximum))


class BudgetSolver:
    """Change only a solve assumption; retain all globally necessary cuts.

    Every former budget guard is explicitly false during the new check. A
    restrictive prior UNSAT therefore cannot contaminate a widened search.
    The unchanged BooleanModel still checks every incumbent independently.
    """

    def __init__(self, boolean):
        self.base = boolean.solver
        self.z3, self.context = boolean.z3, boolean.context
        self.guards = []

    def activate(self, expression):
        guard = self.z3.Bool(f'local_repair_budget_{len(self.guards)}', self.context)
        self.base.add(self.z3.Implies(guard, expression))
        self.guards.append(guard)

    def check(self, *assumptions):
        active = ([self.z3.Not(g) for g in self.guards[:-1]] + self.guards[-1:])
        return self.base.check(*active, *assumptions)

    def __getattr__(self, name):
        return getattr(self.base, name)
