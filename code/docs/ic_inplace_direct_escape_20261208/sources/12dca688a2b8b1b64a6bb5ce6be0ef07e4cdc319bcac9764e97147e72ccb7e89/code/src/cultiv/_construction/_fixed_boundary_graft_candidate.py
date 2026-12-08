"""Diagnostic candidate: move the local graft while fixing outer boundaries.

This is a candidate generator, not an accepted escape implementation. Its
algebraic checks must pass before a measurement circuit can be constructed.
It tests the direct extension of the reference tile-overlay rule; failure of
this family is not an impossibility result for interior grafting.
"""
from dataclasses import dataclass

import gen
from ._escape_stage import make_hybrid_color_surface_code, make_post_escape_matchable_code
from ._surface_code import make_surface_code
from ._positioned_escape import SiteFrame


def _rank(rows):
    pivots = {}
    for row in rows:
        while row:
            p = row.bit_length()-1
            if p in pivots:
                row ^= pivots[p]
            else:
                pivots[p] = row
                break
    return len(pivots)


@dataclass
class FixedBoundaryGraftCandidate:
    code: gen.StabilizerCode
    local_measure_qubits: frozenset[complex]
    reference_domain: frozenset[complex]

    def without_conflicting_surface_checks(self):
        """Conservative repair trial; does NOT assert preservation of distance/k."""
        local = [t for t in self.code.tiles if t.measure_qubit in self.local_measure_qubits]
        local_data = gen.Patch(local).data_set
        kept = list(local)
        for tile in self.code.tiles:
            if tile.measure_qubit in self.local_measure_qubits:
                continue
            if tile.measure_qubit in local_data or tile.data_set & self.local_measure_qubits:
                continue
            if any(tile.basis != t.basis and len(tile.data_set & t.data_set)%2 for t in local):
                continue
            kept.append(tile)
        return FixedBoundaryGraftCandidate(
            gen.StabilizerCode(stabilizers=gen.Patch(kept)),
            self.local_measure_qubits,self.reference_domain,
        )

    def diagnose(self):
        data = {q:i for i,q in enumerate(sorted(self.code.data_set,key=lambda q:(q.real,q.imag)))}
        xs,zs = [],[]
        for tile in self.code.tiles:
            bits = sum(1 << data[q] for q in tile.data_set)
            (xs if tile.basis == 'X' else zs).append((tile,bits))
        conflicts = []
        for x,a in xs:
            for z,b in zs:
                if (a & b).bit_count()%2:
                    conflicts.append({
                        'x_measure_xy':[x.measure_qubit.real,x.measure_qubit.imag],
                        'z_measure_xy':[z.measure_qubit.real,z.measure_qubit.imag],
                        'overlap_xy':[[q.real,q.imag] for q in sorted(x.data_set & z.data_set,key=lambda q:(q.real,q.imag))],
                    })
        outside = self.code.used_set-self.reference_domain
        roles = self.code.stabilizers.data_set & self.code.stabilizers.measure_set
        return {
            'commuting':not conflicts,
            'anticommuting_pairs':conflicts,
            'encoded_qubits':None if conflicts else len(data)-_rank(a for _,a in xs)-_rank(a for _,a in zs),
            'outside_qubits':len(outside),
            'data_ancilla_role_collisions':len(roles),
            'data_qubits':len(data),
            'local_tiles':len(self.local_measure_qubits),
            'status':'candidate_only',
        }


def make_fixed_boundary_graft_candidate(*,dcolor:int,dsurface:int,frame:SiteFrame,final:bool=False):
    """Keep reference local graft tiles; fill with a fixed surface-code grid."""
    reference = (make_post_escape_matchable_code(dcolor=dcolor,dsurface=dsurface)
                 if final else make_hybrid_color_surface_code(
                     dcolor=dcolor,dsurface=dsurface,obs_location='right'))
    local = [t.with_transformed_coords(frame) for t in reference.tiles
             if not (t.flags & {'cycle=shingle','cycle=shingle-boundary'})]
    used = gen.Patch(local).used_set
    surface = make_surface_code(dsurface,dsurface)
    tiles = list(local)
    for tile in surface.tiles:
        if tile.measure_qubit not in used:
            tiles.append(tile.with_edits(flags={
                'cycle=shingle' if len(tile.data_set)==4 else 'cycle=shingle-boundary',
                f'basis={tile.basis}',
            }))
    return FixedBoundaryGraftCandidate(
        gen.StabilizerCode(stabilizers=gen.Patch(tiles)),
        frozenset(t.measure_qubit for t in local),
        frozenset(surface.used_set),
    )
