"""Try the original preparation first, without optional seam template equalities."""
import ic_d31_circuits_20261210 as c

def test_near_boundary_reference_first():
    row=c.worker((5,468,-1,False,900))
    c.ex.write(c.ex.OUT/'d5_near_boundary_reference_summary.json',dict(completed=True,row=row))
    assert row['completed']
