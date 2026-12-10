"""Re-solve a d5 first seam with local template guidance and unchanged gates."""
import ic_d31_circuits_20261210 as c

def test_d5_local():
    row=c.worker((5,196,1000,True,900))
    c.ex.write(c.ex.OUT/'d5_local_summary.json',dict(completed=True,row=row))
    assert row['completed']
