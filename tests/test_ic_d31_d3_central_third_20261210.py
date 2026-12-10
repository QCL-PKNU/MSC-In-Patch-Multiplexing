"""Use the earlier central seam without changing the solved D31 first stage."""
import ic_d31_reuse_seams_20261210 as reuse
c=reuse.c

def test_central_third():
    row=reuse.worker((1210,c.ex.OUT/'attempts/d3/j1210_t0_free/first_recipe.json',
        c.ex.ROOT/'code/docs/ic_d3_d23_central_escape_20261209/validation/d3_D23/jobs/0282.json',
        None,3000,900))
    c.ex.write(c.ex.OUT/'d3_central_third_summary.json',dict(completed=True,row=row))
    assert row['completed']
