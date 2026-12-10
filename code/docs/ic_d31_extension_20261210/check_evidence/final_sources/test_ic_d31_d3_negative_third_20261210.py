"""Try the earlier accepted negative-side third seam with a fixed D31 first."""
import ic_d31_reuse_seams_20261210 as reuse
c=reuse.c

def test_negative_third():
    row=reuse.worker((332,c.ex.OUT/'attempts/d3/j0332_t1000_free/first_recipe.json',
        c.ex.ROOT/'code/docs/ic_d3_spaced_scale_20261209/validation/d3_D19/jobs/0078.json',
        None,3000,900))
    c.ex.write(c.ex.OUT/'d3_negative_third_summary.json',dict(completed=True,row=row))
    assert row['completed']
