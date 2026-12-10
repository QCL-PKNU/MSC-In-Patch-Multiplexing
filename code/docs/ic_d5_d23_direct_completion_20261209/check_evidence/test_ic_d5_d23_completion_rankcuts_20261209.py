"""Necessary rank-growth inequalities for the same physical candidate pool."""
import multiprocessing
from pathlib import Path
import ic_d5_d23_completion_20261209 as c
import ic_d5_d23_rank_cut_sat_20261209 as rank_sat
import test_ic_d5_spaced_templates_20261209 as templates


def worker(template):
    tag=f'rank_cut_t{template}_600';c.sat=rank_sat
    original=rank_sat.CardEnc
    class NetworkCardinality:
        @staticmethod
        def atmost(*args,**kwargs):
            kwargs['encoding']=rank_sat.EncType.cardnetwrk
            return original.atmost(*args,**kwargs)
        @staticmethod
        def atleast(*args,**kwargs):
            kwargs['encoding']=rank_sat.EncType.cardnetwrk
            return original.atleast(*args,**kwargs)
    rank_sat.CardEnc=NetworkCardinality
    def solver(candidate,**kwargs):
        if template:
            templates.TEMPLATE=template
            templates.solve_extended=lambda cand,**kw:c.exact_long(cand,tag=tag,**kw)
            result,init,info=templates.solve_template(candidate,**kwargs)
        else:result,init,info=c.exact_long(candidate,tag=tag,**kwargs)
        info.update(reference_assumptions_not_forced=True,rank_growth_inequalities=True,
            solver_source_sha256=c.study.sha(Path(rank_sat.__file__)),adapter_sha256=c.study.sha(Path(__file__)))
        return result,init,info
    return c.run(tag,solver,600)


def test_rank_growth_cuts():
    with multiprocessing.get_context('spawn').Pool(3) as pool:rows=list(pool.imap_unordered(worker,[0,151,339]))
    assert all(r['completed'] for r in rows)
    c.study.atlas.write(c.OUT/'rank_cut_summary.json',dict(completed=True,rows=rows,passed=sum(r['passed'] for r in rows)))
