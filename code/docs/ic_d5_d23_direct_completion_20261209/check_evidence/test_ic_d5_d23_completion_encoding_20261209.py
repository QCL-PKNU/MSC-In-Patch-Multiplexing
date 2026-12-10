"""Equivalent cardinality-network encodings of the unchanged physical constraints."""
import multiprocessing
from pathlib import Path
import ic_d5_d23_completion_20261209 as c
import ic_site_atlas_sat_20261126 as sat
import test_ic_d5_spaced_templates_20261209 as templates


def worker(template):
    tag=f'cardnet_t{template}_1200'
    def solver(candidate,**kwargs):
        original=sat.CardEnc
        class NetworkCardinality:
            @staticmethod
            def atmost(*args,**kw):
                kw['encoding']=sat.EncType.cardnetwrk
                return original.atmost(*args,**kw)
            @staticmethod
            def atleast(*args,**kw):
                kw['encoding']=sat.EncType.cardnetwrk
                return original.atleast(*args,**kw)
        sat.CardEnc=NetworkCardinality
        try:
            templates.TEMPLATE=template
            templates.solve_extended=lambda cand,**kw:c.exact_long(cand,tag=tag,**kw)
            result,init,info=templates.solve_template(candidate,**kwargs)
            info.update(cardinality_encoding='cardnetwrk, mathematically same atmost/atleast bounds',
                encoding_adapter_sha256=c.study.sha(Path(__file__)))
            return result,init,info
        finally:sat.CardEnc=original
    return c.run(tag,solver,1200)


def test_cardinality_network_search():
    with multiprocessing.get_context('spawn').Pool(2) as pool:rows=list(pool.imap_unordered(worker,[339,77]))
    assert all(r['completed'] for r in rows)
    c.study.atlas.write(c.OUT/'encoding_summary.json',dict(completed=True,rows=rows,passed=sum(r['passed'] for r in rows)))
