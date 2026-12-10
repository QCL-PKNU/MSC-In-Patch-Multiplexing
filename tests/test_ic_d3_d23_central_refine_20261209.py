"""Give native XOR search the requested time budget; preserve old evidence.

The old adapter stops an individual SAT call after 15 seconds even when its
caller requests 120. This adapter uses the remaining overall solve budget.
Every clause and every physical audit still uses the unchanged verifier.
"""
import multiprocessing
from pathlib import Path
import time

import test_ic_d3_d23_central_escape_20261209 as central
import ic_site_atlas_sat_20261126 as sat
from ic_site_atlas_cryptosat_20261126 import NativeXorSolver


def solve_extended(candidate, *, time_limit=120, **kwargs):
    deadline=time.monotonic()+time_limit
    class BudgetedNative(NativeXorSolver):
        def solve_limited(self, *, assumptions, expect_interrupt):
            remaining=deadline-time.monotonic()
            if self.stopped or remaining<=0:
                return None
            result,values=self.solver.solve(assumptions=assumptions,time_limit=remaining)
            if result:
                assert all(any((values[abs(v)] if v>0 else not values[abs(v)]) for v in cl) for cl in self.clauses)
                self.model=[j if value else -j for j,value in enumerate(values) if j]
            return result
    old=sat.Solver;sat.Solver=BudgetedNative
    try:
        result,init,info=sat.solve_sat(candidate,time_limit=time_limit,**kwargs)
        info['engine']='CryptoMiniSat native XOR with total deadline; original clauses rechecked'
        return result,init,info
    finally:
        sat.Solver=old


def worker(job):
    import ic_site_atlas_cryptosat_20261126 as backend
    backend.solve_native=solve_extended
    central.OUT=central.OUT/'extended'
    row=central.run_probe(job)
    row['adapter_sha256']=central.study.sha(Path(__file__))
    central.study.atlas.write(central.OUT/'probes'/f'{job:04d}.json',row)
    return row


def test_extended_central_search():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(worker,[282,430]))
    assert all(r['completed'] for r in rows)
    central.study.atlas.write(central.OUT/'extended/summary.json',dict(completed=True,rows=rows,
        passed_jobs=[r['job'] for r in rows if r['passed']]))
