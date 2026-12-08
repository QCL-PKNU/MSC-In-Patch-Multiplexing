"""Native-XOR backend for the exact existing SAT clause construction."""
import sys
sys.path.insert(0,'/tmp/ic-capacity-cryptosat-20261126')
import pycryptosat
import ic_site_atlas_sat_20261126 as sat_module

class NativeXorSolver:
    def __init__(self,*,name,bootstrap_with):
        self.solver=pycryptosat.Solver(threads=1,options={'maxmatrixrows':'10000'})
        self.clauses=list(bootstrap_with);self.stopped=False;self.model=None;self.native=0
        i=0
        while i<len(self.clauses):
            first=self.clauses[i]
            if len(first)==3 and first[0]>0 and first[1]>0 and first[2]<0 and i+3<len(self.clauses):
                a,b,out=first[0],first[1],-first[2]
                if self.clauses[i+1:i+4]==[[-a,-b,-out],[a,-b,out],[-a,b,out]]:
                    self.solver.add_xor_clause([a,b,out],False)
                    self.native+=1;i+=4;continue
            self.solver.add_clause(first);i+=1
    def __enter__(self):return self
    def __exit__(self,*args):del self.solver
    def set_phases(self,phases):pass
    def interrupt(self):self.stopped=True
    def add_clause(self,clause):
        self.clauses.append(clause);self.solver.add_clause(clause)
    def solve_limited(self,*,assumptions,expect_interrupt):
        if self.stopped:return None
        result,values=self.solver.solve(assumptions=assumptions,time_limit=15)
        if result:
            assert all(any((values[abs(v)] if v>0 else not values[abs(v)]) for v in cl) for cl in self.clauses)
            self.model=[j if value else -j for j,value in enumerate(values) if j]
        return result
    def get_model(self):return self.model

def solve_native(*args,**kwargs):
    old=sat_module.Solver;sat_module.Solver=NativeXorSolver
    try:
        candidate,init,info=sat_module.solve_sat(*args,**kwargs)
        info['engine']='CryptoMiniSat native XOR; every original CNF clause rechecked'
        return candidate,init,info
    finally:sat_module.Solver=old
