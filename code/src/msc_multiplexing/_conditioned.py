"""Restricted minimum-weight flag hypotheses used by the paper.

Not a posterior calculation: only compatible single mechanisms per fired flag
are enumerated, exactly as in the released experiment.
"""
from collections import defaultdict
import math
import numpy as np

class Conditioned:
    def __init__(self, metadata, graph, mechanisms):
        self.meta = metadata
        self.graph = graph
        self.records = defaultdict(list)
        self.single = []
        for ids, obs, probability in mechanisms:
            flag, = set(ids) & set(metadata["soft"])
            assert not set(ids) & set(metadata["fixed"])
            assert 0 < probability < .5
            self.records[flag].append((frozenset(ids), int(obs), 10 * math.log10((1-probability)/probability)))
            self.single.append((ids, int(obs)))
        assert set(self.records) == set(metadata["soft"])

    def paths(self,fired):
        # Keep only the cheapest path to a given residual syndrome and parity.
        a={(frozenset(),0):0.}
        for f in fired:
            b={}
            for (ids,obs),base in a.items():
                for det,l,w in self.records[f]:
                    key=(ids^det,obs^l)
                    b[key]=min(b.get(key,math.inf),base+w)
            a=b
        return a


    def decode(self,synd):
        m=self.meta
        assert synd.shape[1]==m['nd'] and not synd[:,m['fixed']].any()
        active=synd[:,m['soft']]
        assert active.any(axis=1).all()
        best=np.full((len(synd),2),np.inf)
        trials=0
        buf=[]
        def flush():
            ix,ds,flip,cost=zip(*buf)
            x=np.zeros((len(buf),m['compiled']),np.uint8)
            x[:,:m['nd']]=synd[list(ix)]
            for k,ids in enumerate(ds):x[k,list(ids)]^=1
            assert not x[:,m['soft']].any() and not x[:,m['fixed']].any()
            packed=np.packbits(x,bitorder='little',axis=1)
            for l in (0,1):
                if l:packed[:,-1]|=m['byte']
                _,w=self.graph.decode_batch(packed,bit_packed_shots=True,bit_packed_predictions=True,return_weights=True)
                np.minimum.at(best,(np.asarray(ix),np.asarray(flip)^l),np.asarray(cost)+w*m['db'])
            buf.clear()
        for i,y in enumerate(active):
            fired=[m['soft'][k] for k in np.flatnonzero(y)]
            paths=self.paths(fired)
            trials+=len(paths)
            for (ds,flip),w in paths.items():
                buf.append((i,ds,flip,w))
                if len(buf)==256:flush()
        if buf:flush()
        assert np.isfinite(best).all()
        return best[:,1]<best[:,0],np.abs(best[:,1]-best[:,0]),trials


    def single_check(self):
        raw=np.zeros((len(self.single),self.meta['nd']),bool)
        for k,(ids,obs) in enumerate(self.single):raw[k,ids]=True
        pred,gap,trials=self.decode(raw)
        wrong=np.flatnonzero(pred!=np.array([t for _,t in self.single]))
        return dict(admitted=len(self.single),wrong=len(wrong),bad_after=int((gap[wrong]>=20).sum()),example=[self.single[i] for i in wrong[:2]],
                    trials=trials,min_gap=float(gap.min()))
