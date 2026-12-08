"""Gidney desaturation adapter with an explicit observable-frame certificate.

Doublets are virtual decoder nodes, never physical qubits. No unsupported
hyperedge is made graphlike by changing detector colors in this module.
"""
import numpy as np
import sinter
import stim
from ._desaturation_sampler import CompiledDesaturationSampler, _DemError


def canonicalize_triplet_frame(circuit, dem):
    """Choose a syndrome-dependent observable representative for RGB triplets.

    The original desaturation implementation requires RGB triplets to have
    observable label zero. Solve that gauge condition instead of dropping an
    assertion or discarding physical error mechanisms. The certificate is
    checked against the detector error model of the rewritten circuit.
    """
    coords=dem.get_detector_coordinates()
    def label(d):
        c=coords[d]
        return int(c[4]) if len(c)>4 else -9
    equations=[]
    for inst in dem.flattened():
        if inst.type!='error':continue
        e=_DemError.from_error_instruction(inst)
        labels={label(d) for d in e.det_set}
        if len(e.det_set)==3 and labels in ({0,1,2},{3,4,5}):
            equations.append((sum(1<<d for d in e.det_set),e.obs_mask))
    pivots={}
    for mask,rhs in equations:
        while mask and mask.bit_length()-1 in pivots:
            a,b=pivots[mask.bit_length()-1];mask^=a;rhs^=b
        if not mask:
            if rhs:raise ValueError('RGB triplet observable labels admit no consistent syndrome frame')
        else:pivots[mask.bit_length()-1]=(mask,rhs)
    solution=0
    for pivot,(mask,rhs) in sorted(pivots.items()):
        if ((mask&solution).bit_count()%2)^rhs:solution|=1<<pivot
    assert all(((mask&solution).bit_count()%2)==rhs for mask,rhs in equations)
    gauge=frozenset(d for d in range(dem.num_detectors) if (solution>>d)&1)
    result=circuit.flattened()
    measurements=0;detector=0;records=set()
    for inst in result:
        if inst.name=='DETECTOR':
            if detector in gauge:
                records.symmetric_difference_update(measurements+t.value for t in inst.targets_copy())
            detector+=1
        else:
            one=stim.Circuit();one.append(inst);measurements+=one.num_measurements
    if records:
        result.append('OBSERVABLE_INCLUDE',[stim.target_rec(k-measurements) for k in sorted(records)],0)
    # Compare exact symptoms/probabilities to avoid a record-offset or Pauli-frame bug.
    transformed=result.detector_error_model().flattened()
    def entries(model,flip):
        values={}
        for inst in model:
            if inst.type=='error':
                e=_DemError.from_error_instruction(inst)
                obs=e.obs_mask^(len(e.det_set&gauge)%2 if flip else 0)
                # Flattened REPEAT blocks can contain several independent
                # mechanisms with the same symptom. Their parity probability
                # combines; overwriting one loses probability mass.
                key=e.det_set,obs
                previous=values.get(key,0.0)
                values[key]=previous+e.p-2*previous*e.p
        return values
    a,b=entries(dem.flattened(),True),entries(transformed,False)
    if a.keys()!=b.keys() or any(not np.isclose(a[k],b[k],rtol=1e-10,atol=1e-15) for k in a):
        raise AssertionError('observable-frame rewrite changed the physical detector model')
    return result,transformed,gauge


class AnchoredDesaturationDecoder:
    """Existing Gidney matcher and gap, expressed in the original output frame."""
    def __init__(self, noisy_circuit):
        self.circuit=noisy_circuit
        self.dem=noisy_circuit.detector_error_model(allow_gauge_detectors=False)
        gauged,dem,self.observable_gauge=canonicalize_triplet_frame(noisy_circuit,self.dem)
        self.compiled=CompiledDesaturationSampler.from_task(sinter.Task(circuit=gauged,detector_error_model=dem))
        self.num_doublets=self.compiled.num_dets-self.dem.num_detectors-1

    def decode(self, detectors):
        """Return keep mask, original-frame predictions and complementary gaps.

        Input is unpacked physical detector data. Rejected rows have NaN gap;
        doublet and complementary-observable nodes are added internally.
        """
        detectors=np.asarray(detectors,dtype=np.bool_)
        if detectors.ndim!=2 or detectors.shape[1]!=self.dem.num_detectors:
            raise ValueError('wrong physical detector array shape')
        post=sorted(self.compiled.postselected_detectors)
        keep=~detectors[:,post].any(axis=1)
        padded=np.zeros((int(keep.sum()),self.compiled.num_dets),dtype=np.bool_)
        padded[:,:self.dem.num_detectors]=detectors[keep]
        pred=np.zeros(len(detectors),dtype=np.bool_);gaps=np.full(len(detectors),np.nan)
        if keep.any():
            prediction,gap=self.compiled._decode_batch_overwrite_last_byte(
                np.packbits(padded,axis=1,bitorder='little'))
            gauge=np.zeros(keep.sum(),dtype=np.bool_)
            for d in self.observable_gauge:gauge^=detectors[keep,d]
            pred[keep]=prediction^gauge;gaps[keep]=gap
        return keep,pred,gaps
