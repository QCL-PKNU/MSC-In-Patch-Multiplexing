import pytest
import stim
from cultiv._outer import _four_d4_retry_packing as api


def test_complete_batch_preserves_noise_padding_and_output_controls(monkeypatch):
    monkeypatch.setattr(api,'native_reservation',lambda:frozenset({(2,0)}))
    a = {'circuit':stim.Circuit('R 0\nX_ERROR(0.125) 0\nM 0\nTICK\nCX rec[-1] 1\nM 1'),
         'positions':{0:(0,0),1:(1,0)}, 'output_frame':[{'row':0,'pauli':[[1,'X']],'records':[0,1],'sign':1}],
         'proof':{'complete_program_constructed':True,'physical_acceptance':False}}
    b = dict(a,circuit=stim.Circuit('RX 0\nTICK\nZ_ERROR(0.25) 0\nMX 0'),
             output_frame=[{'row':0,'pauli':[[0,'Z']],'records':[0],'sign':0}])
    out = api.pack_programs({'a':a,'b':b},placements={
        'a':{'translation':(0,0),'start_tick':1},'b':{'translation':(3,0),'start_tick':0}})
    assert out['report']['n_records'] == 3
    assert out['report']['lattice']['pitch'] == [3,1]
    assert not out['report']['production_acceptance']
    assert out['output_frames']['a'][0]['records'] == [out['record_maps']['a'][i] for i in (0,1)]
    with pytest.raises(ValueError,match='prefix'):
        api.pack_programs({'a':dict(a,proof={})})
    with pytest.raises(ValueError,match='output'):
        api.pack_programs({'a':dict(a,output_frame=[])})
    with pytest.raises(ValueError,match='collision'):
        api.pack_programs({'a':a,'b':b},placements={
            'a':{'translation':(0,0),'start_tick':0},'b':{'translation':(2,0),'start_tick':100}})
