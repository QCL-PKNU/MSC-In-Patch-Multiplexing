"""Fresh two-path signed prefix certificates for every previously missing k2..5."""
import hashlib
import json
import os
from pathlib import Path
import pytest
import stim
from cultiv._outer import _metrics, _four_seam as fs
from cultiv._outer import _four_d4_factor as factor, _four_d4_prefix_factored as flow
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_family_test import load_family
from cultiv._outer._four_d4_prefix_evidence import verified_prefix_evidence


@pytest.mark.parametrize('case',CASES,ids=['c0','c1','c2','c3'])
def test_middle_retry_signed_prefixes(case):
    c, side, *_ = case
    family = load_family(case)
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    for k in range(2,6):
        prefix = family.prefix(k)
        circuit = prefix['circuit'].without_noise()+stim.Circuit('TICK')
        relations = fs.prefix_relations(3,c,fs.connected_to_master(3,c,prefix['success_record_map']),prefix['q2i'])
        snapshot = factor.flow_space(circuit)
        assert snapshot['status'] == 'complete'
        contract = flow.verify_prefix_relations(circuit,relations,snapshot=snapshot)
        assert contract['ok'], contract
        contract.update(status='certified',reason=None)
        serialized = json.dumps([dict(r,records=hex(r['records'])) for r in relations],indent=2)+'\n'
        text = str(circuit)
        evidence = {'status':'actual_prefix_verified_not_production_adopted',
            'case':[3,c,side,k], 'contract':contract,
            'snapshot':dict({key:v for key,v in snapshot.items() if key not in ('flows','stim_flows')},
                            circuit_sha256=hashlib.sha256(text.encode()).hexdigest()),
            'inputs':{'actual_prefix.stim':hashlib.sha256(text.encode()).hexdigest(),
                      'actual_prefix_relations.json':hashlib.sha256(serialized.encode()).hexdigest()},
            'native_continuation_verified':prefix['native_continuation_verified'],
            'source_program_digest':family.source_digest,'production_acceptance':False}
        path = folder/f'd3c{c}{side}_retry{k}_prefix_certificate.json'
        path.write_text(json.dumps(evidence,indent=2)+'\n')
        (folder/f'd3c{c}{side}_retry{k}_prefix.stim').write_text(text)
        (folder/f'd3c{c}{side}_retry{k}_prefix_relations.json').write_text(serialized)
        verified_prefix_evidence(circuit,relations,certificate=path,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        wrong = [dict(r) for r in relations]
        wrong[0]['b'] ^= 1
        assert not flow.verify_prefix_relations(circuit,wrong[:1],snapshot=snapshot)['ok']
        _metrics.record('four_d4_retry_middle_prefix_mismatch_count',f'd3c{c}{side}k{k}',[],evidence)
