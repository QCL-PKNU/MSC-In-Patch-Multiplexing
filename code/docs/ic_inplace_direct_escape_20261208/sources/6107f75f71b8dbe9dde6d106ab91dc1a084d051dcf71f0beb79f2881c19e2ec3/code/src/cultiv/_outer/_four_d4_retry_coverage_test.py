"""Hash-bound coverage of all 28 individual d3 complete-program variants.

This aggregates circuit packing and signed-prefix evidence only. Common
layout, d5, decoder/noise policy and all32-case adoption remain separate.
"""
import hashlib
import json
import os
from pathlib import Path
import stim
from cultiv._outer import REPO_ROOT, _metrics
from cultiv._outer._four_d4_full_program_test import CASES
from cultiv._outer._four_d4_retry_family_anchor_test import FAMILY_CHECKS
from cultiv._outer._four_d4_prefix_evidence import verified_prefix_evidence

MIDDLE_CHECKS = ['20261119-014346-442566','20261119-014350-158058',
                 '20261119-014353-720739','20261119-014357-669117']
MIXED_CHECKS = ['20261119-015229-468193','20261119-015233-898955',
                '20261119-015238-079150','20261119-015242-615651']
PACKINGS = [
    ('20261118-214504-410951','full_actual_packing.json','full_packed_program.stim',0),
    ('20261118-230959-585720','four_retry1_full_packing.json','four_retry1_packed.stim',1),
    ('20261119-014603-122973','four_retry6_full_packing.json','four_retry6_packed.stim',6),
    *[(check,f'mixed_retry{b}_full_packing.json',f'mixed_retry{b}_packed.stim',None)
      for b,check in enumerate(MIXED_CHECKS)]]


def test_all28_complete_packing_and_middle_prefix_coverage():
    root = REPO_ROOT/'.collab/checks'
    families = {}
    for c,side,*_ in CASES:
        families[c] = json.loads((root/FAMILY_CHECKS[c]/'pytest-outer-diagnostic'/
                                  f'd3c{c}{side}_complete_retry_family.json').read_text())
    covered, artifacts, atoms, records, corrections = set(), [], 0, 0, 0
    for check,filename,circuit_name,k in PACKINGS:
        directory = root/check/'pytest-outer-diagnostic'
        path = directory/filename
        report = json.loads(path.read_text())
        assert report['projection']['exact_atom_projection']
        assert report['frame_projection']['exact_output_frame_pullback']
        assert report['lattice']['pitch'] == [52,52]
        assert report['lattice']['coverage'] == 'all nonzero lattice translations'
        assert not report['production_acceptance'] and not report['full_goal_complete']
        with (directory/circuit_name).open('rb') as f:
            digest = hashlib.file_digest(f,'sha256').hexdigest()
        assert digest == report.get('packed_sha256',report.get('packed_digest'))
        expected_names = set()
        expected_records = 0
        for c,side,*_ in CASES:
            retry = 2+(c+report['batch'])%4 if k is None else k
            name = f'd3c{c}{side}'+(f'k{retry}' if k is None else '')
            expected_names.add(name)
            expected = families[c]['programs'][retry]
            expected_records += expected['records']
            if k == 0:
                source = report['source_programs'][name]
            elif k == 1:
                source = report['sources'][name]
            elif k is None:
                source = report['evidence'][name]
            else:
                source = report['sources'][name]['compiler_proof']
            assert source['program_digest'] == expected['program_digest']
            assert (c,retry) not in covered
            covered.add((c,retry))
        assert set(report['projection']['atoms']) == expected_names
        assert report['projection']['records'] == expected_records
        atoms += sum(report['projection']['atoms'].values())
        records += report['projection']['records']
        corrections += report['frame_projection']['corrections']
        artifacts.append({'check':check,'path':str(path.relative_to(REPO_ROOT)),
                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'packed_sha256':digest})
    assert covered == {(c,k) for c in range(4) for k in range(7)}
    assert corrections == 84
    prefixes = []
    for c,side,*_ in CASES:
        directory = root/MIDDLE_CHECKS[c]/'pytest-outer-diagnostic'
        for k in range(2,6):
            name = f'd3c{c}{side}_retry{k}'
            certificate = directory/f'{name}_prefix_certificate.json'
            circuit = stim.Circuit.from_file(directory/f'{name}_prefix.stim')
            relations = json.loads((directory/f'{name}_prefix_relations.json').read_text())
            sha = hashlib.sha256(certificate.read_bytes()).hexdigest()
            proof = verified_prefix_evidence(circuit,[dict(r,records=int(r['records'],16)) for r in relations],
                                             certificate=certificate,sha256=sha)
            assert proof['case'] == [3,c,side,k]
            assert proof['source_program_digest'] == families[c]['programs'][k]['source_program_digest']
            assert proof['contract']['global_both_signs_cross_checked']
            prefixes.append({'case':proof['case'],'check':MIDDLE_CHECKS[c],'certificate_sha256':sha})
    report = {'scope':'all28 individual d3 k0..6 complete-program types, seven packed batches; fresh k2..5 signed prefixes',
              'covered_types':sorted(covered),'complete_program_types':28,'packing_batches':7,
              'verified_operation_atoms':atoms,'verified_measurement_records':records,
              'verified_output_corrections':corrections,'packing_artifacts':artifacts,
              'fresh_middle_prefixes':prefixes,'pitch':[52,52],
              'common_layout_accepted':False,'d5_seam_accepted':False,'production_acceptance':False,
              'full_goal_complete':False,
              'remaining':['common d3 and d5 distance15/P2 seams','all32 final instruments',
                           'full noise policy, decoder, injection and final production/resource adoption']}
    folder = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (folder/'all28_complete_retry_packing_coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    _metrics.record('four_d4_all28_complete_packing_coverage_mismatch_count','all28',[],report)
