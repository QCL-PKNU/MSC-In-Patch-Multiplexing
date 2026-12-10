"""Keep solved seams and check the existing reference product preparation."""
import multiprocessing
from pathlib import Path
import stim
import gen
import ic_d5_d23_completion_20261209 as c
from cultiv._construction._inplace_preparation_patterns import compatible_preparation,initial_syndromes_recoverable


def worker(source_tag):
    tag='reference_prep_'+source_tag
    source=c.OUT/'stages'/f'{source_tag}.json';saved=c.main.read(source)
    def solver(candidate,**kwargs):
        restored=c.main.previous.restore(candidate,saved['recipe'])
        assert set(restored.added)<=set(candidate.pool)
        init={q:'Z' if (q-candidate.frame.origin).imag<0 else 'X' for q in set(candidate.data)-candidate.initial.data_set}
        missing=initial_syndromes_recoverable(restored,init);channel=compatible_preparation(restored,init)
        info=dict(stage_source=str(source.relative_to(c.ROOT)),stage_source_sha256=c.study.sha(source),
            reference_preparation=True,missing_input_syndromes=missing,logical_channel_algebra=channel,
            adapter_sha256=c.study.sha(Path(__file__)))
        c.study.atlas.write(c.OUT/'preparation_controls'/f'{source_tag}.json',info)
        if missing or not channel:return None,None,dict(info,feasible=False,solver_status=2,solver_message='This fixed seam is incompatible with the reference product preparation')
        return restored,init,dict(info,feasible=True,solver_status=0,solver_message='Existing seam, reference initialization algebra verified')
    return c.run(tag,solver,60)


def test_reference_preparation_on_solved_seams():
    with multiprocessing.get_context('spawn').Pool(3) as pool:
        rows=list(pool.imap_unordered(worker,['free_init_t0_900','free_init_t151_900','free_init_t339_900']))
    assert all(r['completed'] for r in rows)
    c.study.atlas.write(c.OUT/'reference_preparation_summary.json',dict(completed=True,rows=rows,passed=sum(r['passed'] for r in rows)))


def test_original_bad_preparation_fault_locations():
    source=c.OUT/'attempts/free_init_t151_900.stim';circ=stim.Circuit(source.read_text())
    noisy=gen.NoiseModel.uniform_depolarizing(.0001).noisy_circuit_skipping_mpp_boundaries(circ)
    explanations=noisy.explain_detector_error_model_errors(dem_filter=stim.DetectorErrorModel('error(1) L0'),
        reduce_to_one_representative_error=False)
    c.study.atlas.write(c.OUT/'bad_preparation_fault_locations.json',dict(source_sha256=c.study.sha(source),
        explanations=[str(e) for e in explanations]))
