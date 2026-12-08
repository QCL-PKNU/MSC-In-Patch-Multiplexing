"""Adaptive execution diagnostics, not rare-event fidelity estimates."""
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import stim

from cultiv import _ic_packing as geo
from cultiv._construction._positioned_escape import _chunk_qubits
from cultiv.positioned_escape import PositionedEscapeSampler, SiteFrame, select_passing_site


def _frames(d, D):
    u0,u1,v0,v1 = geo.rectangle(geo.ic_sites(d))['bounds_uv']
    du,dv = math.floor(u1-u0)+1,math.floor(v1-v0)+1
    nx = math.floor((D-1-(u1-u0))/du)+1
    ny = math.floor((D-1-(v1-v0))/dv)+1
    return [SiteFrame(origin=geo.physical(-u0+i*du,-v0+j*dv))
            for i,j in itertools.product(range(nx),range(ny))]


def _write(name, data):
    out = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (out/name).write_text(json.dumps(data, indent=2)+'\n')


def test_uniform_selection_and_all_failed():
    rng = np.random.default_rng(19)
    passed = np.array([[False, True, False], [False, False, False], [False, False, True]])
    np.testing.assert_array_equal(select_passing_site(passed, rng), [-1, 0, 2])
    passed = np.tile([[True], [False], [True], [True]], (1, 120000))
    chosen = select_passing_site(passed, rng)
    assert not np.any(chosen == 1)
    counts = np.bincount(chosen, minlength=4)
    assert np.max(np.abs(counts[[0,2,3]] - 40000)) < 1000
    assert select_passing_site(np.empty((3,0), dtype=bool), rng).size == 0
    with pytest.raises(ValueError):
        select_passing_site(np.zeros((0,3)), rng)


def test_select_once_and_do_not_retry_failed_escape(monkeypatch):
    # Isolate orchestration: shot 0 has no survivor, shot 1 only site 1,
    # shot 2 both, shot 3 only site 0. All chosen escapes deliberately fail.
    sampler = PositionedEscapeSampler.__new__(PositionedEscapeSampler)
    sampler.ic_detectors = [np.array([0]), np.array([1])]
    sampler._winner_rng = np.random.default_rng(4)
    class PrefixResult:
        def get_detector_flips(self):
            return np.array([[True, True, False, False], [True, False, False, True]])
    calls = []
    monkeypatch.setattr(sampler, '_run_ic', lambda n: PrefixResult())
    def escape(sim, site):
        calls.append(site)
        return sim
    monkeypatch.setattr(sampler, '_run_escape', escape)
    monkeypatch.setattr(sampler, '_decode', lambda sim, site, mask: (
        np.zeros(mask.sum(), dtype=bool), np.zeros(mask.sum(), dtype=bool),
        np.full(mask.sum(), np.nan)))
    batch = sampler.sample_batch(4)
    assert batch.winners[0] == -1 and batch.winners[1] == 1 and batch.winners[3] == 0
    assert sorted(calls) == [0,1]  # No second selection or repeated escape.
    stats = batch.stats()
    assert stats.shots == stats.discards == 4 and stats.errors == 0
    assert stats.custom_counts['ic_discard'] == 1
    assert stats.custom_counts['escape_discard'] == 3


@pytest.mark.parametrize('d,D', [(3,15),(5,19)])
def test_boundary_errors_survive_into_escape(d, D):
    frames = _frames(d,D)
    frames = [frames[0], frames[len(frames)//2], frames[-1]]
    sampler = PositionedEscapeSampler(dcolor=d,dsurface=D,frames=frames,noise_strength=0,seed=41)
    coords = sampler.branches.prefix.get_final_qubit_coordinates()
    q2i = {complex(*xy[:2]): q for q,xy in coords.items()}
    evidence = []
    for site in range(3):
        base = sampler._run_ic(1)
        witness = None
        for q in sorted(_chunk_qubits(sampler.branches.sites[site].ic_chunks),key=lambda q:(q.real,q.imag)):
            injected = base.copy(seed=42)
            # Apply an error to the existing frame. set_pauli_flip would
            # overwrite its stabilizer randomization instead of composing X.
            injected.do(stim.CircuitInstruction('X_ERROR', [q2i[q]], [1]))
            continued = sampler._run_escape(injected, site)
            chosen_dets = np.concatenate([
                continued.get_detector_flips()[sampler.ic_detectors[site],0],
                continued.get_detector_flips()[sampler.num_ic_detectors:,0],
            ])
            chosen_obs = continued.get_observable_flips()[site,0]
            if not chosen_dets.any() and not chosen_obs:
                continue
            # Independent connected execution with a deterministic physical fault
            # at the same join; reference sampling includes the ideal signs.
            joined = sampler.branches.prefix.copy()
            joined.append('X_ERROR',[q2i[q]],1)
            joined += sampler.branches.reset_losers[site]
            joined += sampler.branches.suffixes[site]
            reference = stim.Circuit()
            for inst in joined:
                if inst.name == 'OBSERVABLE_INCLUDE':
                    if inst.gate_args_copy() == [site]:
                        reference.append('OBSERVABLE_INCLUDE',inst.targets_copy(),0)
                else:
                    reference.append(inst)
            det,obs = reference.compile_detector_sampler(seed=17).sample(8,separate_observables=True)
            keep = list(sampler.ic_detectors[site])+list(range(sampler.num_ic_detectors,reference.num_detectors))
            np.testing.assert_array_equal(det[:,keep],np.tile(chosen_dets,(8,1)))
            assert np.all(obs[:,0] == chosen_obs)
            witness = {'site':site,'qubit_xy':[q.real,q.imag],
                       'detector_flips':int(chosen_dets.sum()),'observable_flip':bool(chosen_obs)}
            break
        assert witness is not None, 'IC boundary fault was erased before escape'
        evidence.append(witness)
    ideal = sampler.sample_batch(128)
    assert ideal.passed.all() and ideal.kept.all() and not ideal.errors.any()
    assert set(ideal.winners) == {0,1,2}
    _write(f'boundary_continuity_d{d}_D{D}.json', evidence)


@pytest.mark.parametrize('d,D',list(itertools.product((3,5),(15,17,19,21,25))))
def test_adaptive_finite_distance_sweep(d,D):
    grid = _frames(d,D)
    # Three distinct sites from the full IC grid. Their physical supports are
    # disjoint, but their possible escape patches are allowed to overlap.
    indices = [0,len(grid)//2,len(grid)-1]
    sampler = PositionedEscapeSampler(dcolor=d,dsurface=D,frames=[grid[i] for i in indices],
                                     noise_strength=.001,seed=1300+d*100+D)
    batch = sampler.sample_batch(256)
    selected = batch.winners >= 0
    assert np.all(batch.passed[batch.winners[selected],np.flatnonzero(selected)])
    assert np.array_equal(~selected,~batch.passed.any(axis=0))
    assert set(batch.winners[selected]) == {0,1,2}
    assert not batch.errors[~batch.kept].any()
    assert not batch.kept[~selected].any()
    stats = batch.stats()
    assert stats.discards == stats.custom_counts['ic_discard']+stats.custom_counts['escape_discard']
    assert sum(stats.custom_counts[f'selected_site_{i}'] for i in range(3)) == int(selected.sum())
    assert sum(v for k,v in stats.custom_counts.items() if k.startswith(('C','E'))) == int(batch.kept.sum())
    _write(f'adaptive_d{d}_D{D}.json', {
        'd1':d,'d2':D,'sites':3,'original_grid_sites':len(grid),'grid_indices':indices,
        'allocated_positions':sampler.num_qubits,'shots':stats.shots,
        'discards':stats.discards,'errors':stats.errors,'custom_counts':dict(stats.custom_counts),
        'scope':'Y proxy execution smoke; not a rare-event fidelity estimate',
    })


def test_many_sites_ideal():
    frames = _frames(3,25)
    assert len(frames) == 48
    sampler = PositionedEscapeSampler(dcolor=3,dsurface=25,frames=frames,noise_strength=0,seed=23)
    batch = sampler.sample_batch(1024)
    assert batch.passed.all() and batch.kept.all() and not batch.errors.any()
    assert set(batch.winners) == set(range(48))
    _write('adaptive_48_sites_ideal.json', {'sites':48,'shots':1024,'errors':0,'discards':0,
           'allocated_positions':sampler.num_qubits,'counts':dict(batch.stats().custom_counts)})


@pytest.mark.parametrize('d,k',[(3,48),(5,16)])
def test_many_sites_noisy(d,k):
    frames = _frames(d,25)
    assert len(frames) == k
    sampler = PositionedEscapeSampler(dcolor=d,dsurface=25,frames=frames,
                                     noise_strength=.001,seed=2300+d)
    batch = sampler.sample_batch(1024)
    selected = batch.winners >= 0
    assert set(batch.winners[selected]) == set(range(k))
    assert np.all(batch.passed[batch.winners[selected],np.flatnonzero(selected)])
    assert not batch.kept[~selected].any()
    stats = batch.stats()
    assert stats.discards == stats.custom_counts['ic_discard']+stats.custom_counts['escape_discard']
    assert batch.kept.any()
    _write(f'adaptive_many_d{d}_D25.json', {
        'd1':d,'d2':25,'sites':k,'shots':1024,'noise_strength':.001,
        'allocated_positions':sampler.num_qubits,'errors':stats.errors,'discards':stats.discards,
        'custom_counts':dict(stats.custom_counts),
        'scope':'Y proxy execution smoke; not a rare-event fidelity estimate',
    })


def test_seed_reproduction_batch_accounting_and_isometries():
    frames = [SiteFrame(origin=0),SiteFrame(origin=25+9j,x_axis=1j,reflected=True)]
    args = dict(dcolor=3,dsurface=15,frames=frames,noise_strength=.001,seed=567,batch_size=37)
    a,b = PositionedEscapeSampler(**args),PositionedEscapeSampler(**args)
    aa,bb = a.sample_batch(129),b.sample_batch(129)
    for field in ('passed','winners','kept','errors','gaps'):
        np.testing.assert_array_equal(getattr(aa,field),getattr(bb,field))
    assert set(aa.winners[aa.winners>=0]) == {0,1}
    zero = a.sample(0)
    assert zero.shots == zero.errors == zero.discards == 0
    stats = a.sample(79)  # two full batches and a short tail
    assert stats.shots == 79
    assert stats.discards == stats.custom_counts['ic_discard']+stats.custom_counts['escape_discard']
    for bad in (-1,1.5):
        with pytest.raises(ValueError):
            a.sample(bad)
    with pytest.raises(ValueError):
        a.sample_batch(0)


def test_single_site_execution():
    sampler = PositionedEscapeSampler(dcolor=3,dsurface=15,frames=[SiteFrame(origin=9-1j)],
                                     noise_strength=.001,seed=88)
    batch = sampler.sample_batch(256)
    np.testing.assert_array_equal(batch.winners, np.where(batch.passed[0],0,-1))
    assert batch.kept.any() and not batch.passed.all()
    assert sampler.sample(17).shots == 17
