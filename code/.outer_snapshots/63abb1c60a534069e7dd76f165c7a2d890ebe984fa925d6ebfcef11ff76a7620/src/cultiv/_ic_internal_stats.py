"""Internal d3 / d5 IC statistical follow-up (plan-04 Q0-Q11; user: "내부 d3/d5 IC의 추가 실험 진행").

Question
--------
Under the declared uniform depolarising model and the four fixed paper IC placements, do the per-shot IC pass
events of one packed four-IC execution agree with independently constructed single-IC executions, and what
IC-only yield and activated-qubit x TICK-block cost result?  The deterministic certificate C0-C3 of
``_ic_internal_packing`` (restored byte for byte) stays the primary evidence: by C0 the packed and single
executions are equal in law within the declared model, so the Monte Carlo here is a diagnostic for implementation
errors, never new physical evidence.

Event (Q2)
----------
Packed stream = production ``SharedQubitCultivationSampler.e2e_ic_instructions`` (B_open: connected E2E prefix,
open IC output, no B_read end MPP).  pass_c = no detector of ``e2e_ic_det_per_corner[c]`` fired (the production
``_corner_pass`` OR rule).  Single stream R_c = ``reference_open(paper_placement(d, c), noise_strength=p)['noisy']``
(independent construction and splitter; never a filtered packed circuit), pass = no detector of R_c fired.  The
inject style 'unitary' prepares a Clifford-substituted (S / S_DAG) model circuit: an accepted outcome is an event of
that model circuit.  NOT certified: T fidelity or any quantitative relation to a physical T acceptance, the open
output state, observable fragments, E2E performance, hardware crosstalk.  No distance 15 is imposed on an IC.

Statistics (Q6 / Q7; pre-registered in ``preregistration.json`` before the first generation)
------------------------------------------------------------------------------------------
Family of 72 tests = 6 cells (d, p) x (Delta_c x 4 Fisher exact two-sided, delta_ij x 6 Fisher exact two-sided,
X^2 upper tail and D^P two-sided by randomisation conditional on the observed IC marginals), Holm FWER alpha=0.01
on the seed-pooled data.  Any flag stops interpretation and is reported; non-rejection never implies independence
or equivalence.  The FWER statement is a probability statement under H0 over the observed sample and the
conditional randomisation, assuming the modelled sampling design (independent runs of the same circuit) and an
idealised PRNG; fixed seeds only make the run reproducible.

Accounting (Q8)
---------------
K_c = sum over the TICK blocks of the activated (R / RX ledger) qubit count at the block end, from two ledgers;
C = sum_c K_c per packed attempt (all four ICs run to the end).  Per any-pass: C / a (interval from the inverted
Wilson interval); per passing IC: C / m (inverted Wald interval).  Reserved area is reported separately.  This is
IC-only accounting at the end-of-block convention: no device time, no E2E cost, no extra postselection.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import gzip
import hashlib
import inspect
import io
import itertools
import json
import math
import os
import platform
import re
import time
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable, Sequence

import numpy as np
import stim

CODE_ROOT = Path(__file__).parents[2]
REPO_ROOT = CODE_ROOT.parent
SNAPSHOT_REL = 'code/docs/ic_internal_followup_baseline'
OUTER_RECORD_REL = 'code/docs/ic_internal/outer_draft_sha256_start.json'
N_RESTORE, N_OUTER, N_INTERNAL = 47, 39, 8
ARTIFACT_DIR = CODE_ROOT / 'assets' / 'gen' / 'lifetime_cost' / 'ic_internal_stats'

ENTROPY = 20261108
NS_ANALYSIS, NS_PILOT, NS_ZERO, NS_FIXTURE, NS_RANDOMIZATION = 0, 1, 2, 3, 7
DCOLORS = (3, 5)
NOISES = (1e-4, 5e-4, 1e-3)
SEEDS = (0, 1, 2)
STREAMS = ('packed', 'single0', 'single1', 'single2', 'single3')
N_IC = 4
BATCH_SHOTS = 10240
N_BATCHES = 10
PILOT_NOISE_INDEX = 2
PILOT_SHOTS = 10240
ZERO_SHOTS = 1024
B_RANDOMIZATION = 99_999
ALPHA = 0.01
FAMILY_SIZE = 72
Z95 = NormalDist().inv_cdf(0.975)
Z_MDE = NormalDist().inv_cdf(1 - ALPHA / (2 * FAMILY_SIZE))
Z_POWER = NormalDist().inv_cdf(0.8)
VOLATILE_KEYS = frozenset({'seconds', 'generated_at', 'registered_at'})
POSTSELECTION = 'pass_c = no detector of mask_c fired (production _corner_pass OR rule)'
HAND_FOOTPRINT = {3: (15, 21), 5: (42, 66)}       # final activated / reserved sites per IC (hand table)
FX_PRODUCTION_PATH, FX_TOY, FX_MC_E1, FX_MC_E2, FX_TINY_STORE, FX_TINY_PILOT, FX_TINY_ZERO, FX_TINY_RAND = range(1, 9)

EVENT_LABEL = ('Clifford-substituted (unitary inject: S / S_DAG) model-circuit event of the B_open IC prefix; '
               'no quantitative relation to a physical T acceptance or fidelity is claimed')
NOT_CERTIFIED = ['T fidelity / physical T acceptance probability', 'open IC output state', 'observable fragments',
                 'E2E performance (Escape, outer d=15)', 'hardware crosstalk', 'device time']
COST_CONVENTION = ('IC-only, end-of-block convention: K_c = sum over TICK blocks of the R / RX-ledger activated qubit '
                   'count of IC c at the block end (qubit x TICK-block); C = sum_c K_c per packed attempt; all four '
                   'ICs run to the end (failed ICs continue); not a device time, not an E2E cost')

PREREGISTRATION: dict[str, Any] = {
    'plan': 'plan-04 (mutually reviewed, user-approved); internal d3 / d5 IC follow-up only',
    'event': {'packed': 'production e2e_ic_instructions (B_open); pass_c = no detector of e2e_ic_det_per_corner[c] fired',
              'single': "reference_open(paper_placement(d, c), noise_strength=p)['noisy']; pass = no detector fired",
              'label': EVENT_LABEL, 'no_postselection_on': 'B_read end MPP, observables, winner selection, early abort'},
    'matrix': {'dcolors': list(DCOLORS), 'noise': list(NOISES), 'seeds': list(SEEDS), 'streams': list(STREAMS),
               'batch_shots': BATCH_SHOTS, 'batches_per_stream_per_seed': N_BATCHES,
               'shots_per_stream_per_seed': BATCH_SHOTS * N_BATCHES,
               'analysis_shots_total': len(DCOLORS) * len(NOISES) * len(SEEDS) * len(STREAMS) * BATCH_SHOTS * N_BATCHES,
               'construction': 'dsurface=15 context, basis=Y, inject_style=unitary, r_growing=dcolor, r_end=5, '
                               'skip_layer_optimization=True, uniform depolarising noise'},
    'pilot': {'dcolors': list(DCOLORS), 'noise': NOISES[PILOT_NOISE_INDEX], 'shots_per_stream': PILOT_SHOTS,
              'shots_per_attempt': len(DCOLORS) * len(STREAMS) * PILOT_SHOTS, 'aggregated': False},
    'zero_control': {'streams': 'strip_stochastic of every stream (noise channels and flip arguments removed)',
                     'shots_per_stream': ZERO_SHOTS, 'shots_total': len(DCOLORS) * len(STREAMS) * ZERO_SHOTS,
                     'expectation': 'DEM mechanisms 0, every shot passes'},
    'rng': {'entropy': ENTROPY, 'seed_sequence': 'numpy SeedSequence(entropy, spawn_key=(ns, ...))',
            'stim_seed': 'generate_state(1, uint64)[0] & (2**63 - 1)',
            'namespaces': {'0': 'analysis (d, p_index, seed, stream, batch, attempt)',
                           '1': 'pilot (d, stream, batch, attempt)', '2': 'p=0 control (d, stream, attempt)',
                           '3': 'verification fixtures (fixture_id, ...)', '7': 'conditional randomisation (d, p_index)'},
            'regeneration': 'an excluded generation is preserved and the target is regenerated with attempt + 1',
            'uniqueness': 'keys and stim seeds unique over every stored generation (excluded included)',
            'allowed_reuse': 'replay of stored keys (not stored as data); namespace 7 on re-aggregation'},
    'tests': {'alpha': ALPHA, 'procedure': 'Holm FWER', 'family_size': FAMILY_SIZE,
              'family': 'per (d, p) cell: Delta_c x4, delta_ij x6, X2, D^P; 6 cells; seeds 0..2 pooled',
              'Delta_c': 'Fisher exact two-sided (scipy) on [[packed pass, fail], [single pass, fail]]',
              'delta_ij': 'Fisher exact two-sided (scipy) on the packed IC i x IC j 2x2 table (H0: OR = 1)',
              'X2': 'upper tail; integer statistic S = sum_{M_p>0} O_p^2 (L / M_p), M_p = prod_c (k_c or n - k_c), '
                    'L = lcm M_p; conditional randomisation',
              'D_P': 'two-sided; integer statistic |N_0000 n^3 - prod_c (n - k_c)|; conditional randomisation',
              'randomisation': {'H0': 'four IC pass indicators mutually independent, shots i.i.d.',
                                'conditioning': 'observed column sums k_c',
                                'sampler': 'sequential hypergeometric 16-pattern tables (numpy Generator.hypergeometric)',
                                'B': B_RANDOMIZATION, 'p_value': '(1 + #{T* >= T}) / (B + 1)',
                                'constant_columns': 'fixed at their value; the other columns are randomised',
                                'conditional_constant_label': 'structural sufficient conditions only (X2: <= 1 '
                                'non-constant column; D^P: some k_c = n or <= 1 non-constant column)'},
              'interpretation': 'any flag stops interpretation and is reported to the user; non-rejection never '
                                'implies independence or equivalence; flags are results, not acceptance conditions'},
    'estimates': {'pi_c, any_pass': 'Wilson 95%', 'Delta_c': 'Newcombe hybrid score', 'delta_ij': 'influence-function '
                  'SE (denominator n), Wald 95%', 'phi': 'undefined when the denominator is 0',
                  'D_P': 'influence function incl. covariance, Wald', 'D_S': 'variance sum, Wald (outside the family)',
                  'zero_SE': 'interval undefined', 'sparse': 'display only (min 2x2 cell < 5)',
                  'MDE': 'Delta and delta only; z = Phi^-1(1 - 0.01/144), power 0.8; approximate; undefined at pi in {0,1}',
                  'intervals': 'individual (not simultaneous); no equivalence test'},
    'cost': COST_CONVENTION,
}


class RestorationConflict(RuntimeError):
    """The snapshot inventory or a destination file disagrees with the recorded digests."""


class RegistrationError(RuntimeError):
    """Pre-registration missing, different or written after data."""


class StreamFingerprintError(RuntimeError):
    """Guard (a): a stream differs from its registered fingerprint."""


class MappingGuardError(RuntimeError):
    """Guard (d): harness detector ownership / meas_positions / masks differ from the certified mapping."""


class DuplicateKeyError(RuntimeError):
    """A spawn key or stim seed is already used by another stored generation."""


class ImmutableError(RuntimeError):
    """A stored immutable file would be overwritten with different content."""


class IntegrityError(RuntimeError):
    """Stored raw data (batches, manifests, inventory, keys) fail verification; nothing is written."""


class ProvenanceError(RuntimeError):
    """Configuration, execution environment or sampling source differ from the registered / attested ones."""


# ── circuit-shot ledger (Q4 / Q11): every simulated shot is booked under the active category ──

SHOT_LEDGER: collections.Counter = collections.Counter()
_SHOT_CATEGORY: list[str] = ['unlabelled']


@contextlib.contextmanager
def shot_category(label: str):
    _SHOT_CATEGORY.append(label)
    try:
        yield
    finally:
        _SHOT_CATEGORY.pop()


def book_shots(label: str, shots: int) -> None:
    """Shots simulated outside ``simulate`` (production sampler path, historical helper calls)."""
    SHOT_LEDGER[label] += int(shots)


def ledger_delta(before: dict[str, int]) -> dict[str, int]:
    return {k: v - before.get(k, 0) for k, v in sorted(SHOT_LEDGER.items()) if v - before.get(k, 0)}


# ── small utilities ───────────────────────────────────────────────────────

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode())


def canonical(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(',', ':'), default=str)


def digest(x: Any) -> str:
    return sha256_text(canonical(x))


def dumps(x: Any) -> str:
    return json.dumps(x, indent=1, sort_keys=True, default=str) + '\n'


def strip_volatile(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: strip_volatile(v) for k, v in x.items() if k not in VOLATILE_KEYS}
    if isinstance(x, list):
        return [strip_volatile(v) for v in x]
    return x


def now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def write_immutable(path: Path, data: bytes) -> bool:
    """Atomic write; an existing file is never overwritten (identical content is accepted)."""
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise ImmutableError(f'{path} exists with different content')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.partial-{os.getpid()}')
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def write_replace(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.partial-{os.getpid()}')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def npy_load(b: bytes) -> np.ndarray:
    return np.load(io.BytesIO(b), allow_pickle=False)


def versions() -> dict[str, str]:
    import scipy
    return {'stim': stim.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__,
            'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine()}


def module_sha256() -> str:
    return sha256_bytes(Path(__file__).read_bytes())


def _ip():
    from cultiv import _ic_internal_packing as ip
    return ip


def _geo():
    from cultiv import _ic_packing as geo
    return geo


# ── restoration (Q1) ──────────────────────────────────────────────────────

def restoration_inventory(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """47 = 8 internal + 39 outer files of 093014be; every snapshot digest equals file_map.json and, for the outer
    files, the outer start record (paths with the ``code/`` prefix)."""
    snap = repo_root / SNAPSHOT_REL
    fm = json.loads((snap / 'file_map.json').read_bytes())
    files, digests = fm['files'], fm['sha256']
    probs = []
    if set(files) != set(digests):
        probs.append('file_map files / sha256 keys differ')
    outer_doc = json.loads((repo_root / files[OUTER_RECORD_REL]).read_bytes())
    outer = {'code/' + k: v for k, v in outer_doc['files'].items()}
    internal = sorted(set(files) - set(outer))
    if len(files) != N_RESTORE:
        probs.append(f'file_map lists {len(files)} files != {N_RESTORE}')
    if len(outer) != N_OUTER:
        probs.append(f'outer record lists {len(outer)} files != {N_OUTER}')
    if len(internal) != N_INTERNAL:
        probs.append(f'{len(internal)} internal files != {N_INTERNAL}')
    if not set(outer) <= set(files):
        probs.append(f'outer files missing from file_map: {sorted(set(outer) - set(files))[:5]}')
    rows = []
    for orig in sorted(files):
        src = repo_root / files[orig]
        h = sha256_bytes(src.read_bytes()) if src.is_file() else None
        if h != digests.get(orig):
            probs.append(f'{orig}: snapshot digest {h} != file_map')
        if orig in outer and outer[orig] != h:
            probs.append(f'{orig}: snapshot digest {h} != outer start record')
        rows.append({'path': orig, 'snapshot': files[orig], 'sha256': digests.get(orig),
                     'group': 'outer' if orig in outer else 'internal'})
    return {'source_commit': fm.get('source_commit'), 'rows': rows, 'problems': probs, 'n_files': len(files),
            'n_outer': len(outer), 'n_internal': len(internal)}


def restore_snapshot(repo_root: Path = REPO_ROOT, dest_root: Path | None = None) -> dict[str, Any]:
    """Byte copy of the 47 files after every digest is verified; an existing different destination is a conflict
    (nothing is copied), an identical one is skipped."""
    dest_root = Path(dest_root) if dest_root is not None else Path(repo_root)
    inv = restoration_inventory(repo_root)
    if inv['problems']:
        raise RestorationConflict(f'inventory: {inv["problems"][:5]}')
    actions = []
    for row in inv['rows']:
        dst = dest_root / row['path']
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or not dst.is_file() or sha256_bytes(dst.read_bytes()) != row['sha256']:
                raise RestorationConflict(f'{row["path"]}: existing destination differs from the snapshot')
            actions.append((row, 'identical'))
        else:
            actions.append((row, 'copy'))
    for row, act in actions:
        if act == 'copy':
            data = (Path(repo_root) / row['snapshot']).read_bytes()
            if sha256_bytes(data) != row['sha256']:
                raise RestorationConflict(f'{row["path"]}: snapshot changed during restoration')
            write_immutable(dest_root / row['path'], data)
    return {'copied': sum(1 for _, a in actions if a == 'copy'), 'identical': sum(1 for _, a in actions if a == 'identical'),
            'n_outer': inv['n_outer'], 'n_internal': inv['n_internal'], 'source_commit': inv['source_commit']}


def restoration_mismatches(repo_root: Path = REPO_ROOT) -> list[str]:
    inv = restoration_inventory(repo_root)
    probs = list(inv['problems'])
    for row in inv['rows']:
        dst = Path(repo_root) / row['path']
        if not dst.is_file():
            probs.append(f'{row["path"]}: not restored')
        elif sha256_bytes(dst.read_bytes()) != row['sha256']:
            probs.append(f'{row["path"]}: restored bytes differ')
    return probs


# ── RNG (Q4) ──────────────────────────────────────────────────────────────

def seed_sequence(key: Sequence[int]) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=ENTROPY, spawn_key=tuple(int(x) for x in key))


def stim_seed(key: Sequence[int]) -> int:
    return int(seed_sequence(key).generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)


def rng_for(key: Sequence[int]) -> np.random.Generator:
    return np.random.default_rng(seed_sequence(key))


class KeyRegistry:
    """Spawn keys and stim seeds of every stored generation (excluded ones included)."""

    def __init__(self):
        self.keys: dict[tuple, str] = {}
        self.seeds: dict[int, tuple] = {}

    def add(self, where: str, key: Sequence[int], seed: int) -> None:
        key = tuple(int(x) for x in key)
        if key in self.keys and self.keys[key] != where:
            raise DuplicateKeyError(f'spawn key {key} of {where} already used by {self.keys[key]}')
        if seed in self.seeds and self.seeds[seed] != key:
            raise DuplicateKeyError(f'stim seed {seed} of {where} already used by key {self.seeds[seed]}')
        if seed != stim_seed(key):
            raise DuplicateKeyError(f'{where}: stim seed is not derived from its spawn key')
        self.keys[key] = where
        self.seeds[seed] = key


# ── store layout ──────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class Store:
    root: Path = ARTIFACT_DIR
    dcolors: tuple = DCOLORS
    p_indices: tuple = (0, 1, 2)
    seeds: tuple = SEEDS
    batch_shots: int = BATCH_SHOTS
    n_batches: int = N_BATCHES
    pilot_shots: int = PILOT_SHOTS
    zero_shots: int = ZERO_SHOTS
    key_prefix: tuple = (NS_ANALYSIS,)
    pilot_prefix: tuple = (NS_PILOT,)
    zero_prefix: tuple = (NS_ZERO,)
    rand_prefix: tuple = (NS_RANDOMIZATION,)
    real: bool = True

    @property
    def family_size(self) -> int:
        return 12 * len(self.dcolors) * len(self.p_indices)

    def path(self, *parts) -> Path:
        return Path(self.root).joinpath(*parts)


STORE = Store()


def tiny_store(root: Path) -> Store:
    """Verification store (namespace 3) for negative controls on the real functions."""
    return Store(root=Path(root), dcolors=(3,), p_indices=(PILOT_NOISE_INDEX,), seeds=(0,), batch_shots=64,
                 n_batches=2, pilot_shots=64, zero_shots=64, key_prefix=(NS_FIXTURE, FX_TINY_STORE),
                 pilot_prefix=(NS_FIXTURE, FX_TINY_PILOT), zero_prefix=(NS_FIXTURE, FX_TINY_ZERO),
                 rand_prefix=(NS_FIXTURE, FX_TINY_RAND), real=False)


def stream_file(d: int, cell: str, stream: str) -> str:
    return f'stim_streams/d{d}_{cell}_{stream}.stim.gz'


# ── streams, preconditions and the certified baseline (Q2 / Q3) ───────────

@dataclasses.dataclass
class Stream:
    name: str
    insts: list
    num_qubits: int
    sha256: str | None = None


def as_circuit(insts: Iterable[stim.CircuitInstruction]) -> stim.Circuit:
    c = stim.Circuit()
    for inst in insts:
        c.append(inst)
    return c


def stream_text(insts) -> str:
    return str(as_circuit(insts))


@functools.lru_cache(maxsize=None)
def build_sampler(d: int, p_index: int):
    from cultiv._decoding._shared_qubit_sampler import SharedQubitCultivationSampler
    ip = _ip()
    return SharedQubitCultivationSampler(dcolor=d, dsurface=ip.DSURFACE, basis=ip.BASIS, r_growing=d, r_end=ip.R_END,
                                         inject_style=ip.INJECT_STYLE, noise_strength=NOISES[p_index])


@functools.lru_cache(maxsize=None)
def reference(d: int, c: int, p_index: int) -> dict[str, Any]:
    ip = _ip()
    return ip.reference_open(ip.paper_placement(d, c), noise_strength=NOISES[p_index])


def measurement_table(insts) -> list[dict[str, Any]]:
    """Every measurement record: name, qubit (None for MPP products) and TICK block."""
    ip = _ip()
    out: list[dict[str, Any]] = []
    block = 0
    for inst in insts:
        if inst.name == 'TICK':
            block += 1
            continue
        if inst.name in ip.ANNOTATIONS or inst.name in ip.NOISE_NAMES:
            continue
        if not stim.gate_data(inst.name).produces_measurements:
            continue
        if inst.name == 'MPP':
            for _ in range(ip._count_meas(inst)):
                out.append({'r': len(out), 'name': 'MPP', 'qubit': None, 'block': block})
        else:
            for t in inst.targets_copy():
                out.append({'r': len(out), 'name': inst.name, 'qubit': t.qubit_value, 'block': block})
    return out


COORDINATE_ANNOTATIONS = frozenset({'DETECTOR', 'QUBIT_COORDS', 'SHIFT_COORDS'})


def round_trip_problems(a: Sequence[stim.CircuitInstruction], b: Sequence[stim.CircuitInstruction]) -> list[str]:
    """Stored text vs the original stream: names, targets and every non-coordinate argument (noise and flip
    probabilities, observable indices) exactly equal; coordinate annotations (ignored by the simulator) within stim's
    6-significant-digit printing, with the -9 selection and IC tag coordinates exact."""
    if len(a) != len(b):
        return [f'{len(a)} != {len(b)} instructions']
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x.name != y.name or x.targets_copy() != y.targets_copy():
            out.append(f'{i}: {x!r} != {y!r}')
            continue
        ax, ay = x.gate_args_copy(), y.gate_args_copy()
        if x.name in COORDINATE_ANNOTATIONS:
            exact = [4, 5] if x.name == 'DETECTOR' else []
            if len(ax) != len(ay) or any(abs(u - v) > 1e-5 * max(1.0, abs(v)) for u, v in zip(ax, ay)) \
                    or any(ax[j] != ay[j] for j in exact if j < len(ax)):
                out.append(f'{i}: coordinates {ax} != {ay}')
        elif ax != ay:
            out.append(f'{i}: arguments {ax} != {ay}')
    return out


def end_mpp_count(at: dict[str, Any]) -> dict[str, int]:
    """MPP products after (or in the block of) the last non-MPP gate: the B_read end-boundary signature."""
    gate_blocks = [k for k, blk in enumerate(at['blocks']) for a in blk if a['k'] == 'gate' and a['name'] != 'MPP']
    last = max(gate_blocks, default=-1)
    end = sum(1 for k, blk in enumerate(at['blocks']) if k >= last for a in blk if a['k'] == 'gate' and a['name'] == 'MPP')
    total = sum(1 for blk in at['blocks'] for a in blk if a['k'] == 'gate' and a['name'] == 'MPP')
    return {'end_mpp': end, 'mpp_total': total}


def relations_to_A(pX: dict[str, Any], n_det: int) -> list[list[int]]:
    """A_cert: per detector of the stream, the sorted merged records (GF(2) coefficients of the C0-certified local
    relation mapped through ``meas_global``)."""
    ip = _ip()
    rel = ip.syntactic_relations(pX)
    det_rows = [r for r in rel['rows'] if r['id'].startswith('D')]
    if len(det_rows) != len(pX['dets']):
        raise ValueError('relation rows and detectors differ')
    A: list[list[int] | None] = [None] * n_det
    for g, row in zip(pX['dets'], det_rows):
        if A[g] is not None:
            raise ValueError(f'detector {g} certified twice')
        A[g] = sorted(pX['meas_global'][x] for x in row['a'])
    return A


@functools.lru_cache(maxsize=None)
def preconditions(d: int, p_index: int) -> dict[str, Any]:
    """C0 open (noisy / noiseless), masks, splitter, C1, C2, end-MPP absence, fingerprints, production-path
    equivalence and the certified baseline of one (d, p)."""
    ip, geo = _ip(), _geo()
    s = build_sampler(d, p_index)
    layout = ip.paper_layout(d, s.master_q2i.keys())
    sup, pad = layout.supports(), layout.padding()
    pad_union = frozenset().union(*pad.values())
    S_pos = {i: geo.canon(q) for q, i in s.master_q2i.items()}
    S = list(s.e2e_ic_instructions)
    probs: list[str] = []
    S_at = {'noisy': ip.atomize(S, S_pos), 'noiseless': ip.atomize(ip.noiseless(S), S_pos)}
    rows, restricted = {}, {}
    spect = collections.Counter()
    for c in range(N_IC):
        ro = reference(d, c, p_index)
        for var in ('noiseless', 'noisy'):
            row, pS, pR = ip.projection_row(S_at[var], ip.atomize(ro[var], ro['pos_of']), c, sup)
            rows[f'{var}/IC{c}'] = {k: row[k] for k in ('ok', 'first_difference', 'n_fails', 'spectators_S', 'spectators_R',
                                                        'spectators_ok', 'ticks', 'measurements', 'detectors')}
            if not row['ok']:
                probs.append(f'd{d} p{p_index} C0 {var}/IC{c}: {row["first_difference"]} fails={row["n_fails"]}')
            restricted[(var, c)] = (pS, pR)
            if var == 'noisy':
                spect.update({f'packed.{k}': v for k, v in pS['spectators'].items()})
                spect.update({f'single.{k}': v for k, v in pR['spectators'].items()})
        if not ro['splitter_ok']:
            probs.append(f'd{d} p{p_index} IC{c}: splitter {ro["splitter_noisy"]}')
    # masks: production == C1 ownership ('all') == certified restriction == reference
    st = ip.structural_certificate(S_at['noisy'], sup, pad_union)
    owners = ip.detector_owners(S_at['noisy'], st['meas_owner'])
    mS = ip.masks(S_at['noisy'], owners, range(N_IC), selection='all')
    prod_masks = [[int(x) for x in s.e2e_ic_det_per_corner[c]] for c in range(N_IC)]
    prod_meas = [[int(x) for x in s.e2e_ic_meas_positions[c]] for c in range(N_IC)]
    mask_rows = {}
    for c in range(N_IC):
        pS, pR = restricted[('noisy', c)]
        r_n_det = as_circuit(reference(d, c, p_index)['noisy']).num_detectors
        mask_rows[c] = {'production_equals_C1_owner': prod_masks[c] == mS['per_ic'][c],
                        'certified_equals_production': pS['dets'] == prod_masks[c],
                        'reference_all_detectors': pR['dets'] == list(range(r_n_det)) and len(pS['dets']) == r_n_det,
                        'meas_positions_equal_meas_global': prod_meas[c] == pS['meas_global']}
        probs += [f'd{d} p{p_index} IC{c}: mask check {k}' for k, v in mask_rows[c].items() if not v]
    if not (mS['disjoint'] and mS['covers_all']):
        probs.append(f'd{d} p{p_index}: masks not disjoint / complete')
    c1 = {'violations': st['violations'], 'padding_activation': st['padding_activation']}
    if st['n_violations'] or st['padding_activation']:
        probs.append(f'd{d} p{p_index}: C1 {st["violations"]} padding {st["padding_activation"]}')
    dets = {c: restricted[('noisy', c)][0]['dets'] for c in range(N_IC)}
    dem = ip.dem_crosscheck(S, dets, {c: reference(d, c, p_index)['noisy'] for c in range(N_IC)})
    book_shots('verification:historical_dem_crosscheck_noiseless_sample', 4)      # ip.dem_crosscheck samples 4 shots
    c2 = {k: dem[k] for k in ('cross_ic_mechanisms', 'mismatch_terms', 'noiseless_deterministic', 'noiseless_detectors_fired')}
    if dem['cross_ic_mechanisms'] or dem['mismatch_terms'] or not dem['noiseless_deterministic'] or dem['noiseless_detectors_fired']:
        probs.append(f'd{d} p{p_index}: C2 {c2}')
    mpp = end_mpp_count(S_at['noisy'])
    if mpp['end_mpp']:
        probs.append(f'd{d} p{p_index}: end MPP products in the packed stream {mpp}')
    # streams, fingerprints, harness configuration and the certified baseline
    texts = {'packed': stream_text(S)}
    for c in range(N_IC):
        texts[f'single{c}'] = stream_text(reference(d, c, p_index)['noisy'])
    circuits = {k: as_circuit(S) if k == 'packed' else as_circuit(reference(d, int(k[-1]), p_index)['noisy']) for k in STREAMS}
    streams = {k: {'sha256': sha256_text(t), 'num_qubits': circuits[k].num_qubits, 'n_detectors': circuits[k].num_detectors,
                   'n_measurements': circuits[k].num_measurements} for k, t in texts.items()}
    if streams['packed']['num_qubits'] != s.num_qubits:
        probs.append(f'd{d} p{p_index}: packed num_qubits {streams["packed"]["num_qubits"]} != sampler {s.num_qubits}')
    if len({v['sha256'] for v in streams.values()}) != len(STREAMS):
        probs.append(f'd{d} p{p_index}: stream fingerprints not distinct')
    round_trip = {}
    for k, t in texts.items():
        back = stim.Circuit(t)
        rt = round_trip_problems(list(back.flattened()), list(circuits[k].flattened()))
        round_trip[k] = {'exact_equal': back == circuits[k], 'text_fixpoint': str(back) == t, 'sampling_content_problems': rt[:3]}
        if rt or str(back) != t:
            probs.append(f'd{d} p{p_index} {k}: stored text does not preserve the stream: {rt[:2]} fixpoint={str(back) == t}')
    if sha256_text(stream_text(list(s.merged_cult_instructions))) == streams['packed']['sha256']:
        probs.append(f'd{d} p{p_index}: B_read stream equals the packed B_open stream')
    harness = {'packed': {'masks': prod_masks, 'meas_positions': prod_meas, 'postselection': POSTSELECTION}}
    cert = {'packed': {'A': None, 'masks': [restricted[('noisy', c)][0]['dets'] for c in range(N_IC)],
                       'meas_positions': [restricted[('noisy', c)][0]['meas_global'] for c in range(N_IC)],
                       'postselection': POSTSELECTION}}
    A = [None] * streams['packed']['n_detectors']
    for c in range(N_IC):
        Ac = relations_to_A(restricted[('noisy', c)][0], len(A))
        for j, v in enumerate(Ac):
            if v is not None:
                if A[j] is not None:
                    probs.append(f'd{d} p{p_index}: detector {j} certified by two ICs')
                A[j] = v
    if any(v is None for v in A):
        probs.append(f'd{d} p{p_index}: {sum(v is None for v in A)} packed detectors without a certified relation')
    cert['packed']['A'] = A
    for c in range(N_IC):
        k = f'single{c}'
        pR = restricted[('noisy', c)][1]
        harness[k] = {'masks': [list(range(streams[k]['n_detectors']))], 'meas_positions': [list(range(streams[k]['n_measurements']))],
                      'postselection': POSTSELECTION}
        cert[k] = {'A': relations_to_A(pR, streams[k]['n_detectors']), 'masks': [pR['dets']], 'meas_positions': [pR['meas_global']],
                   'postselection': POSTSELECTION}
        if any(v is None for v in cert[k]['A']):
            probs.append(f'd{d} p{p_index} {k}: detectors without a certified relation')
    for k in STREAMS:
        if mapping_digest(harness[k]) != mapping_digest(cert[k]):
            probs.append(f'd{d} p{p_index} {k}: harness mapping differs from the certified mapping')
    # production path: the harness reproduces _run_ic_batch + _corner_pass bit for bit
    key = (NS_FIXTURE, FX_PRODUCTION_PATH, d, p_index)
    seed = stim_seed(key)
    sim = s._run_ic_batch(256, seed=seed)
    book_shots('verification:preconditions_production_path', 256)
    prod_pass = s._corner_pass(sim.get_detector_flips(bit_packed=False))
    with shot_category('verification:preconditions_harness_in_memory'):
        mine = run_stream(Stream('packed', S, s.num_qubits), harness['packed'], 256, seed)['pass']
    with shot_category('verification:preconditions_harness_stored_text'):
        loaded = run_stream(Stream('packed', list(stim.Circuit(texts['packed']).flattened()), s.num_qubits), harness['packed'], 256,
                            seed)['pass']
    prod_equal = bool(np.array_equal(prod_pass, mine))
    loaded_equal = bool(np.array_equal(prod_pass, loaded))
    if not (prod_equal and loaded_equal):
        probs.append(f'd{d} p{p_index}: harness (in memory {prod_equal}, stored text {loaded_equal}) differs from the production '
                     f'_run_ic_batch / _corner_pass path')
    strip = {k: stream_text(_ip().strip_stochastic(circuits[k].flattened())) for k in STREAMS}
    return {'problems': probs, 'rows': rows, 'masks': mask_rows, 'C1': c1, 'C2': c2, 'end_mpp': mpp,
            'spectator_ledger': dict(spect), 'spectator_basis': 'C0 (exact projection identity) and C1 (disjoint supports)',
            'streams': streams, 'texts': texts, 'strip_texts': strip, 'harness': harness, 'cert': cert, 'round_trip': round_trip,
            'production_path': {'key': list(key), 'shots_per_path': 256, 'paths': ['production', 'harness in memory',
                                                                                  'harness stored text'],
                                'equal': prod_equal, 'stored_text_equal': loaded_equal},
            'circuit_shots': {'production_and_harness_paths': 3 * 256, 'historical_dem_crosscheck_noiseless_sample': 4},
            'restricted': restricted, 'S_pos': S_pos, 'sup': sup, 'S': S}


def mapping_digest(m: dict[str, Any]) -> str:
    return digest({'masks': [list(map(int, x)) for x in m['masks']],
                   'meas_positions': [list(map(int, x)) for x in m['meas_positions']], 'postselection': m['postselection']})


def cert_digest(c: dict[str, Any]) -> str:
    return digest({'A': c['A'], 'masks': c['masks'], 'meas_positions': c['meas_positions'], 'postselection': c['postselection']})


@functools.lru_cache(maxsize=None)
def cost_ledgers(d: int) -> dict[str, Any]:
    """K_c from two ledgers (execution audit of the C0 restriction; lifetime R / RX ``activated_sets`` on the TICK
    blocks of the actual packed stream), checked against the single reference restriction for every p."""
    ip = _ip()
    rows, probs = {}, []
    base = None
    for p_index in range(len(NOISES)):
        pc = preconditions(d, p_index)
        led = ip.ledger_tick_correspondence(pc['S'], pc['S_pos'], pc['sup'])['per_ic_activated_per_tick']
        cur = {}
        for c in range(N_IC):
            pS, pR = pc['restricted'][('noisy', c)]
            ea, eR = ip.execution_audit(pS), ip.execution_audit(pR)
            s1 = ea['activated_qubits_per_tick']
            used = {complex(*map(float, k.split(','))) for k in ea['qubit_ops']}
            cur[c] = {'activated_per_block': s1, 'K': int(sum(s1)), 'n_blocks': len(s1),
                      'ledgers_equal': s1 == led[c], 'single_equal': s1 == eR['activated_qubits_per_tick'],
                      'final_activated': s1[-1] if s1 else 0, 'used_equals_support': used == set(pc['sup'][c])}
            probs += [f'd{d} p{p_index} IC{c}: {k}' for k in ('ledgers_equal', 'single_equal', 'used_equals_support') if not cur[c][k]]
        if base is None:
            base = cur
        elif any(cur[c]['activated_per_block'] != base[c]['activated_per_block'] for c in range(N_IC)):
            probs.append(f'd{d} p{p_index}: activation series depends on p')
    pc = preconditions(d, PILOT_NOISE_INDEX)
    from cultiv._lifetime_cost import activated_sets
    blocks, cur_b = [], []
    for inst in pc['S']:
        if inst.name == 'QUBIT_COORDS':
            continue
        if inst.name == 'TICK':
            blocks.append(cur_b)
            cur_b = []
        else:
            cur_b.append(inst)
    blocks.append(cur_b)
    final = {pc['S_pos'][i] for i in activated_sets(blocks)[0][-1]}
    union = frozenset().union(*pc['sup'].values())
    s = build_sampler(d, PILOT_NOISE_INDEX)
    layout = ip.paper_layout(d, s.master_q2i.keys())
    for c in range(N_IC):
        rows[c] = dict(base[c], reserved=len(ip.ic_support(layout.placements[c])['reserved']), active=len(pc['sup'][c]))
    if len({rows[c]['n_blocks'] for c in range(N_IC)}) != 1:
        probs.append(f'd{d}: block counts differ between ICs')
    hand = HAND_FOOTPRINT[d]
    for c in range(N_IC):
        if (rows[c]['final_activated'], rows[c]['reserved']) != hand or rows[c]['active'] != hand[0]:
            probs.append(f'd{d} IC{c}: final activated / reserved {(rows[c]["final_activated"], rows[c]["reserved"])} != hand {hand}')
    union_ok = final == union
    if not union_ok:
        probs.append(f'd{d}: lifetime activated union != union of the supports')
    n_blocks = rows[0]['n_blocks']
    C = sum(rows[c]['K'] for c in range(N_IC))
    return {'rows': {str(c): r for c, r in rows.items()},
            'C_per_attempt': C, 'n_blocks': n_blocks, 'reserved_sites': sum(rows[c]['reserved'] for c in range(N_IC)),
            'reserved_site_blocks': sum(rows[c]['reserved'] for c in range(N_IC)) * n_blocks,
            'activated_union_equals_supports': union_ok, 'convention': COST_CONVENTION, 'problems': probs}


def cost_fixtures() -> dict[str, Any]:
    """Hand values: execution-audit fixtures 9 ([3, 3, 3]) and 10 ([2, 2, 2, 2, 2]); inverted Wilson interval."""
    ip = _ip()

    def K(text, pos):
        sup = frozenset(pos.values())
        return sum(ip.execution_audit(ip.restrict(ip.atomize(stim.Circuit(text).flattened(), pos), sup, 0, {0: sup}))
                   ['activated_qubits_per_tick'])
    out = {'fixture_9': K(ip.EXEC_AUDIT_FIXTURE, {0: 0j, 1: 1j, 2: 2j}), 'fixture_10': K(ip.OPEN_OUTPUT_FIXTURE, {0: 0j, 1: 1j})}
    z = Z95
    half = z * math.sqrt(0.025 + z * z / 400) / (1 + z * z / 10)
    want = (100 / (0.5 + half), 100 / (0.5 - half))
    got = cost_per_output(100.0, 5, 10)
    out['inverse_wilson'] = {'got': got, 'want': list(want)}
    zero = cost_per_output(100.0, 0, 10)
    out['zero_success'] = zero
    out['ok'] = (out['fixture_9'] == 9 and out['fixture_10'] == 10 and abs(got['point'] - 200.0) < 1e-12
                 and abs(got['interval'][0] - want[0]) < 1e-9 and abs(got['interval'][1] - want[1]) < 1e-9
                 and zero['point'] is None and zero['interval'][1] is None
                 and abs(zero['interval'][0] - 100 / (z * z / (10 + z * z))) < 1e-9)
    return out


# ── harness: simulation, pass bits, guards and the independent path (Q5 / Q9) ──

INJECT_PAULI = {'M': 'X', 'MZ': 'X', 'MR': 'X', 'MRZ': 'X', 'MX': 'Z', 'MRX': 'Z', 'MY': 'X', 'MRY': 'X'}


def simulate(insts, num_qubits: int, shots: int, seed: int | None, *, disable_stabilizer_randomization: bool = False,
             injections: Sequence[tuple[int, int, int, str]] = ()):
    """The production phase-1 path (fresh FlipSimulator, ``sim.do`` per instruction).  ``injections`` (verification
    hook only): (shot, tick k, qubit, Pauli) applied right after the k-th TICK with ``broadcast_pauli_errors``; the
    application is confirmed with ``peek_pauli_flips`` (weight 1, the requested Pauli)."""
    SHOT_LEDGER[_SHOT_CATEGORY[-1]] += shots
    sim = stim.FlipSimulator(batch_size=shots, num_qubits=num_qubits, seed=seed,
                             disable_stabilizer_randomization=disable_stabilizer_randomization)
    by_tick: dict[int, list] = collections.defaultdict(list)
    for shot, k, q, P in injections:
        by_tick[k].append((shot, q, P))
    tick = 0
    unapplied = 0
    for inst in insts:
        sim.do(inst)
        if by_tick and inst.name == 'TICK':
            tick += 1
            if tick in by_tick:
                for P in 'XYZ':
                    mask = np.zeros((num_qubits, shots), dtype=np.bool_)
                    for shot, q, PP in by_tick[tick]:
                        if PP == P:
                            mask[q, shot] = True
                    if mask.any():
                        sim.broadcast_pauli_errors(pauli=P, mask=mask)
                for shot, q, P in by_tick[tick]:
                    ps = sim.peek_pauli_flips(instance_index=shot)
                    if ps[q] != 'IXYZ'.index(P) or ps.weight != 1:
                        unapplied += 1
    if injections and set(by_tick) - set(range(1, tick + 1)):
        unapplied += sum(len(v) for k, v in by_tick.items() if k > tick or k < 1)
    return sim, unapplied


def pass_bits(dets: np.ndarray, masks: Sequence[Sequence[int]]) -> np.ndarray:
    out = np.ones((len(masks), dets.shape[1]), dtype=np.bool_)
    for c, m in enumerate(masks):
        if len(m):
            out[c] = ~np.any(dets[list(m), :], axis=0)
    return out


def guard_stream(stream: Stream, expected_sha: str) -> None:
    got = sha256_text(stream_text(stream.insts))
    if got != expected_sha:
        raise StreamFingerprintError(f'{stream.name}: stream fingerprint {got[:12]} != registered {expected_sha[:12]}')


def guard_mapping(harness: dict[str, Any], cert: dict[str, Any]) -> None:
    if mapping_digest(harness) != mapping_digest(cert):
        raise MappingGuardError('harness detector ownership / meas_positions / masks differ from the certified mapping')


def run_stream(stream: Stream, harness: dict[str, Any], shots: int, seed: int | None, *, expected_sha: str | None = None,
               cert: dict[str, Any] | None = None, injections=(), disable_stabilizer_randomization: bool = False,
               keep_measurements: bool = False) -> dict[str, Any]:
    """Guards (a) stream fingerprint and (d) certified mapping when given, then the real sampling path."""
    if expected_sha is not None:
        guard_stream(stream, expected_sha)
    if cert is not None:
        guard_mapping(harness, cert)
    sim, unapplied = simulate(stream.insts, stream.num_qubits, shots, seed, injections=injections,
                              disable_stabilizer_randomization=disable_stabilizer_randomization)
    dets = sim.get_detector_flips(bit_packed=False)
    out = {'dets': dets, 'pass': pass_bits(dets, harness['masks']), 'unapplied': unapplied}
    if keep_measurements:
        out['meas'] = sim.get_measurement_flips(bit_packed=False)
    return out


def cert_detectors(A: Sequence[Sequence[int]], meas: np.ndarray) -> np.ndarray:
    """Independent path: d_cert = A_cert . m over GF(2) (every detector)."""
    shots = meas.shape[1]
    mp = np.packbits(meas, axis=1)
    out = np.zeros((len(A), mp.shape[1]), dtype=np.uint8)
    for j, recs in enumerate(A):
        if recs:
            out[j] = np.bitwise_xor.reduce(mp[list(recs)], axis=0)
    return np.unpackbits(out, axis=1, count=shots).astype(np.bool_)


def independent_check(res: dict[str, Any], cert: dict[str, Any]) -> dict[str, Any]:
    """Shot-wise comparison of the full detector vector and the pass bits with the certified path."""
    d_cert = cert_detectors(cert['A'], res['meas'])
    if d_cert.shape != res['dets'].shape:
        return {'detector_mismatch_shots': res['dets'].shape[1], 'pass_mismatch_shots': res['dets'].shape[1],
                'mismatched_detectors': [], 'mismatched_ics': [], 'shape': [list(d_cert.shape), list(res['dets'].shape)]}
    p_cert = pass_bits(d_cert, cert['masks'])
    dm = d_cert != res['dets']
    pm = p_cert != res['pass']
    return {'detector_mismatch_shots': int(np.any(dm, axis=0).sum()), 'pass_mismatch_shots': int(np.any(pm, axis=0).sum()),
            'mismatched_detectors': sorted(int(x) for x in np.nonzero(np.any(dm, axis=1))[0]),
            'mismatched_ics': sorted(int(x) for x in np.nonzero(np.any(pm, axis=1))[0]),
            'per_shot_detector_mismatch': np.any(dm, axis=0), 'per_shot_pass_mismatch': np.any(pm, axis=0),
            'cert_pass': p_cert, 'd_cert': d_cert}


def encode(stream: str, passed: np.ndarray) -> np.ndarray:
    if stream == 'packed':
        if passed.shape[0] > N_IC:
            raise ValueError('more than four ICs in a packed pattern')
        return sum(passed[c].astype(np.uint8) << c for c in range(passed.shape[0])).astype(np.uint8)
    return np.packbits(passed[0])


def decode(stream: str, arr: np.ndarray, shots: int) -> np.ndarray:
    """(n_ic, shots) pass bits."""
    if stream == 'packed':
        if arr.dtype != np.uint8 or arr.shape != (shots,) or (arr >= 16).any():
            raise ValueError('malformed packed pattern array')
        return np.stack([(arr >> c) & 1 for c in range(N_IC)]).astype(np.bool_)
    if arr.dtype != np.uint8 or arr.shape != ((shots + 7) // 8,):
        raise ValueError('malformed single pass array')
    return np.unpackbits(arr, count=shots)[None, :].astype(np.bool_)


# ── registration (Q7 / Q3) ────────────────────────────────────────────────

def preregistration_sha() -> str:
    return digest(PREREGISTRATION)


def fingerprint_payload(d: int) -> dict[str, Any]:
    """Fingerprints, harness mapping and the certified baseline of one dcolor (all p)."""
    cells, probs = {}, []
    for pi in range(len(NOISES)):
        pc = preconditions(d, pi)
        probs += pc['problems']
        cells[f'p{pi}'] = {
            'noise': NOISES[pi],
            'streams': {k: dict(v, file=stream_file(d, f'p{pi}', k)) for k, v in pc['streams'].items()},
            'harness': pc['harness'], 'harness_sha256': {k: mapping_digest(v) for k, v in pc['harness'].items()},
            'cert': pc['cert'], 'cert_sha256': {k: cert_digest(v) for k, v in pc['cert'].items()},
            'preconditions': {'C0_rows': {k: v['ok'] for k, v in pc['rows'].items()}, 'masks': {str(c): v for c, v in pc['masks'].items()},
                              'C1': pc['C1'], 'C2': pc['C2'], 'end_mpp': pc['end_mpp'], 'production_path': pc['production_path'],
                              'round_trip': pc['round_trip'],
                              'spectator_ledger': pc['spectator_ledger'], 'spectator_basis': pc['spectator_basis']}}
    strip = {}
    for k in STREAMS:
        texts = {preconditions(d, pi)['strip_texts'][k] for pi in range(len(NOISES))}
        if len(texts) != 1:
            probs.append(f'd{d} {k}: strip streams differ between noise strengths')
        t = preconditions(d, PILOT_NOISE_INDEX)['strip_texts'][k]
        c = stim.Circuit(t)
        strip[k] = {'sha256': sha256_text(t), 'num_qubits': cells[f'p{PILOT_NOISE_INDEX}']['streams'][k]['num_qubits'],
                    'n_detectors': c.num_detectors, 'n_measurements': c.num_measurements, 'file': stream_file(d, 'strip', k)}
    for k in STREAMS:
        if len({cells[f'p{pi}']['cert_sha256'][k] for pi in range(len(NOISES))}) != 1:
            probs.append(f'd{d} {k}: certified baseline differs between noise strengths')
    cost = cost_ledgers(d)
    probs += cost['problems']
    return {'dcolor': d, 'cells': cells, 'strip': strip, 'cost': {k: v for k, v in cost.items() if k != 'problems'},
            'versions': versions(), 'problems': probs}


def register(store: Store = STORE) -> dict[str, Any]:
    """Writes the streams, fingerprints (certified baseline), config, an empty exclusion list and, last, the
    pre-registration.  An existing different registration is refused; data without registration is refused."""
    pre = store.path('preregistration.json')
    if pre.exists():
        probs = verify_preregistration_file(store)
        if probs:
            raise RegistrationError(f'existing registration differs: {probs[:3]}')
        return {'status': 'existing', 'sha256': preregistration_sha()}
    if store.path('raw').exists() or store.path('pilot').exists():
        raise RegistrationError('generated data exist without a pre-registration')
    payloads = {d: fingerprint_payload(d) for d in store.dcolors}
    probs = [p for pl in payloads.values() for p in pl['problems']]
    if probs:
        raise RegistrationError(f'preconditions failed: {probs[:5]}')
    for d in store.dcolors:
        for pi in range(len(NOISES)):
            pc = preconditions(d, pi)
            for k in STREAMS:
                write_immutable(store.path(stream_file(d, f'p{pi}', k)), gzip.compress(pc['texts'][k].encode(), mtime=0))
        pc = preconditions(d, PILOT_NOISE_INDEX)
        for k in STREAMS:
            write_immutable(store.path(stream_file(d, 'strip', k)), gzip.compress(pc['strip_texts'][k].encode(), mtime=0))
        write_immutable(store.path(f'fingerprints_d{d}.json'), dumps(payloads[d]).encode())
    write_immutable(store.path('config.json'), dumps(config_payload(store)).encode())
    if not store.path('excluded.json').exists():
        write_immutable(store.path('excluded.json'), dumps({'excluded': []}).encode())
    write_immutable(pre, dumps({'preregistration': PREREGISTRATION, 'sha256': preregistration_sha(),
                                'registered_at': now(), 'module_sha256': module_sha256()}).encode())
    return {'status': 'written', 'sha256': preregistration_sha()}


def config_payload(store: Store) -> dict[str, Any]:
    return {'dcolors': list(store.dcolors), 'p_indices': list(store.p_indices), 'noise': list(NOISES), 'seeds': list(store.seeds),
            'streams': list(STREAMS), 'batch_shots': store.batch_shots, 'n_batches': store.n_batches,
            'pilot_shots': store.pilot_shots, 'zero_shots': store.zero_shots, 'key_prefix': list(store.key_prefix),
            'pilot_prefix': list(store.pilot_prefix), 'zero_prefix': list(store.zero_prefix), 'rand_prefix': list(store.rand_prefix),
            'B': B_RANDOMIZATION, 'alpha': ALPHA, 'family_size': store.family_size,
            'layout': {'raw': 'raw/gen-<id>/<stream>/bNN.{npy,json}', 'pilot': 'pilot/gen-<id>/<stream>/bNN.{npy,json}',
                       'streams': 'stim_streams/d<d>_<cell>_<stream>.stim.gz'}}


def clone_registration(src: Store, dst: Store, *, fresh: bool = False) -> None:
    """Copies the registration of ``src`` restricted to ``dst.dcolors`` (verification stores only).  ``fresh``: a new
    store registered now with the current module and without any provenance (the first-run path of a store)."""
    if dst.real:
        raise RegistrationError('clone_registration is for verification stores only')
    if fresh:
        write_immutable(dst.path('preregistration.json'), dumps({'preregistration': PREREGISTRATION, 'sha256': preregistration_sha(),
                                                                 'registered_at': now(), 'module_sha256': module_sha256()}).encode())
    else:
        write_immutable(dst.path('preregistration.json'), src.path('preregistration.json').read_bytes())
    for name in [f'fingerprints_d{d}.json' for d in dst.dcolors]:
        write_immutable(dst.path(name), src.path(name).read_bytes())
    for d in dst.dcolors:
        for cell in [f'p{pi}' for pi in range(len(NOISES))] + ['strip']:
            for k in STREAMS:
                write_immutable(dst.path(stream_file(d, cell, k)), src.path(stream_file(d, cell, k)).read_bytes())
    write_immutable(dst.path('config.json'), dumps(config_payload(dst)).encode())
    write_immutable(dst.path('excluded.json'), dumps({'excluded': []}).encode())
    if not fresh and src.path('provenance.json').exists():         # the source attestation (full replay of the source store)
        write_immutable(dst.path('provenance.json'), src.path('provenance.json').read_bytes())


def verify_preregistration_file(store: Store = STORE) -> list[str]:
    p = store.path('preregistration.json')
    if not p.exists():
        return ['preregistration.json missing']
    try:
        doc = json.loads(p.read_text())
    except ValueError as ex:
        return [f'preregistration.json unreadable: {ex}']
    probs = []
    if doc.get('sha256') != preregistration_sha():
        probs.append('recorded pre-registration hash != code hash')
    if digest(doc.get('preregistration')) != preregistration_sha():
        probs.append('pre-registration content != code constants')
    tests = (doc.get('preregistration') or {}).get('tests', {})
    if tests.get('alpha') != ALPHA or tests.get('family_size') != FAMILY_SIZE:
        probs.append(f'alpha / family size {tests.get("alpha")} / {tests.get("family_size")} != {ALPHA} / {FAMILY_SIZE}')
    return probs


@functools.lru_cache(maxsize=None)
def _fingerprints_cached(path: str, digest_: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def load_fingerprints(store: Store, d: int) -> dict[str, Any]:
    p = store.path(f'fingerprints_d{d}.json')
    if not p.exists():
        raise RegistrationError(f'{p.name} missing')
    return _fingerprints_cached(str(p), sha256_bytes(p.read_bytes()))


# ── execution identity: configuration, environment, sampling source (F1) ──

SAMPLING_FUNCTIONS = ('seed_sequence', 'stim_seed', 'as_circuit', 'stream_text', 'simulate', 'pass_bits', 'guard_stream',
                      'guard_mapping', 'mapping_digest', 'run_stream', 'encode', 'decode', 'load_stream', 'batch_key')
MODULE_HISTORY = {
    'd828bea3d8a8dcb67cf424a3a4c39ebde10bf2c551cab842bc733f92ce0efbad':
        'registration (S5, preregistration.json); edits that followed touched only record_mapping_controls (R2 alias '
        'selection: records_before_detectors, mixed-ownership ordering, C1 record-partition categories)',
    '5d30fc1f05b1ce9eab1625658bf8e190baa5d87dabc167ffb56f59b144628b6d':
        'pilot and all 18 analysis generations (every stored manifest); later edits before this attestation: dp_stats / '
        'ds_stats sparse display flags and render_tables text (module ce1e1c25...), then the integrity / provenance / shot-'
        'ledger changes of code review 1 (module 4f3b6c62..., attested) and the write-path source check / interrupted-'
        'commit pre-verification of code review 2 (module 23bb9534..., attested) and the registered-source first-run rule '
        'of code review 3; none of these edits changed a function of SAMPLING_FUNCTIONS other '
        'than the shot-ledger line of simulate (behavioural equality is attested by full byte replay, not by digests)',
}


def sampling_code_sha256() -> str:
    return digest({name: inspect.getsource(globals()[name]) for name in SAMPLING_FUNCTIONS})


def config_problems(store: Store) -> list[str]:
    p = store.path('config.json')
    if not p.exists():
        return ['config.json missing']
    try:
        got = json.loads(p.read_text())
    except ValueError as ex:
        return [f'config.json unreadable: {ex}']
    want = json.loads(dumps(config_payload(store)))
    return [] if got == want else [f'config.json differs from the store configuration at '
                                   f'{sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))}']


def environment_problems(store: Store) -> list[str]:
    cur = versions()
    probs = []
    for d in store.dcolors:
        reg = load_fingerprints(store, d)['versions']
        bad = sorted(k for k in set(reg) | set(cur) if reg.get(k) != cur.get(k))
        if bad:
            probs.append(f'd{d}: execution environment differs from the registered one at {bad}')
    return probs


def identity_problems(store: Store) -> list[str]:
    return verify_preregistration_file(store) + config_problems(store) + environment_problems(store)


def check_identity(store: Store) -> None:
    probs = identity_problems(store)
    if probs:
        raise ProvenanceError(f'execution identity: {probs[:4]}')


def _clean_replay(e: dict[str, Any]) -> bool:
    fr = e.get('full_replay', {})
    return bool(fr.get('batches')) and not (fr.get('bytes_mismatch') or fr.get('detector_mismatch_shots') or fr.get('pass_mismatch_shots'))


def foreign_source_records(store: Store, module: str, sampling: str) -> list[str]:
    """Stored samples whose recorded source is not (module, sampling): every manifest (committed or not) and every
    p = 0 control file.  A data file without a manifest carries no record; it is verified by byte reproduction before
    any resumed write."""
    out = []
    for gid, path in scan_generations(store).items():
        inv = batch_inventory(path)
        for stream, b in inv['committed'] + inv['manifest_only']:
            man = json.loads((path / stream / f'b{b:02d}.json').read_text())
            if man.get('module_sha256') != module or man.get('sampling_code_sha256') != sampling:
                out.append(f'{gid}/{stream}/b{b:02d}')
    for d in store.dcolors:
        z = store.path(f'zero_control_d{d}.json')
        if z.exists():
            doc = json.loads(z.read_text())
            if doc.get('module_sha256') != module or doc.get('sampling_code_sha256') != sampling:
                out.append(z.name)
    return out


def source_write_problems(store: Store) -> list[str]:
    """Before anything is sampled and written, one of:
    (a) the current module, sampling source and environment are attested (an epoch of provenance.json with a clean
        full replay);
    (b) the current module is the registered one (preregistration.json) and every stored sample of the store was
        recorded with this module and this sampling source -- the normal first run of a store, including later
        generations, controls and the resumption of an interrupted generation under the registered source.
    Anything else (a changed source with stored samples, or an unregistered source) is refused."""
    cur_m, cur_s, cur_v = module_sha256(), sampling_code_sha256(), versions()
    if any(e['module_sha256'] == cur_m and e['sampling_code_sha256'] == cur_s and e['versions'] == cur_v and _clean_replay(e)
           for e in load_provenance(store)):
        return []
    pre = store.path('preregistration.json')
    registered = json.loads(pre.read_text()).get('module_sha256') if pre.exists() else None
    if cur_m != registered:
        return [f'current module {cur_m[:12]} is neither the registered module {str(registered)[:12]} nor attested by a '
                f'full-replay provenance epoch']
    foreign = foreign_source_records(store, cur_m, cur_s)
    if foreign:
        return [f'stored samples recorded with another source ({len(foreign)}, e.g. {foreign[:2]}) and the current source is '
                f'not attested']
    return []


def check_source_for_write(store: Store) -> None:
    probs = source_write_problems(store)
    if probs:
        raise ProvenanceError(probs[0])


def stream_record(store: Store, d: int, cell: str, stream: str) -> dict[str, Any]:
    fp = load_fingerprints(store, d)
    return fp['strip'][stream] if cell == 'strip' else fp['cells'][cell]['streams'][stream]


def load_stream(store: Store, d: int, cell: str, stream: str) -> Stream:
    rec = stream_record(store, d, cell, stream)
    text = gzip.decompress(store.path(rec['file']).read_bytes()).decode()
    if sha256_text(text) != rec['sha256']:
        raise StreamFingerprintError(f'd{d} {cell} {stream}: stored stream differs from its fingerprint')
    c = stim.Circuit(text)
    st = Stream(stream, list(c.flattened()), rec['num_qubits'], rec['sha256'])
    guard_stream(st, rec['sha256'])
    return st


def cell_harness(store: Store, d: int, cell: str, stream: str) -> tuple[dict, dict]:
    fp = load_fingerprints(store, d)
    c = fp['cells'][f'p{PILOT_NOISE_INDEX}' if cell == 'strip' else cell]
    return c['harness'][stream], c['cert'][stream]


# ── immutable generations (Q4 / Q5) ───────────────────────────────────────

def gen_id(kind: str, d: int, p_index: int | None, seed: int | None, attempt: int) -> str:
    if kind == 'analysis':
        return f'analysis-d{d}-p{p_index}-s{seed}-a{attempt}'
    return f'pilot-d{d}-a{attempt}'


def gen_dir(store: Store, gid: str) -> Path:
    return store.path('raw' if gid.startswith('analysis') else 'pilot', f'gen-{gid}')


def batch_key(store: Store, kind: str, d: int, p_index: int | None, seed: int | None, stream_i: int, batch: int,
              attempt: int) -> tuple:
    if kind == 'analysis':
        return tuple(store.key_prefix) + (d, p_index, seed, stream_i, batch, attempt)
    return tuple(store.pilot_prefix) + (d, stream_i, batch, attempt)


def load_excluded(store: Store) -> list[dict[str, Any]]:
    p = store.path('excluded.json')
    return json.loads(p.read_text())['excluded'] if p.exists() else []


_GID = re.compile(r'^(?:analysis-d(\d+)-p(\d+)-s(\d+)|pilot-d(\d+))-a(\d+)$')
_BATCH = re.compile(r'^b(\d{2})\.(npy|json)$')


def parse_gid(gid: str) -> dict[str, Any]:
    m = _GID.match(gid)
    if not m:
        raise IntegrityError(f'unrecognised generation id {gid!r}')
    if m.group(4) is not None:
        return {'kind': 'pilot', 'd': int(m.group(4)), 'p_index': PILOT_NOISE_INDEX, 'seed': None, 'attempt': int(m.group(5))}
    return {'kind': 'analysis', 'd': int(m.group(1)), 'p_index': int(m.group(2)), 'seed': int(m.group(3)), 'attempt': int(m.group(5))}


def gen_shape(store: Store, kind: str) -> tuple[int, int]:
    """(batches per stream, shots per batch)."""
    return (1, store.pilot_shots) if kind == 'pilot' else (store.n_batches, store.batch_shots)


def batch_inventory(root: Path) -> dict[str, Any]:
    """Every file of a generation directory: committed batches (data + manifest), data without a manifest (an
    interrupted commit), manifests without data and any other file."""
    pairs: dict[tuple[str, int], set] = collections.defaultdict(set)
    other, files = [], {}
    if root.exists():
        for p in sorted(root.rglob('*')):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            files[rel] = sha256_bytes(p.read_bytes())
            parts = rel.split('/')
            m = _BATCH.match(parts[-1]) if len(parts) == 2 else None
            if m and parts[0] in STREAMS:
                pairs[(parts[0], int(m.group(1)))].add(m.group(2))
            elif rel != 'generation.json':
                other.append(rel)
    return {'files': files, 'committed': sorted(k for k, v in pairs.items() if v == {'npy', 'json'}),
            'data_only': sorted(k for k, v in pairs.items() if v == {'npy'}),
            'manifest_only': sorted(k for k, v in pairs.items() if v == {'json'}), 'other': other}


def inventory_shots(store: Store, gid: str, inv: dict[str, Any]) -> tuple[int, list[str]]:
    """Decoded shots of every data file (committed or not) of a generation."""
    spec = parse_gid(gid)
    _, shots = gen_shape(store, spec['kind'])
    root = gen_dir(store, gid)
    total, probs = 0, []
    for stream, b in inv['committed'] + inv['data_only']:
        try:
            total += read_batch(root / stream / f'b{b:02d}.npy', stream, shots).shape[1]
        except ValueError as ex:
            probs.append(f'{gid}/{stream}/b{b:02d}: {ex}')
    return total, probs


def exclude_generation(store: Store, gid: str, reason: str) -> dict[str, Any]:
    """Keeps the generation on disk and records it with its full file inventory (digest of every file, including data
    without a manifest), attempt and decoded shots."""
    d = gen_dir(store, gid)
    if not d.exists():
        raise FileNotFoundError(gid)
    inv = batch_inventory(d)
    shots, probs = inventory_shots(store, gid, inv)
    entry = {'generation': gid, 'reason': reason, 'attempt': parse_gid(gid)['attempt'], 'shots': shots,
             'inventory': inv['files'], 'fingerprint': digest(inv['files']), 'data_without_manifest': len(inv['data_only']),
             'undecodable': probs, 'excluded_at': now()}
    ex = load_excluded(store)
    if any(e['generation'] == gid for e in ex):
        raise ImmutableError(f'{gid} already excluded')
    write_replace(store.path('excluded.json'), dumps({'excluded': ex + [entry]}).encode())
    return entry


def excluded_problems(store: Store) -> list[str]:
    """Every excluded generation is preserved byte for byte (inventory digests), with its attempt and shots."""
    probs = []
    gens = scan_generations(store)
    for e in load_excluded(store):
        gid = e['generation']
        if gid not in gens:
            probs.append(f'{gid}: excluded generation not preserved on disk')
            continue
        inv = batch_inventory(gens[gid])
        if inv['files'] != e.get('inventory') or digest(inv['files']) != e.get('fingerprint'):
            changed = sorted(k for k in set(inv['files']) | set(e.get('inventory', {}))
                             if inv['files'].get(k) != e.get('inventory', {}).get(k))
            probs.append(f'{gid}: excluded files changed since exclusion {changed[:4]}')
        shots, p2 = inventory_shots(store, gid, inv)
        if shots != e.get('shots') or parse_gid(gid)['attempt'] != e.get('attempt'):
            probs.append(f'{gid}: excluded shots / attempt {shots}/{parse_gid(gid)["attempt"]} != recorded {e.get("shots")}/{e.get("attempt")}')
    return probs


def scan_generations(store: Store) -> dict[str, Path]:
    out = {}
    for sub in ('raw', 'pilot'):
        base = store.path(sub)
        if base.exists():
            for p in sorted(base.iterdir()):
                if p.is_dir() and p.name.startswith('gen-'):
                    out[p.name[4:]] = p
    return out


def location_key(store: Store, gid: str, stream: str, b: int) -> tuple:
    spec = parse_gid(gid)
    return batch_key(store, spec['kind'], spec['d'], spec['p_index'], spec['seed'], STREAMS.index(stream), b, spec['attempt'])


def disk_registry(store: Store) -> KeyRegistry:
    """Keys of every stored batch, committed or not: a manifest's recorded key, and for data without a manifest the key
    implied by its location (the only key the generator could have used there)."""
    reg = KeyRegistry()
    for gid, path in scan_generations(store).items():
        inv = batch_inventory(path)
        for stream, b in inv['committed'] + inv['manifest_only']:
            man = json.loads((path / stream / f'b{b:02d}.json').read_text())
            reg.add(f'{gid}/{stream}/b{b:02d}', man['spawn_key'], man['stim_seed'])
        for stream, b in inv['data_only']:
            key = location_key(store, gid, stream, b)
            reg.add(f'{gid}/{stream}/b{b:02d}', key, stim_seed(key))
    for d in store.dcolors:
        z = store.path(f'zero_control_d{d}.json')
        if z.exists():
            for k, row in json.loads(z.read_text())['rows'].items():
                reg.add(f'zero_d{d}/{k}', row['spawn_key'], row['stim_seed'])
    return reg


def _generation_attempt(store: Store, kind: str, d: int, p_index, seed, attempt: int | None) -> int:
    prefix = gen_id(kind, d, p_index, seed, 0)[:-1]
    existing = {int(g[len(prefix):]): g for g in scan_generations(store) if g.startswith(prefix) and g[len(prefix):].isdigit()}
    excluded = {e['generation'] for e in load_excluded(store)}
    live = sorted(a for a, g in existing.items() if g not in excluded)
    if attempt is not None:
        if attempt in existing and existing[attempt] in excluded:
            raise DuplicateKeyError(f'{existing[attempt]} is excluded; regenerate with attempt + 1, never reuse its keys')
        if live and live != [attempt]:
            raise ImmutableError(f'another live generation exists: {live}')
        return attempt
    if len(live) > 1:
        raise ImmutableError(f'several live generations {live}')
    if live:
        return live[0]
    return max(existing, default=-1) + 1


def generate(store: Store, kind: str, d: int, p_index: int | None = None, seed: int | None = None, *,
             attempt: int | None = None, progress=None) -> dict[str, Any]:
    """Resumable immutable generation of one analysis cell (5 streams x n_batches) or one pilot (5 streams x 1).

    Before anything is returned or appended, the configuration, execution environment and pre-registration are checked
    and every stored batch of the generation is verified (inventory, data digest, manifest key / fingerprints) and
    re-generated from its location key (byte comparison); a data file without a manifest (interrupted commit) must be
    reproduced byte for byte before its manifest is written.  Any failure raises without writing."""
    check_identity(store)
    if kind == 'pilot':
        p_index, seed = PILOT_NOISE_INDEX, None
    n_batches, shots = gen_shape(store, kind)
    attempt = _generation_attempt(store, kind, d, p_index, seed, attempt)
    gid = gen_id(kind, d, p_index, seed, attempt)
    root = gen_dir(store, gid)
    final = root / 'generation.json'
    label = ('stored:' if store.real else 'verification:tiny_store:') + kind
    if final.exists():
        probs, _ = verify_generation(store, gid)
        rep = replay_generation(store, gid, independent=False, label='verification:resume_replay')
        if probs or rep['problems']:
            raise IntegrityError(f'{gid}: stored generation fails verification: {(probs + rep["problems"])[:4]}')
        return json.loads(final.read_text())
    check_source_for_write(store)
    inv = batch_inventory(root)
    if inv['other'] or inv['manifest_only']:
        raise IntegrityError(f'{gid}: unexpected files {inv["other"][:3]} / manifests without data {inv["manifest_only"][:3]}')
    expected = {(s, b) for s in STREAMS for b in range(n_batches)}
    if set(inv['committed'] + inv['data_only']) - expected:
        raise IntegrityError(f'{gid}: batches outside the generation shape {sorted(set(inv["committed"] + inv["data_only"]) - expected)[:3]}')
    reg = disk_registry(store)
    fp = load_fingerprints(store, d)
    cell = f'p{p_index}'
    prereg = preregistration_sha()
    pre_probs = []
    for stream, b in inv['committed']:
        pre_probs += _check_batch(store, gid, stream, b)[0]
    if inv['committed']:
        pre_probs += replay_generation(store, gid, batches=inv['committed'], independent=False, label='verification:resume_replay')['problems']
    if inv['data_only']:            # interrupted commits: every stored data file must be reproduced before anything is written
        pre_probs += replay_generation(store, gid, batches=inv['data_only'], independent=False, label='verification:resume_replay')['problems']
    if pre_probs:
        raise IntegrityError(f'{gid}: stored batches fail verification before resuming (nothing written): {pre_probs[:4]}')
    t0 = time.time()
    rows = []
    for si, stream in enumerate(STREAMS):
        st = load_stream(store, d, cell, stream)
        harness, cert = cell_harness(store, d, cell, stream)
        for b in range(n_batches):
            key = batch_key(store, kind, d, p_index, seed, si, b, attempt)
            sd = stim_seed(key)
            where = f'{gid}/{stream}/b{b:02d}'
            reg.add(where, key, sd)
            mpath = root / stream / f'b{b:02d}.json'
            dpath = root / stream / f'b{b:02d}.npy'
            if mpath.exists():
                man = json.loads(mpath.read_text())
                rows.append({'stream': stream, 'batch': b, 'manifest_sha256': sha256_bytes(mpath.read_bytes()),
                             'data_sha256': man['data_sha256'], 'shots': man['shots'], 'seconds': man['seconds']})
                continue
            tb = time.time()
            with shot_category(label):
                res = run_stream(st, harness, shots, sd, expected_sha=fp['cells'][cell]['streams'][stream]['sha256'], cert=cert)
            data = npy_bytes(encode(stream, res['pass']))
            write_immutable(dpath, data)       # an interrupted commit's data file must be reproduced byte for byte
            man = {'generation': gid, 'kind': kind, 'dcolor': d, 'p_index': p_index, 'noise': NOISES[p_index], 'seed': seed,
                   'stream': stream, 'batch': b, 'attempt': attempt, 'spawn_key': list(key), 'entropy': ENTROPY, 'stim_seed': sd,
                   'shots': shots, 'encoding': 'pattern_uint8 (bit c = pass_c)' if stream == 'packed' else 'packbits(pass)',
                   'data_file': dpath.name, 'data_sha256': sha256_bytes(data),
                   'detector_fire_counts': [int(x) for x in res['dets'].sum(axis=1)],
                   'stream_sha256': fp['cells'][cell]['streams'][stream]['sha256'],
                   'harness_sha256': mapping_digest(harness), 'cert_sha256': cert_digest(cert), 'prereg_sha256': prereg,
                   'versions': versions(), 'module_sha256': module_sha256(), 'sampling_code_sha256': sampling_code_sha256(),
                   'config_sha256': sha256_bytes(store.path('config.json').read_bytes()), 'seconds': round(time.time() - tb, 3),
                   'generated_at': now()}
            mb = dumps(man).encode()
            write_immutable(mpath, mb)
            rows.append({'stream': stream, 'batch': b, 'manifest_sha256': sha256_bytes(mb), 'data_sha256': man['data_sha256'],
                         'shots': shots, 'seconds': man['seconds']})
            if progress:
                progress(where, shots, time.time() - t0)
    doc = {'generation': gid, 'kind': kind, 'dcolor': d, 'p_index': p_index, 'seed': seed, 'attempt': attempt,
           'batches': rows, 'shots_total': sum(r['shots'] for r in rows), 'prereg_sha256': prereg, 'complete': True,
           'seconds': round(sum(r['seconds'] for r in rows), 3), 'generated_at': now()}
    write_immutable(final, dumps(doc).encode())
    return doc


def run_zero_control(store: Store, d: int) -> dict[str, Any]:
    """p = 0 deterministic control on the strip streams (namespace 2): DEM mechanisms 0, every shot passes."""
    check_identity(store)
    path = store.path(f'zero_control_d{d}.json')
    if not path.exists():
        check_source_for_write(store)
    reg = disk_registry(store) if not path.exists() else None
    label = ('verification:zero_control_rerun' if path.exists() else
             ('stored:zero_control' if store.real else 'verification:tiny_store:zero_control'))
    rows = {}
    for si, stream in enumerate(STREAMS):
        st = load_stream(store, d, 'strip', stream)
        harness, cert = cell_harness(store, d, 'strip', stream)
        key = tuple(store.zero_prefix) + (d, si, 0)
        sd = stim_seed(key)
        if reg is not None:
            reg.add(f'zero_d{d}/{stream}', key, sd)
        dem = as_circuit(i for i in st.insts if i.name != 'OBSERVABLE_INCLUDE').detector_error_model(allow_gauge_detectors=False)
        mech = sum(1 for inst in dem.flattened() if inst.type == 'error')
        with shot_category(label):
            res = run_stream(st, harness, store.zero_shots, sd, expected_sha=stream_record(store, d, 'strip', stream)['sha256'], cert=cert)
        rows[stream] = {'spawn_key': list(key), 'stim_seed': sd, 'shots': store.zero_shots,
                        'passes_per_ic': [int(x) for x in res['pass'].sum(axis=1)], 'all_pass_shots': int(res['pass'].all(axis=0).sum()),
                        'detector_fires': int(res['dets'].sum()), 'dem_mechanisms': mech,
                        'stream_sha256': stream_record(store, d, 'strip', stream)['sha256']}
    payload = {'dcolor': d, 'rows': rows, 'prereg_sha256': preregistration_sha(), 'shots_total': sum(r['shots'] for r in rows.values()),
               'module_sha256': module_sha256(), 'sampling_code_sha256': sampling_code_sha256(), 'generated_at': now()}
    if path.exists():
        old = json.loads(path.read_text())
        source = ('module_sha256', 'sampling_code_sha256')     # provenance of the stored file, not a result
        if strip_volatile({k: v for k, v in old.items() if k not in source}) != \
                strip_volatile({k: v for k, v in json.loads(dumps(payload)).items() if k not in source}):
            raise ImmutableError(f'{path.name} differs from a fresh re-run')
        return old
    write_immutable(path, dumps(payload).encode())
    return payload


def zero_control_problems(store: Store, d: int, payload: dict[str, Any]) -> list[str]:
    probs = []
    if set(payload['rows']) != set(STREAMS):
        probs.append(f'd{d}: zero-control streams {sorted(payload["rows"])}')
    for k, r in payload['rows'].items():
        n_ic = N_IC if k == 'packed' else 1
        if r['dem_mechanisms'] or r['detector_fires'] or r['all_pass_shots'] != r['shots'] or r['passes_per_ic'] != [r['shots']] * n_ic:
            probs.append(f'd{d} {k}: zero control {r}')
        if r['shots'] != store.zero_shots:
            probs.append(f'd{d} {k}: {r["shots"]} shots != {store.zero_shots}')
        if r['stream_sha256'] != stream_record(store, d, 'strip', k)['sha256']:
            probs.append(f'd{d} {k}: zero-control stream fingerprint')
    return probs


# ── raw verification and replay (Q5) ──────────────────────────────────────

def approved_generations(store: Store) -> tuple[dict[tuple, str], list[str]]:
    """Exactly one live (non-excluded) complete generation per analysis cell and per pilot dcolor."""
    gens = scan_generations(store)
    excluded = {e['generation'] for e in load_excluded(store)}
    out, probs = {}, []
    targets = [('analysis', d, pi, s) for d in store.dcolors for pi in store.p_indices for s in store.seeds]
    targets += [('pilot', d, None, None) for d in store.dcolors]
    for kind, d, pi, s in targets:
        prefix = gen_id(kind, d, pi, s, 0)[:-1]
        live = [g for g in gens if g.startswith(prefix) and g[len(prefix):].isdigit() and g not in excluded]
        if len(live) != 1:
            probs.append(f'{prefix}*: {len(live)} live generations')
            continue
        if not (gens[live[0]] / 'generation.json').exists():
            probs.append(f'{live[0]}: incomplete (generation.json missing)')
            continue
        out[(kind, d, pi, s)] = live[0]
    for g in sorted(set(gens) - set(out.values()) - excluded):
        probs.append(f'{g}: on disk but neither approved nor excluded')
    for e in load_excluded(store):
        if e['generation'] not in gens:
            probs.append(f'{e["generation"]}: excluded generation not preserved on disk')
    return out, probs


def read_batch(path: Path, stream: str, shots: int) -> np.ndarray:
    return decode(stream, npy_load(path.read_bytes()), shots)


def _check_batch(store: Store, gid: str, stream: str, b: int) -> tuple[list[str], int]:
    """One committed batch: both files, data digest, decoded length, manifest key (= location key) / stim seed /
    fingerprints / pre-registration.  Returns (problems, decoded shots)."""
    spec = parse_gid(gid)
    kind, d, p_index, seed, attempt = spec['kind'], spec['d'], spec['p_index'], spec['seed'], spec['attempt']
    _, shots = gen_shape(store, kind)
    fp = load_fingerprints(store, d)
    cell = f'p{p_index}'
    harness, cert = cell_harness(store, d, cell, stream)
    root = gen_dir(store, gid)
    where = f'{gid}/{stream}/b{b:02d}'
    mpath, dpath = root / stream / f'b{b:02d}.json', root / stream / f'b{b:02d}.npy'
    if not (mpath.exists() and dpath.exists()):
        return [f'{where}: missing (manifest {mpath.exists()}, data {dpath.exists()})'], 0
    try:
        man = json.loads(mpath.read_bytes())
    except ValueError:
        return [f'{where}: manifest unreadable'], 0
    data = dpath.read_bytes()
    key = location_key(store, gid, stream, b)
    want = {'generation': gid, 'kind': kind, 'dcolor': d, 'p_index': p_index, 'seed': seed, 'stream': stream, 'batch': b,
            'attempt': attempt, 'spawn_key': list(key), 'entropy': ENTROPY, 'stim_seed': stim_seed(key), 'shots': shots,
            'data_sha256': sha256_bytes(data), 'stream_sha256': fp['cells'][cell]['streams'][stream]['sha256'],
            'harness_sha256': mapping_digest(harness), 'cert_sha256': cert_digest(cert),
            'prereg_sha256': preregistration_sha(), 'versions': fp['versions']}
    probs = []
    bad = [k for k, v in want.items() if man.get(k) != v]
    if bad:
        probs.append(f'{where}: manifest fields differ {bad}')
    n = 0
    try:
        n = read_batch(dpath, stream, shots).shape[1]
    except ValueError as ex:
        probs.append(f'{where}: {ex}')
    if len(man.get('detector_fire_counts', [])) != fp['cells'][cell]['streams'][stream]['n_detectors']:
        probs.append(f'{where}: detector fire counts length')
    if not isinstance(man.get('module_sha256'), str):
        probs.append(f'{where}: module digest missing')
    if 'sampling_code_sha256' in man or 'config_sha256' in man:
        cfg = store.path('config.json')
        if man.get('config_sha256') != (sha256_bytes(cfg.read_bytes()) if cfg.exists() else None):
            probs.append(f'{where}: manifest configuration digest differs from config.json')
        attested = {e['sampling_code_sha256'] for e in load_provenance(store) if _clean_replay(e)}
        if man.get('sampling_code_sha256') not in attested | {sampling_code_sha256()}:
            probs.append(f'{where}: manifest sampling-source digest neither current nor attested')
    elif man.get('module_sha256') not in MODULE_HISTORY:
        probs.append(f'{where}: manifest without sampling-source / configuration digests outside the documented history')
    return probs, n


def verify_generation(store: Store, gid: str) -> tuple[list[str], int]:
    """Inventory (exactly the expected committed batches and generation.json, no data without a manifest, no other
    file), every batch (``_check_batch``) and the generation record."""
    spec = parse_gid(gid)
    n_batches, shots = gen_shape(store, spec['kind'])
    root = gen_dir(store, gid)
    inv = batch_inventory(root)
    probs = []
    expected = [(s, b) for s in STREAMS for b in range(n_batches)]
    if inv['other'] or inv['data_only'] or inv['manifest_only']:
        probs.append(f'{gid}: unexpected files {inv["other"][:3]}, data without manifest {inv["data_only"][:3]}, '
                     f'manifest without data {inv["manifest_only"][:3]}')
    if set(inv['committed']) - set(expected):
        probs.append(f'{gid}: batches outside the generation shape {sorted(set(inv["committed"]) - set(expected))[:3]}')
    try:
        doc = json.loads((root / 'generation.json').read_text())
    except (OSError, ValueError):
        return probs + [f'{gid}: generation.json unreadable'], 0
    listed = {(r['stream'], r['batch']): r for r in doc.get('batches', [])}
    total = 0
    for stream, b in expected:
        pr, n = _check_batch(store, gid, stream, b)
        probs += pr
        total += n
        row = listed.get((stream, b))
        mpath, dpath = root / stream / f'b{b:02d}.json', root / stream / f'b{b:02d}.npy'
        if mpath.exists() and dpath.exists() and (row is None or row['manifest_sha256'] != sha256_bytes(mpath.read_bytes())
                                                  or row['data_sha256'] != sha256_bytes(dpath.read_bytes()) or row['shots'] != shots):
            probs.append(f'{gid}/{stream}/b{b:02d}: generation record differs from the stored batch')
    if len(listed) != len(expected):
        probs.append(f'{gid}: generation record lists {len(listed)} batches')
    if doc.get('shots_total') != total or doc.get('prereg_sha256') != preregistration_sha() or not doc.get('complete') \
            or doc.get('generation') != gid:
        probs.append(f'{gid}: generation record totals / pre-registration / id')
    return probs, total


def replay_generation(store: Store, gid: str, *, batches: Sequence[tuple[str, int]] | None = None, independent: bool = True,
                      label: str = 'verification:replay') -> dict[str, Any]:
    """Re-generates stored batches from their location keys through the real path (guards on): byte comparison with
    the stored data and, if ``independent``, the shot-wise independent path (full detector vector d_cert = A_cert . m
    and pass bits)."""
    spec = parse_gid(gid)
    d, cell = spec['d'], f'p{spec["p_index"]}'
    n_batches, shots = gen_shape(store, spec['kind'])
    root = gen_dir(store, gid)
    fp = load_fingerprints(store, d)
    batches = list(batches) if batches is not None else [(s, b) for s in STREAMS for b in range(n_batches)]
    out = {'problems': [], 'batches': 0, 'shots': 0, 'bytes_mismatch': 0, 'detector_mismatch_shots': 0, 'pass_mismatch_shots': 0,
           'rows': {}}
    for stream in STREAMS:
        mine = [b for s, b in batches if s == stream]
        if not mine:
            continue
        st = load_stream(store, d, cell, stream)
        harness, cert = cell_harness(store, d, cell, stream)
        for b in mine:
            sd = stim_seed(location_key(store, gid, stream, b))
            with shot_category(label):
                res = run_stream(st, harness, shots, sd, expected_sha=fp['cells'][cell]['streams'][stream]['sha256'], cert=cert,
                                 keep_measurements=independent)
            dpath = root / stream / f'b{b:02d}.npy'
            equal = dpath.exists() and npy_bytes(encode(stream, res['pass'])) == dpath.read_bytes()
            row = {'bytes_equal': equal, 'shots': shots}
            if independent:
                ind = independent_check(res, cert)
                row.update(detector_mismatch_shots=ind['detector_mismatch_shots'], pass_mismatch_shots=ind['pass_mismatch_shots'])
                out['detector_mismatch_shots'] += ind['detector_mismatch_shots']
                out['pass_mismatch_shots'] += ind['pass_mismatch_shots']
            out['rows'][f'{stream}/b{b:02d}'] = row
            out['batches'] += 1
            out['shots'] += shots
            if not equal:
                out['bytes_mismatch'] += 1
                out['problems'].append(f'{gid}/{stream}/b{b:02d}: replay differs from the stored data')
            if independent and (row['detector_mismatch_shots'] or row['pass_mismatch_shots']):
                out['problems'].append(f'{gid}/{stream}/b{b:02d}: independent path {row}')
    return out


# ── provenance attestation of the sampling source (F1) ────────────────────

def stored_module_hashes(store: Store) -> dict[str, int]:
    """Module digests recorded by the stored registration and every stored manifest (excluded generations included)."""
    out: collections.Counter = collections.Counter()
    pre = store.path('preregistration.json')
    if pre.exists():
        out[json.loads(pre.read_text()).get('module_sha256')] += 1
    for gid, path in scan_generations(store).items():
        inv = batch_inventory(path)
        for stream, b in inv['committed'] + inv['manifest_only']:
            out[json.loads((path / stream / f'b{b:02d}.json').read_text()).get('module_sha256')] += 1
    return dict(sorted(out.items(), key=lambda kv: str(kv[0])))


def load_provenance(store: Store) -> list[dict[str, Any]]:
    p = store.path('provenance.json')
    return json.loads(p.read_text())['epochs'] if p.exists() else []


def record_provenance(store: Store = STORE, note: str = '') -> dict[str, Any]:
    """Appends an attestation for the current code / environment / configuration: every stored batch of the approved
    generations is re-generated byte for byte with the independent path, and the p = 0 controls are re-run.  The
    module digests used by the stored data are listed with their history; earlier attestations are never rewritten."""
    check_identity(store)
    r = verify_raw(store, replay='full', provenance=False)
    zp = []
    for d in store.dcolors:
        z = store.path(f'zero_control_d{d}.json')
        if z.exists():
            try:
                run_zero_control(store, d)
            except ImmutableError as ex:
                zp.append(str(ex))
    if r['problems'] or zp:
        raise IntegrityError(f'cannot attest: {(r["problems"] + zp)[:4]}')
    hashes = stored_module_hashes(store)
    epoch = {'module_sha256': module_sha256(), 'sampling_code_sha256': sampling_code_sha256(), 'sampling_functions': list(SAMPLING_FUNCTIONS),
             'versions': versions(), 'config_sha256': sha256_bytes(store.path('config.json').read_bytes()),
             'preregistration_sha256': preregistration_sha(), 'stored_module_hashes': hashes,
             'history': {h: MODULE_HISTORY.get(h, 'current module' if h == module_sha256() else None) for h in hashes},
             'full_replay': {k: r['replay_full'][k] for k in ('batches', 'shots', 'bytes_mismatch', 'detector_mismatch_shots',
                                                                'pass_mismatch_shots')},
             'zero_control_rerun_identical': True,
             'basis': 'sampling behaviour of the stored data is attested by byte-identical re-generation of every approved batch '
                      'under the current code and environment, not by digest equality',
             'note': note, 'recorded_at': now()}
    epochs = load_provenance(store)
    same = lambda e: {k: v for k, v in e.items() if k not in ('note', 'recorded_at')}
    if any(same(e) == same(json.loads(dumps(epoch))) for e in epochs):
        return epoch
    write_replace(store.path('provenance.json'), dumps({'epochs': epochs + [epoch]}).encode())
    return epoch


def provenance_problems(store: Store) -> list[str]:
    """An attestation must exist for the current module, sampling source, environment and configuration, with a clean
    full replay; every module digest used by stored data is the current one or an attested, documented earlier one."""
    epochs = load_provenance(store)
    if not epochs:
        return ['provenance.json missing: no attestation of the sampling source']
    cfg = sha256_bytes(store.path('config.json').read_bytes()) if store.path('config.json').exists() else None
    cur = [e for e in epochs if e['module_sha256'] == module_sha256() and e['sampling_code_sha256'] == sampling_code_sha256()
           and e['versions'] == versions() and e['config_sha256'] == cfg]
    if not cur:
        return ['no attestation for the current module / sampling source / environment / configuration']
    e = cur[-1]
    probs = []
    fr = e['full_replay']
    if fr['bytes_mismatch'] or fr['detector_mismatch_shots'] or fr['pass_mismatch_shots'] or not fr['batches']:
        probs.append(f'attestation full replay not clean: {fr}')
    for h in stored_module_hashes(store):
        if h == module_sha256():
            continue
        if h not in e['stored_module_hashes'] or not MODULE_HISTORY.get(h):
            probs.append(f'module digest {str(h)[:12]} used by stored data is neither current nor attested with a documented history')
    return probs


def verify_raw(store: Store = STORE, *, replay: str = 'full', provenance: bool = True) -> dict[str, Any]:
    """Execution identity, approved / excluded generations (inventories, digests, keys), key registry, registration
    order, provenance attestation and replay ('first': batch 0 of every seed-0 stream as pre-registered; 'full': every
    batch of every approved generation; both with the shot-wise independent path)."""
    probs = identity_problems(store)
    if verify_preregistration_file(store):
        return {'problems': probs or ['pre-registration invalid'], 'batches': 0, 'totals': {}, 'replay_first': {},
                'replay_full': {}, 'approved': {}}
    approved, p2 = approved_generations(store)
    probs += p2
    try:
        disk_registry(store)
    except (DuplicateKeyError, IntegrityError, ValueError, KeyError) as ex:
        probs.append(f'key registry: {ex}')
    totals = collections.Counter()
    for (kind, *_), gid in approved.items():
        pr, n = verify_generation(store, gid)
        probs += pr
        totals[kind] += n
    probs += excluded_problems(store)
    pre = json.loads(store.path('preregistration.json').read_text())
    for gid, path in scan_generations(store).items():
        inv = batch_inventory(path)
        for stream, b in inv['committed'] + inv['manifest_only']:
            if json.loads((path / stream / f'b{b:02d}.json').read_text()).get('generated_at', '') < pre['registered_at']:
                probs.append(f'{gid}: batch generated before the pre-registration')
                break
    if provenance:
        probs += provenance_problems(store)
    n_batches = sum(1 for (k, *_), g in approved.items() if k == 'analysis') * len(STREAMS) * store.n_batches
    first, full = {}, {'batches': 0, 'shots': 0, 'bytes_mismatch': 0, 'detector_mismatch_shots': 0, 'pass_mismatch_shots': 0}
    if replay in ('first', 'full'):
        for (kind, d, pi, s), gid in sorted(approved.items(), key=lambda kv: kv[1]):
            if replay == 'first' and not (kind == 'analysis' and s == store.seeds[0]):
                continue
            only = [(st_, 0) for st_ in STREAMS] if replay == 'first' else None
            r = replay_generation(store, gid, batches=only, independent=True,
                                  label='verification:replay_' + replay + ('' if store.real else ':tiny_store'))
            probs += r['problems']
            for k in full:
                full[k] += r[k]
            if kind == 'analysis' and s == store.seeds[0]:
                for st_ in STREAMS:
                    first[f'd{d}/p{pi}/{st_}'] = r['rows'][f'{st_}/b00']
    expected = len(store.dcolors) * len(store.p_indices) * len(store.seeds) * len(STREAMS) * store.n_batches
    if n_batches != expected:
        probs.append(f'{n_batches} approved analysis batches != {expected}')
    return {'problems': probs, 'batches': n_batches, 'totals': dict(totals), 'replay_mode': replay, 'replay_first': first,
            'replay_first_shots': sum(r['shots'] for r in first.values()), 'replay_full': full,
            'approved': {'/'.join(map(str, k)): v for k, v in approved.items()}}


# ── record-mapping negative controls R1-R4 (Q9) ───────────────────────────

FX_RECORD = 9
RECORD_FIXTURE = 'R 0 1 2\nTICK\nX_ERROR(1) 2\nM 0\nM 2\nM 1\nDETECTOR rec[-3]\nDETECTOR rec[-2]'


def retarget_detector(insts, j: int, old: int, new: int) -> list:
    """Copy of ``insts`` whose j-th DETECTOR references record ``new`` instead of ``old`` (absolute indices)."""
    ip = _ip()
    out = list(insts)
    n = det = 0
    for idx, inst in enumerate(insts):
        if inst.name == 'DETECTOR':
            if det == j:
                ts, hit = [], False
                for t in inst.targets_copy():
                    if t.is_measurement_record_target and n + t.value == old and not hit:
                        ts.append(stim.target_rec(new - n))
                        hit = True
                    else:
                        ts.append(t)
                if not hit:
                    raise ValueError(f'detector {j} does not reference record {old}')
                out[idx] = stim.CircuitInstruction('DETECTOR', ts, inst.gate_args_copy())
                return out
            det += 1
        elif inst.name != 'OBSERVABLE_INCLUDE':
            n += ip._count_meas(inst)
    raise ValueError(f'detector {j} not found')


def records_before_detectors(insts) -> list[int]:
    """Number of measurement records preceding each DETECTOR (a detector can only reference these)."""
    ip = _ip()
    out, n = [], 0
    for inst in insts:
        if inst.name == 'DETECTOR':
            out.append(n)
        elif inst.name != 'OBSERVABLE_INCLUDE':
            n += ip._count_meas(inst)
    return out


def _single(table, r) -> bool:
    row = table[r]
    return row['name'] in INJECT_PAULI and row['block'] >= 1


def _inject(stream: Stream, harness, cert, rows, *, expected_sha=None, cert_guard=None, tag=0):
    """Deterministic injection run (stabiliser randomisation off): shot s gets the basis-anticommuting Pauli on the
    measured qubit of rows[s] at the start of its TICK block; the last shot is uninjected."""
    inj = [(s, row['block'], row['qubit'], INJECT_PAULI[row['name']]) for s, row in enumerate(rows)]
    with shot_category('verification:record_mapping_injection'):
        res = run_stream(stream, harness, len(rows) + 1, stim_seed((NS_FIXTURE, FX_RECORD, tag)), expected_sha=expected_sha,
                         cert=cert_guard, injections=inj, disable_stabilizer_randomization=True, keep_measurements=True)
    return res, independent_check(res, cert)


def _raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def record_fixture() -> dict[str, Any]:
    """Hand case: m = (0, 1, 0), d = (0, 1), pass = (1, 0); moving detector b to record 2 or aliasing it to record 0
    gives d_b = 0 != d_cert_b = 1."""
    insts = list(stim.Circuit(RECORD_FIXTURE).flattened())
    cert = {'A': [[0], [1]], 'masks': [[0], [1]], 'meas_positions': [[0], [1, 2]], 'postselection': POSTSELECTION}
    seed = stim_seed((NS_FIXTURE, FX_RECORD, 99))
    with shot_category('verification:record_fixture'):
        res = run_stream(Stream('fixture', insts, 3), cert, 4, seed, keep_measurements=True)
    ind = independent_check(res, cert)
    out = {'normal': bool((res['meas'].T == [0, 1, 0]).all() and (res['dets'].T == [0, 1]).all() and (res['pass'].T == [1, 0]).all()
                          and ind['detector_mismatch_shots'] == 0 and ind['pass_mismatch_shots'] == 0)}
    for name, new in (('moved_to_rec2', 2), ('aliased_to_rec0', 0)):
        with shot_category('verification:record_fixture'):
            r = run_stream(Stream('fixture', retarget_detector(insts, 1, 1, new), 3), cert, 4, seed, keep_measurements=True)
        i = independent_check(r, cert)
        out[name] = bool((~r['dets'][1]).all() and i['mismatched_detectors'] == [1] and i['detector_mismatch_shots'] == 4
                         and i['mismatched_ics'] == [1])
    out['ok'] = all(out.values())
    out['shots'] = 12
    return out


def record_mapping_controls(store: Store, d: int, p_index: int = PILOT_NOISE_INDEX) -> dict[str, Any]:
    """R1-R4 on the real d / p streams with the certified baseline read from the stored fingerprints (hash-checked,
    never rebuilt from a faulty circuit); every required guard must reject and, with the guard bypassed, the
    independent path must report the expected shot-wise mismatch.  A failed injection search is a failure."""
    ip, geo = _ip(), _geo()
    fp = load_fingerprints(store, d)
    cell = f'p{p_index}'
    before = dict(fp['cells'][cell]['cert_sha256'])
    rows: dict[str, Any] = {}
    shots = 0

    def setup(stream):
        noisy = load_stream(store, d, cell, stream)
        strip = load_stream(store, d, 'strip', stream)
        harness, cert = cell_harness(store, d, cell, stream)
        if cert_digest(cert) != before[stream]:
            raise RegistrationError(f'{stream}: stored certified baseline differs from its recorded hash')
        return noisy, strip, harness, cert, measurement_table(strip.insts)

    def rec_shift(stream, name):
        nonlocal shots
        noisy, strip, harness, cert, table = setup(stream)
        A = cert['A']
        pick = next(((j, r) for j in cert['masks'][0] for r in A[j] if _single(table, r) and r >= 1 and r - 1 not in A[j]), None)
        if pick is None:
            rows[name] = {'search_failed': True, 'misses': 1}
            return
        j, r = pick
        f_noisy = Stream(stream, retarget_detector(noisy.insts, j, r, r - 1), noisy.num_qubits)
        f_strip = Stream(stream, retarget_detector(strip.insts, j, r, r - 1), strip.num_qubits)
        g = {'a_noisy': _raises(lambda: run_stream(f_noisy, harness, 2, 0, expected_sha=noisy.sha256), StreamFingerprintError),
             'a_strip': _raises(lambda: run_stream(f_strip, harness, 2, 0, expected_sha=strip.sha256), StreamFingerprintError)}
        res, ind = _inject(f_strip, harness, cert, [table[r]], tag=1)
        nres, nind = _inject(strip, harness, cert, [table[r]], expected_sha=strip.sha256, cert_guard=cert, tag=1)
        shots += 4
        applied = res['unapplied'] == 0 and bool(res['meas'][r, 0]) and not bool(res['meas'][r - 1, 0])
        hit = ind['mismatched_detectors'] == [j] and bool(ind['per_shot_detector_mismatch'][0]) and not ind['per_shot_detector_mismatch'][1]
        normal = nind['detector_mismatch_shots'] + nind['pass_mismatch_shots']
        req = dict(g, applied=applied, c_detects_expected_detector=hit, normal_path_clean=normal == 0)
        rows[name] = {'detector': j, 'record': r, 'block': table[r]['block'], 'basis': table[r]['name'], 'required': req,
                      'search_failed': False, 'misses': sum(1 for v in req.values() if not v)}

    rec_shift('packed', 'R1_packed_rec_r_to_r-1')
    # R2: detector of IC 0 aliased to a single measurement of IC 1
    noisy, strip, harness, cert, table = setup('packed')
    A = cert['A']
    before_det = records_before_detectors(strip.insts)
    ic1 = [s for s in cert['meas_positions'][1] if _single(table, s)]
    order = sorted(cert['masks'][0], key=lambda j: (len(A[j]) < 2, -j))       # mixed-ownership detectors first
    pick = next(((j, r, s) for j in order for r in A[j] if _single(table, r) for s in reversed(ic1) if s < before_det[j]), None)
    if pick is None:
        rows['R2_alias_other_ic_record'] = {'search_failed': True, 'misses': 1}
    else:
        j, r, s_rec = pick
        f_noisy = Stream('packed', retarget_detector(noisy.insts, j, r, s_rec), noisy.num_qubits)
        f_strip = Stream('packed', retarget_detector(strip.insts, j, r, s_rec), strip.num_qubits)
        coords = as_circuit(noisy.insts).get_final_qubit_coordinates()
        pos = {i: geo.canon(complex(*v)) for i, v in coords.items()}
        layout = ip.paper_layout(d, pos.values())
        pad = frozenset().union(*layout.padding().values())
        c1 = ip.structural_certificate(ip.atomize(f_noisy.insts, pos), layout.supports(), pad)['violations']
        c1_clean = ip.structural_certificate(ip.atomize(noisy.insts, pos), layout.supports(), pad)['n_violations']
        res, ind = _inject(f_strip, harness, cert, [table[s_rec]], tag=2)
        shots += 2
        req = {'a': _raises(lambda: run_stream(f_noisy, harness, 2, 0, expected_sha=noisy.sha256), StreamFingerprintError),
               'b_C1_record_partition': c1.get('annotation_references_foreign_records', 0) + c1.get('detector_tag_mismatch', 0) > 0
               and c1_clean == 0,
               'applied': res['unapplied'] == 0 and bool(res['meas'][s_rec, 0]) and not bool(res['meas'][r, 0]),
               'c_detects_expected_detector': ind['mismatched_detectors'] == [j] and bool(ind['per_shot_detector_mismatch'][0])
               and not ind['per_shot_detector_mismatch'][1]}
        rows['R2_alias_other_ic_record'] = {'detector': j, 'record': r, 'alias': s_rec, 'required': req, 'C1_violations': c1,
                                            'search_failed': False, 'misses': sum(1 for v in req.values() if not v)}
    # R3a: ownership / meas_positions of IC 0 and IC 1 exchanged in the harness (circuit unchanged)
    sw = dict(harness, masks=[harness['masks'][1], harness['masks'][0]] + harness['masks'][2:],
              meas_positions=[harness['meas_positions'][1], harness['meas_positions'][0]] + harness['meas_positions'][2:])
    cands = [table[r] for r in cert['meas_positions'][0] if _single(table, r)][:256]
    res, ind = _inject(strip, harness, cert, cands, expected_sha=strip.sha256, cert_guard=cert, tag=3)
    shots += len(cands) + 1
    want = np.array([False, True, True, True])
    s_hit = next((s for s in range(len(cands)) if (ind['cert_pass'][:, s] == want).all()), None)
    if s_hit is None:
        rows['R3a_swap_ownership'] = {'search_failed': True, 'misses': 1}
    else:
        r2, i2 = _inject(strip, sw, cert, [cands[s_hit]], tag=4)
        shots += 2
        req = {'d_mapping_guard': _raises(lambda: run_stream(strip, sw, 2, 0, cert=cert), MappingGuardError),
               'applied': r2['unapplied'] == 0,
               'c_detects_expected_ics': i2['mismatched_ics'] == [0, 1] and bool(i2['per_shot_pass_mismatch'][0])
               and not i2['per_shot_pass_mismatch'][1] and (r2['pass'][:, 0] == [True, False, True, True]).all()
               and i2['detector_mismatch_shots'] == 0}
        rows['R3a_swap_ownership'] = {'record': cands[s_hit]['r'], 'cert_pattern': '0111', 'harness_pattern': '1011', 'required': req,
                                      'search_failed': False, 'misses': sum(1 for v in req.values() if not v)}
    # R3b: mask of IC 0 off by one; success = the two OR results differ on the certified circuit
    n_det = len(A)
    m0 = list(harness['masks'][0])
    m0s = sorted({i + 1 for i in m0 if i + 1 < n_det})
    sh = dict(harness, masks=[m0s] + harness['masks'][1:])
    cands = [table[r] for r in range(len(table)) if _single(table, r)][:1024]
    res, ind = _inject(strip, harness, cert, cands, expected_sha=strip.sha256, cert_guard=cert, tag=5)
    shots += len(cands) + 1
    dc = ind['d_cert']
    s_hit = next((s for s in range(len(cands)) if bool(dc[m0, s].any()) != bool(dc[m0s, s].any())), None)
    if s_hit is None:
        rows['R3b_mask_off_by_one'] = {'search_failed': True, 'misses': 1}
    else:
        r2, i2 = _inject(strip, sh, cert, [cands[s_hit]], tag=6)
        shots += 2
        req = {'d_mapping_guard': _raises(lambda: run_stream(strip, sh, 2, 0, cert=cert), MappingGuardError),
               'applied': r2['unapplied'] == 0,
               'c_detects_expected_ic': 0 in i2['mismatched_ics'] and bool(i2['per_shot_pass_mismatch'][0])
               and not i2['per_shot_pass_mismatch'][1]}
        rows['R3b_mask_off_by_one'] = {'record': cands[s_hit]['r'], 'required': req, 'search_failed': False,
                                       'misses': sum(1 for v in req.values() if not v)}
    rec_shift('single0', 'R4_single_rec_r_to_r-1')
    after = {k: cert_digest(cell_harness(store, d, cell, k)[1]) for k in STREAMS}
    fx = record_fixture()
    shots += fx['shots']
    misses = sum(r['misses'] for r in rows.values()) + (0 if fx['ok'] else 1) + (0 if after == before else 1)
    return {'rows': rows, 'fixture': fx, 'cert_unchanged': after == before, 'misses': misses,
            'search_failures': sum(1 for r in rows.values() if r.get('search_failed')), 'circuit_shots': shots}


# ── statistics (Q6 / Q7) ──────────────────────────────────────────────────

def wilson(x: int, n: int, z: float = Z95) -> list[float] | None:
    if n <= 0:
        return None
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if x == 0 else max(0.0, centre - half)
    hi = 1.0 if x == n else min(1.0, centre + half)
    return [lo, hi]


def newcombe(x1: int, n1: int, x2: int, n2: int, z: float = Z95) -> list[float]:
    """Newcombe hybrid score interval for p1 - p2."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1, z)
    l2, u2 = wilson(x2, n2, z)
    d = p1 - p2
    return [d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]


def fisher_p(table: Sequence[Sequence[int]]) -> float:
    from scipy.stats import fisher_exact
    return float(fisher_exact([[int(table[0][0]), int(table[0][1])], [int(table[1][0]), int(table[1][1])]],
                              alternative='two-sided').pvalue)


def fisher_exact_fraction(table) -> Fraction:
    """Exact two-sided Fisher p (sum of hypergeometric probabilities <= the observed one), for fixtures."""
    (a, b), (c, d) = table
    r1, c1, n = a + b, a + c, a + b + c + d
    tot = math.comb(n, c1)
    pmf = {x: Fraction(math.comb(r1, x) * math.comb(n - r1, c1 - x), tot) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1)}
    return sum((v for v in pmf.values() if v <= pmf[a]), Fraction(0))


def holm(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def bits(p: int) -> list[int]:
    return [(p >> c) & 1 for c in range(N_IC)]


def column_sums(O: Sequence[int]) -> list[int]:
    return [sum(O[p] for p in range(16) if (p >> c) & 1) for c in range(N_IC)]


def x2_weights(k: Sequence[int], n: int) -> list[int]:
    """W_p = L / M_p for M_p > 0 (0 otherwise); M_p = prod_c (k_c or n - k_c), L = lcm of the positive M_p."""
    M = [math.prod(k[c] if b else n - k[c] for c, b in enumerate(bits(p))) for p in range(16)]
    pos = [m for m in M if m > 0]
    L = math.lcm(*pos) if pos else 1
    return [L // m if m > 0 else 0 for m in M]


def x2_integer(O: Sequence[int], W: Sequence[int]) -> int:
    return sum(int(O[p]) ** 2 * W[p] for p in range(16) if W[p])


def dp_integer(O: Sequence[int], k: Sequence[int], n: int) -> int:
    return abs(int(O[0]) * n ** 3 - math.prod(n - kc for kc in k))


def x2_value(O: Sequence[int]) -> float | None:
    n = sum(O)
    k = column_sums(O)
    out = 0.0
    for p in range(16):
        M = math.prod(k[c] if b else n - k[c] for c, b in enumerate(bits(p)))
        if M > 0:
            E = M / n ** 3
            out += (O[p] - E) ** 2 / E
    return out


def conditional_constant(k: Sequence[int], n: int) -> dict[str, bool]:
    nonconst = sum(1 for kc in k if 0 < kc < n)
    return {'X2': nonconst <= 1, 'D_P': any(kc == n for kc in k) or nonconst <= 1}


def sample_tables(k: Sequence[int], n: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """(B, 16) pattern tables with the observed column sums, columns independent and uniform (sequential
    hypergeometric).  Constant columns come out fixed."""
    cells = np.full((B, 1), n, dtype=np.int64)
    for c in range(N_IC):
        width = cells.shape[1]
        new = np.zeros((B, 2 * width), dtype=np.int64)
        remaining = np.full(B, int(k[c]), dtype=np.int64)
        rest = cells.sum(axis=1)
        for idx in range(width):
            size = cells[:, idx]
            rest = rest - size
            ones = np.zeros(B, dtype=np.int64)
            take_all = rest == 0
            ones[take_all] = remaining[take_all]
            draw = (~take_all) & (size > 0) & (remaining > 0)
            if draw.any():
                ones[draw] = rng.hypergeometric(size[draw], rest[draw], remaining[draw])
            remaining = remaining - ones
            new[:, idx] = size - ones
            new[:, idx + width] = ones
        cells = new
    return cells


def randomization_test(O: Sequence[int], B: int, rng: np.random.Generator) -> dict[str, Any]:
    n = int(sum(O))
    k = column_sums(O)
    W = x2_weights(k, n)
    T_x2 = x2_integer(O, W)
    T_dp = dp_integer(O, k, n)
    tab = sample_tables(k, n, B, rng)
    for c in range(N_IC):
        if not (tab[:, [p for p in range(16) if (p >> c) & 1]].sum(axis=1) == k[c]).all():
            raise AssertionError('randomised tables lost the observed marginals')
    Oo = tab.astype(object)
    Wo = np.array(W, dtype=object)
    s_x2 = (Oo * Oo * Wo).sum(axis=1)
    base = math.prod(n - kc for kc in k)
    s_dp = np.abs(Oo[:, 0] * (n ** 3) - base)
    ge_x2 = int(sum(1 for v in s_x2 if v >= T_x2))
    ge_dp = int(sum(1 for v in s_dp if v >= T_dp))
    const = conditional_constant(k, n)
    return {'p_X2': (1 + ge_x2) / (B + 1), 'p_D_P': (1 + ge_dp) / (B + 1), 'B': B, 'ge_X2': ge_x2, 'ge_D_P': ge_dp,
            'S_X2': str(T_x2), 'S_D_P': str(T_dp), 'conditional_constant': const, 'column_sums': k, 'n': n}


def exact_randomization(O: Sequence[int]) -> dict[str, Any]:
    """Exact conditional p values (Fraction) by enumerating every arrangement of the non-constant columns, with the
    first non-constant column fixed (the table law is invariant under joint row permutations)."""
    n = int(sum(O))
    k = column_sums(O)
    W = x2_weights(k, n)
    T_x2, T_dp = x2_integer(O, W), dp_integer(O, k, n)
    nonconst = [c for c in range(N_IC) if 0 < k[c] < n]
    fixed = {c: [1 if k[c] == n else 0] * n for c in range(N_IC) if c not in nonconst}
    choices = []
    for j, c in enumerate(nonconst):
        if j == 0:
            choices.append([tuple(range(k[c]))])
        else:
            choices.append(list(itertools.combinations(range(n), k[c])))
    tot = ge_x2 = ge_dp = 0
    for combo in itertools.product(*choices):
        cols = dict(fixed)
        for c, ones in zip(nonconst, combo):
            col = [0] * n
            for i in ones:
                col[i] = 1
            cols[c] = col
        T = [0] * 16
        for i in range(n):
            T[sum(cols[c][i] << c for c in range(N_IC))] += 1
        tot += 1
        ge_x2 += x2_integer(T, W) >= T_x2
        ge_dp += dp_integer(T, k, n) >= T_dp
    return {'p_X2': Fraction(ge_x2, tot), 'p_D_P': Fraction(ge_dp, tot), 'arrangements': tot,
            'conditional_constant': conditional_constant(k, n), 'S_X2': T_x2, 'S_D_P': T_dp}


def table_from_rows(rows: Sequence[str]) -> list[int]:
    """Rows written c0 c1 c2 c3 ('1' = pass) -> 16-pattern counts (pattern bit c = column c)."""
    O = [0] * 16
    for r in rows:
        O[sum(int(ch) << c for c, ch in enumerate(r))] += 1
    return O


def pair_stats(O: Sequence[int], i: int, j: int) -> dict[str, Any]:
    n = sum(O)
    n11 = sum(O[p] for p in range(16) if (p >> i) & 1 and (p >> j) & 1)
    n1_ = sum(O[p] for p in range(16) if (p >> i) & 1)
    n_1 = sum(O[p] for p in range(16) if (p >> j) & 1)
    cells = {(1, 1): n11, (1, 0): n1_ - n11, (0, 1): n_1 - n11, (0, 0): n - n1_ - n_1 + n11}
    pi, pj, pij = Fraction(n1_, n), Fraction(n_1, n), Fraction(n11, n)
    delta = pij - pi * pj
    var = sum(cnt * (xi * xj - pij - pj * (xi - pi) - pi * (xj - pj)) ** 2 for (xi, xj), cnt in cells.items()) / n
    se = math.sqrt(var / n)
    den = pi * (1 - pi) * pj * (1 - pj)
    table = [[cells[(1, 1)], cells[(1, 0)]], [cells[(0, 1)], cells[(0, 0)]]]
    return {'i': i, 'j': j, 'n': n, 'table': table, 'pi_i': float(pi), 'pi_j': float(pj), 'pi_ij': float(pij),
            'delta': float(delta), 'se': se, 'wald': [float(delta) - Z95 * se, float(delta) + Z95 * se] if se > 0 else None,
            'phi': float(delta) / math.sqrt(den) if den > 0 else None, 'sparse': min(cells.values()) < 5,
            'mde': mde_delta_ij(float(pi), float(pj), n)}


def dp_stats(O: Sequence[int]) -> dict[str, Any]:
    n = sum(O)
    k = column_sums(O)
    pis = [Fraction(kc, n) for kc in k]
    a = 1 - Fraction(O[0], n)
    g = 1 - math.prod(1 - x for x in pis)
    grad = [math.prod(1 - pis[m] for m in range(N_IC) if m != c) for c in range(N_IC)]
    var = Fraction(0)
    for p in range(16):
        if O[p]:
            psi = (int(p != 0) - a) - sum(grad[c] * (bits(p)[c] - pis[c]) for c in range(N_IC))
            var += O[p] * psi * psi
    var /= n
    se = math.sqrt(var / n)
    D = a - g
    return {'a': float(a), 'product_prediction': float(g), 'value': float(D), 'se': se,
            'wald': [float(D) - Z95 * se, float(D) + Z95 * se] if se > 0 else None,
            'sparse': min(O[0], n - O[0]) < 5}


def ds_stats(a_count: int, n_P: int, x_S: Sequence[int], n_S: Sequence[int]) -> dict[str, Any]:
    a = a_count / n_P
    pis = [x / m for x, m in zip(x_S, n_S)]
    g = 1 - math.prod(1 - x for x in pis)
    var = a * (1 - a) / n_P + sum(math.prod(1 - pis[m] for m in range(N_IC) if m != c) ** 2 * pis[c] * (1 - pis[c]) / n_S[c]
                                  for c in range(N_IC))
    se = math.sqrt(var)
    D = a - g
    return {'value': D, 'product_prediction_single': g, 'se': se, 'wald': [D - Z95 * se, D + Z95 * se] if se > 0 else None,
            'sparse': min(a_count, n_P - a_count) < 5 or any(min(x, m - x) < 5 for x, m in zip(x_S, n_S))}


def passing_ic_stats(O: Sequence[int]) -> dict[str, Any]:
    n = sum(O)
    m = Fraction(sum(O[p] * sum(bits(p)) for p in range(16)), n)
    var = sum(O[p] * (sum(bits(p)) - m) ** 2 for p in range(16)) / n
    se = math.sqrt(var / n)
    return {'mean': float(m), 'se': se, 'wald': [float(m) - Z95 * se, float(m) + Z95 * se] if se > 0 else None}


def mde_Delta(pS: float, nP: int, nS: int) -> float | None:
    if pS <= 0 or pS >= 1:
        return None
    return (Z_MDE + Z_POWER) * math.sqrt(pS * (1 - pS) * (1 / nP + 1 / nS))


def mde_delta_ij(pi: float, pj: float, n: int) -> float | None:
    if min(pi, pj) <= 0 or max(pi, pj) >= 1:
        return None
    return (Z_MDE + Z_POWER) * math.sqrt(pi * (1 - pi) * pj * (1 - pj) / n)


def cost_per_output(C: float, x: int, n: int) -> dict[str, Any]:
    """C / a with the inverted Wilson interval [C / U, C / L]; a = 0: point undefined; L = 0: unbounded (None)."""
    lo, hi = wilson(x, n)
    return {'point': C * n / x if x else None, 'interval': [C / hi if hi > 0 else None, C / lo if lo > 0 else None]}


def cost_per_passing_ic(C: float, m: dict[str, Any]) -> dict[str, Any]:
    if m['mean'] <= 0:
        return {'point': None, 'interval': None}
    if m['wald'] is None:
        return {'point': C / m['mean'], 'interval': None}
    lo, hi = m['wald']
    return {'point': C / m['mean'], 'interval': [C / hi if hi > 0 else None, C / lo if lo > 0 else None]}


# ── aggregation and outputs (Q6-Q8 / Q10) ─────────────────────────────────

def cell_counts(store: Store, approved: dict, d: int, pi: int) -> dict[int, dict[str, Any]]:
    out = {}
    for s in store.seeds:
        gid = approved[('analysis', d, pi, s)]
        root = gen_dir(store, gid)
        O = [0] * 16
        xs, ns = [0] * N_IC, [0] * N_IC
        for b in range(store.n_batches):
            pat = npy_load((root / 'packed' / f'b{b:02d}.npy').read_bytes())
            decode('packed', pat, store.batch_shots)
            O = [o + int(v) for o, v in zip(O, np.bincount(pat, minlength=16))]
            for c in range(N_IC):
                sp = read_batch(root / f'single{c}' / f'b{b:02d}.npy', f'single{c}', store.batch_shots)
                xs[c] += int(sp.sum())
                ns[c] += sp.shape[1]
        out[s] = {'patterns': O, 'single_pass': xs, 'single_n': ns, 'generation': gid}
    return out


def cell_statistics(store: Store, d: int, pi: int, counts: dict[int, dict[str, Any]], cost: dict[str, Any]) -> dict[str, Any]:
    O = [sum(counts[s]['patterns'][p] for s in counts) for p in range(16)]
    xS = [sum(counts[s]['single_pass'][c] for s in counts) for c in range(N_IC)]
    nS = [sum(counts[s]['single_n'][c] for s in counts) for c in range(N_IC)]
    n = sum(O)
    k = column_sums(O)
    marg = []
    for c in range(N_IC):
        fail_P, fail_S = n - k[c], nS[c] - xS[c]
        marg.append({'ic': c, 'packed': {'x': k[c], 'n': n, 'pi': k[c] / n, 'wilson': wilson(k[c], n)},
                     'single': {'x': xS[c], 'n': nS[c], 'pi': xS[c] / nS[c], 'wilson': wilson(xS[c], nS[c])},
                     'Delta': {'value': k[c] / n - xS[c] / nS[c], 'newcombe': newcombe(k[c], n, xS[c], nS[c]),
                               'fisher_p': fisher_p([[k[c], fail_P], [xS[c], fail_S]]), 'mde': mde_Delta(xS[c] / nS[c], n, nS[c]),
                               'sparse': min(k[c], fail_P, xS[c], fail_S) < 5}})
    pairs = []
    for i, j in itertools.combinations(range(N_IC), 2):
        ps = pair_stats(O, i, j)
        ps['fisher_p'] = fisher_p(ps['table'])
        pairs.append(ps)
    a_count = n - O[0]
    rt = randomization_test(O, B_RANDOMIZATION, rng_for(tuple(store.rand_prefix) + (d, pi)))
    dP = dp_stats(O)
    dP.update(p_randomization=rt['p_D_P'], conditional_constant=rt['conditional_constant']['D_P'], S_int=rt['S_D_P'])
    m = passing_ic_stats(O)
    C = cost['C_per_attempt']
    per_seed = {}
    for s, cs in counts.items():
        Os = cs['patterns']
        ns_ = sum(Os)
        ks = column_sums(Os)
        per_seed[str(s)] = {'generation': cs['generation'], 'n': ns_, 'patterns': Os,
                            'pi_packed': [x / ns_ for x in ks], 'pi_single': [x / m_ for x, m_ in zip(cs['single_pass'], cs['single_n'])],
                            'any_pass': 1 - Os[0] / ns_,
                            'delta': {f'{i}{j}': pair_stats(Os, i, j)['delta'] for i, j in itertools.combinations(range(N_IC), 2)}}
    return {'dcolor': d, 'p_index': pi, 'noise': NOISES[pi], 'n_packed': n, 'n_single': nS, 'patterns': O,
            'pattern_labels': ['IC pass bits c0..c3 = ' + ''.join(str(b) for b in bits(p)) for p in range(16)],
            'marginals': marg, 'pairwise': pairs,
            'any_pass': {'x': a_count, 'n': n, 'a': a_count / n, 'wilson': wilson(a_count, n),
                         'product_prediction_packed': dP['product_prediction'], 'D_P': dP,
                         'D_S': ds_stats(a_count, n, xS, nS)},
            'X2': {'value': x2_value(O), 'S_int': rt['S_X2'], 'p_randomization': rt['p_X2'],
                   'conditional_constant': rt['conditional_constant']['X2'],
                   'reference': 'conditional randomisation only (no chi-square reference distribution, no pooling)'},
            'randomization': {k_: rt[k_] for k_ in ('B', 'ge_X2', 'ge_D_P', 'column_sums', 'n')}
            | {'key': list(store.rand_prefix) + [d, pi]},
            'passing_ics': m,
            'cost': {'C_per_attempt': C, 'per_any_pass': cost_per_output(C, a_count, n), 'per_passing_ic': cost_per_passing_ic(C, m),
                     'K_c': [cost['rows'][str(c)]['K'] for c in range(N_IC)], 'n_blocks': cost['n_blocks'],
                     'reserved_sites': cost['reserved_sites'], 'reserved_site_blocks': cost['reserved_site_blocks'],
                     'single_per_pass': [cost_per_output(cost['rows'][str(c)]['K'], xS[c], nS[c]) for c in range(N_IC)],
                     'convention': COST_CONVENTION},
            'per_seed': per_seed}


def shot_accounting(store: Store, approved: dict) -> dict[str, Any]:
    gens = scan_generations(store)
    stored = collections.Counter()
    excluded = []
    for e in load_excluded(store):
        n = 0
        root = gens.get(e['generation'])
        if root is not None:
            n, _ = inventory_shots(store, e['generation'], batch_inventory(root))
        excluded.append({'generation': e['generation'], 'attempt': e['attempt'], 'recorded_shots': e['shots'], 'recounted_shots': n,
                         'reason': e['reason']})
    other = 0
    for gid, root in gens.items():
        if gid in approved.values() or any(e['generation'] == gid for e in excluded):
            continue
        other += inventory_shots(store, gid, batch_inventory(root))[0]
    for (kind, d, pi, s), gid in approved.items():
        stored[kind] += inventory_shots(store, gid, batch_inventory(gens[gid]))[0]
    zero = 0
    for d in store.dcolors:
        z = store.path(f'zero_control_d{d}.json')
        if z.exists():
            zero += sum(r['shots'] for r in json.loads(z.read_text())['rows'].values())
    exc = sum(e['recounted_shots'] for e in excluded)
    return {'analysis_stored': stored['analysis'], 'pilot_stored': stored['pilot'], 'zero_control_stored': zero,
            'excluded_stored': exc, 'excluded': excluded, 'unapproved_unexcluded_stored': other,
            'stored_total_approved': stored['analysis'] + stored['pilot'] + zero,
            'stored_total_including_excluded': stored['analysis'] + stored['pilot'] + zero + exc + other,
            'replay_per_verification_run': len(store.dcolors) * len(store.p_indices) * len(STREAMS) * store.batch_shots,
            'replay_note': 'pre-registered batch-0 replay of the 30 seed-0 streams (subset of the full replay); not stored',
            'full_replay_per_verification_run': stored['analysis'] + stored['pilot'],
            'full_replay_note': 'every approved analysis and pilot batch re-generated by raw verification, aggregation and '
                                'attestation; not stored',
            'randomization_replicate_tables': B_RANDOMIZATION * len(store.dcolors) * len(store.p_indices),
            'randomization_note': 'contingency tables, not circuit shots',
            'verification_circuit_shots_note': 'every simulated shot is booked by category in SHOT_LEDGER; each verification '
                                               'report lists its own circuit shots (production / harness paths, historical '
                                               'helpers, fixtures, injections, tiny stores, zero-control re-runs, replays)',
            'shots_per_stream_per_seed': store.batch_shots * store.n_batches,
            'metadata_note': 'metric metadata shots=102400 / seed=0 means shots per stream per seed with seeds 0..2; '
                             'it is not the number of Monte Carlo trials'}


def aggregate(store: Store = STORE) -> dict[str, Any]:
    """Statistics of the approved raw data; refuses (nothing is written by ``write_outputs``) unless the full raw
    verification (identity, inventories, digests, keys, provenance, full replay with the independent path) and the
    p = 0 controls are clean."""
    if verify_preregistration_file(store):
        raise RegistrationError('pre-registration invalid')
    raw = verify_raw(store, replay='full')
    zp = []
    for d in store.dcolors:
        z = store.path(f'zero_control_d{d}.json')
        zp += zero_control_problems(store, d, json.loads(z.read_text())) if z.exists() else [f'zero_control_d{d}.json missing']
    if raw['problems'] or zp:
        raise IntegrityError(f'raw data fail verification; nothing aggregated: {(raw["problems"] + zp)[:5]}')
    approved, probs = approved_generations(store)
    need = [('analysis', d, pi, s) for d in store.dcolors for pi in store.p_indices for s in store.seeds]
    if any(k not in approved for k in need):
        raise RegistrationError(f'analysis generations incomplete: {probs[:4]}')
    cells, tests = [], []
    costs = {}
    for d in store.dcolors:
        costs[d] = load_fingerprints(store, d)['cost']
        for pi in store.p_indices:
            cs = cell_statistics(store, d, pi, cell_counts(store, approved, d, pi), costs[d])
            cid = f'd{d}/p{NOISES[pi]}'
            for mrow in cs['marginals']:
                tests.append({'id': f'{cid}/Delta{mrow["ic"]}', 'p': mrow['Delta']['fisher_p'], 'method': 'Fisher exact two-sided'})
            for pr in cs['pairwise']:
                tests.append({'id': f'{cid}/delta{pr["i"]}{pr["j"]}', 'p': pr['fisher_p'], 'method': 'Fisher exact two-sided'})
            tests.append({'id': f'{cid}/X2', 'p': cs['X2']['p_randomization'], 'method': 'conditional randomisation, upper tail'})
            tests.append({'id': f'{cid}/D_P', 'p': cs['any_pass']['D_P']['p_randomization'], 'method': 'conditional randomisation, two-sided'})
            cells.append(cs)
    adj = holm([t['p'] for t in tests])
    for t, a in zip(tests, adj):
        t['holm_adjusted'] = a
        t['flag'] = a <= ALPHA
    flags = [t['id'] for t in tests if t['flag']]
    pilot = {}
    for d in store.dcolors:
        gid = approved.get(('pilot', d, None, None))
        if gid is not None:
            doc = json.loads((gen_dir(store, gid) / 'generation.json').read_text())
            pilot[str(d)] = {'generation': gid, 'shots': doc['shots_total'], 'aggregated': False}
    return {'preregistration_sha256': preregistration_sha(), 'alpha': ALPHA, 'family_size': len(tests),
            'family_size_registered': store.family_size, 'B': B_RANDOMIZATION,
            'event': EVENT_LABEL, 'not_certified': NOT_CERTIFIED, 'cost_convention': COST_CONVENTION,
            'primary_evidence': 'deterministic C0-C3 certificate of _ic_internal_packing; this Monte Carlo is a diagnostic',
            'cells': cells, 'tests': tests, 'holm_flags': flags, 'interpretation_stopped': bool(flags),
            'interpretation_rule': PREREGISTRATION['tests']['interpretation'],
            'shots': shot_accounting(store, approved), 'pilot': pilot, 'approval_problems': probs,
            'costs': {str(d): {k: v for k, v in c.items() if k != 'rows'} | {'K_c': [c['rows'][str(i)]['K'] for i in range(N_IC)]}
                      for d, c in costs.items()},
            'versions': versions(), 'generated_at': now()}


def _f(x, nd=6) -> str:
    if x is None:
        return 'n/a'
    if isinstance(x, float):
        return f'{x:.{nd}g}'
    return str(x)


def _iv(iv, nd=6) -> str:
    if iv is None:
        return 'undefined'
    return '[' + ', '.join('unbounded' if v is None else _f(v, nd) for v in iv) + ']'


def render_tsv(agg: dict[str, Any]) -> str:
    head = ['dcolor', 'noise', 'quantity', 'ic', 'value', 'ci_low', 'ci_high', 'x', 'n', 'p_value', 'holm_adjusted', 'flag']
    lines = ['\t'.join(head)]
    tmap = {t['id']: t for t in agg['tests']}

    def row(cs, q, ic, val, iv, x='', n='', tid=None):
        t = tmap.get(tid) if tid else None
        lo, hi = (iv or [None, None])
        lines.append('\t'.join(map(str, [cs['dcolor'], cs['noise'], q, ic, _f(val, 10), _f(lo, 10), _f(hi, 10), x, n,
                                         _f(t['p'], 10) if t else '', _f(t['holm_adjusted'], 10) if t else '',
                                         (int(t['flag']) if t else '')])))
    for cs in agg['cells']:
        cid = f'd{cs["dcolor"]}/p{cs["noise"]}'
        for m in cs['marginals']:
            row(cs, 'pi_packed', m['ic'], m['packed']['pi'], m['packed']['wilson'], m['packed']['x'], m['packed']['n'])
            row(cs, 'pi_single', m['ic'], m['single']['pi'], m['single']['wilson'], m['single']['x'], m['single']['n'])
            row(cs, 'Delta', m['ic'], m['Delta']['value'], m['Delta']['newcombe'], tid=f'{cid}/Delta{m["ic"]}')
        for pr in cs['pairwise']:
            row(cs, 'delta', f'{pr["i"]}{pr["j"]}', pr['delta'], pr['wald'], tid=f'{cid}/delta{pr["i"]}{pr["j"]}')
            row(cs, 'phi', f'{pr["i"]}{pr["j"]}', pr['phi'], None)
        ap = cs['any_pass']
        row(cs, 'any_pass', 'any', ap['a'], ap['wilson'], ap['x'], ap['n'])
        row(cs, 'D_P', 'any', ap['D_P']['value'], ap['D_P']['wald'], tid=f'{cid}/D_P')
        row(cs, 'D_S', 'any', ap['D_S']['value'], ap['D_S']['wald'])
        row(cs, 'X2', 'all', cs['X2']['value'], None, tid=f'{cid}/X2')
        for p in range(16):
            row(cs, 'pattern_count', ''.join(str(b) for b in bits(p)), cs['patterns'][p], None, cs['patterns'][p], cs['n_packed'])
        row(cs, 'cost_per_attempt', 'all', cs['cost']['C_per_attempt'], None)
        row(cs, 'cost_per_any_pass', 'all', cs['cost']['per_any_pass']['point'], cs['cost']['per_any_pass']['interval'])
        row(cs, 'cost_per_passing_ic', 'all', cs['cost']['per_passing_ic']['point'], cs['cost']['per_passing_ic']['interval'])
    return '\n'.join(lines) + '\n'


def render_tables(agg: dict[str, Any]) -> str:
    tmap = {t['id']: t for t in agg['tests']}
    sh = agg['shots']
    L = ['# Internal d3 / d5 IC statistical follow-up: tables', '',
         f'Pre-registration sha256 `{agg["preregistration_sha256"]}`; Holm FWER alpha = {agg["alpha"]} over '
         f'{agg["family_size"]} tests; conditional randomisation B = {agg["B"]}.', '',
         f'Event: {agg["event"]}.', '',
         f'**Holm flags: {len(agg["holm_flags"])}** ' + (f'({", ".join(agg["holm_flags"])}); interpretation stopped and reported.'
                                                        if agg['holm_flags'] else '(none). Non-rejection does not imply independence or equivalence.'),
         '', '## Samples', '',
         '| category | shots | note |', '|---|---|---|',
         f'| analysis (stored, approved) | {sh["analysis_stored"]} | {sh["shots_per_stream_per_seed"]} per stream per seed, seeds 0..2 |',
         f'| p=0 control (stored) | {sh["zero_control_stored"]} | strip streams |',
         f'| pilot (stored, not aggregated) | {sh["pilot_stored"]} | p=1e-3 |',
         f'| excluded generations (stored) | {sh["excluded_stored"]} | {len(sh["excluded"])} generations |',
         f'| stored total (approved) | {sh["stored_total_approved"]} | |',
         f'| replay per verification run (pre-registered batch 0, 30 streams) | {sh["replay_per_verification_run"]} | not stored; '
         f'subset of the full replay |',
         f'| full replay per verification run (every approved batch) | {sh["full_replay_per_verification_run"]} | not stored |',
         f'| randomisation replicate tables | {sh["randomization_replicate_tables"]} | not circuit shots |', '']
    for cs in agg['cells']:
        cid = f'd{cs["dcolor"]}/p{cs["noise"]}'
        L += [f'## d{cs["dcolor"]}, p = {cs["noise"]}', '',
              f'n_packed = {cs["n_packed"]}; n_single = {cs["n_single"]}.', '',
              '| IC | pi packed [Wilson 95%] | pi single [Wilson 95%] | Delta [Newcombe 95%] | Fisher p | Holm p | flag | MDE |',
              '|---|---|---|---|---|---|---|---|']
        for m in cs['marginals']:
            t = tmap[f'{cid}/Delta{m["ic"]}']
            L.append(f'| {m["ic"]} | {_f(m["packed"]["pi"])} {_iv(m["packed"]["wilson"])} | {_f(m["single"]["pi"])} '
                     f'{_iv(m["single"]["wilson"])} | {_f(m["Delta"]["value"])} {_iv(m["Delta"]["newcombe"])} | {_f(t["p"])} | '
                     f'{_f(t["holm_adjusted"])} | {int(t["flag"])} | {_f(m["Delta"]["mde"])} |')
        L += ['', '| pair | delta [Wald 95%] | SE | phi | Fisher p | Holm p | flag | MDE | sparse |', '|---|---|---|---|---|---|---|---|---|']
        for pr in cs['pairwise']:
            t = tmap[f'{cid}/delta{pr["i"]}{pr["j"]}']
            L.append(f'| {pr["i"]}{pr["j"]} | {_f(pr["delta"])} {_iv(pr["wald"])} | {_f(pr["se"])} | {_f(pr["phi"])} | {_f(t["p"])} | '
                     f'{_f(t["holm_adjusted"])} | {int(t["flag"])} | {_f(pr["mde"])} | {int(pr["sparse"])} |')
        ap = cs['any_pass']
        tx, td = tmap[f'{cid}/X2'], tmap[f'{cid}/D_P']
        L += ['', f'- any-pass a = {_f(ap["a"])} {_iv(ap["wilson"])}; packed product prediction 1 - prod(1 - pi_c) = '
                  f'{_f(ap["product_prediction_packed"])}; single product prediction = {_f(ap["D_S"]["product_prediction_single"])}',
              f'- D^P = {_f(ap["D_P"]["value"])} {_iv(ap["D_P"]["wald"])}{" (sparse: Wald approximate)" if ap["D_P"]["sparse"] else ""}; '
              f'randomisation p = {_f(td["p"])}, Holm {_f(td["holm_adjusted"])}, '
              f'flag {int(td["flag"])}, conditional constant {int(ap["D_P"]["conditional_constant"])}; all-fail count N_0000 = {cs["patterns"][0]}',
              f'- D^S = {_f(ap["D_S"]["value"])} {_iv(ap["D_S"]["wald"])}{" (sparse: Wald approximate)" if ap["D_S"]["sparse"] else ""} '
              f'(outside the family)',
              f'- X^2 = {_f(cs["X2"]["value"])}; randomisation p (upper tail) = {_f(tx["p"])}, Holm {_f(tx["holm_adjusted"])}, '
              f'flag {int(tx["flag"])}, conditional constant {int(cs["X2"]["conditional_constant"])}',
              f'- passing ICs per attempt m = {_f(cs["passing_ics"]["mean"])} {_iv(cs["passing_ics"]["wald"])}',
              f'- cost per attempt C = {cs["cost"]["C_per_attempt"]} qubit x TICK-block (K_c = {cs["cost"]["K_c"]}, '
              f'{cs["cost"]["n_blocks"]} blocks); per any-pass {_f(cs["cost"]["per_any_pass"]["point"])} '
              f'{_iv(cs["cost"]["per_any_pass"]["interval"])}; per passing IC {_f(cs["cost"]["per_passing_ic"]["point"])} '
              f'{_iv(cs["cost"]["per_passing_ic"]["interval"])}; reserved {cs["cost"]["reserved_sites"]} sites '
              f'({cs["cost"]["reserved_site_blocks"]} site x block, reservation only)', '',
              '| pattern c0c1c2c3 | ' + ' | '.join(''.join(str(b) for b in bits(p)) for p in range(16)) + ' |',
              '|---|' + '---|' * 16,
              '| count | ' + ' | '.join(str(x) for x in cs['patterns']) + ' |', '',
              '| seed | n | pi packed | pi single | any-pass |', '|---|---|---|---|---|']
        for s, ps in cs['per_seed'].items():
            L.append(f'| {s} | {ps["n"]} | {", ".join(_f(x, 5) for x in ps["pi_packed"])} | {", ".join(_f(x, 5) for x in ps["pi_single"])} | '
                     f'{_f(ps["any_pass"], 5)} |')
        L.append('')
    L += ['Per-seed values are descriptive only.  Intervals are individual 95% intervals, not simultaneous.', '']
    return '\n'.join(L)


def _svg_panels(agg, title: str, items_fn, ylabel: str) -> str:
    cells = agg['cells']
    ds = sorted({c['dcolor'] for c in cells})
    ps = sorted({c['noise'] for c in cells})
    pw, ph, ml, mt = 300, 210, 60, 30
    W, H = ml + pw * len(ps) + 20, mt + ph * len(ds) + 70
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="sans-serif">',
           f'<text x="{ml}" y="18" font-size="14">{title}</text>']
    for r, d in enumerate(ds):
        for k, p in enumerate(ps):
            cs = next(c for c in cells if c['dcolor'] == d and c['noise'] == p)
            items = items_fn(cs)
            x0, y0 = ml + k * pw, mt + r * ph
            vals = [v for it in items for v in [it['v']] + list(it['iv'] or []) if v is not None] + list(items[0].get('ref', []))
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-12:
                lo, hi = lo - 1e-3, hi + 1e-3
            pad = 0.1 * (hi - lo)
            lo, hi = lo - pad, hi + pad

            def Y(v):
                return round(y0 + 20 + (hi - v) / (hi - lo) * (ph - 60), 2)
            out.append(f'<rect x="{x0 + 10}" y="{y0 + 20}" width="{pw - 30}" height="{ph - 60}" fill="none" stroke="#999"/>')
            out.append(f'<text x="{x0 + 14}" y="{y0 + 14}" font-size="12">d{d}, p={p}</text>')
            for v in (lo + pad, (lo + hi) / 2, hi - pad):
                out.append(f'<text x="{x0 - 50}" y="{Y(v) + 4}" font-size="9">{v:.5g}</text>')
            for rv in items[0].get('ref', []):
                out.append(f'<line x1="{x0 + 10}" x2="{x0 + pw - 20}" y1="{Y(rv)}" y2="{Y(rv)}" stroke="#bbb" stroke-dasharray="4 3"/>')
            n = len(items)
            for i, it in enumerate(items):
                x = round(x0 + 20 + (i + 0.5) * (pw - 50) / n, 2)
                col = it['col']
                if it['iv'] is not None:
                    a, b = it['iv']
                    b_ = hi if b is None else b
                    out.append(f'<line x1="{x}" x2="{x}" y1="{Y(a)}" y2="{Y(b_)}" stroke="{col}"/>')
                if it['shape'] == 'o':
                    out.append(f'<circle cx="{x}" cy="{Y(it["v"])}" r="3" fill="{col}"/>')
                else:
                    out.append(f'<rect x="{x - 3}" y="{Y(it["v"]) - 3}" width="6" height="6" fill="none" stroke="{col}"/>')
                out.append(f'<text x="{x - 8}" y="{y0 + ph - 26}" font-size="9">{it["label"]}</text>')
    out.append(f'<text x="{ml}" y="{H - 30}" font-size="11">{ylabel}</text>')
    out.append(f'<text x="{ml}" y="{H - 14}" font-size="10">95% individual intervals; model-circuit events; '
               f'Holm flags: {len(agg["holm_flags"])}</text>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'


def render_svg_pass(agg) -> str:
    def items(cs):
        out = []
        for m in cs['marginals']:
            out.append({'v': m['packed']['pi'], 'iv': m['packed']['wilson'], 'col': '#d62728', 'shape': 'o', 'label': f'P{m["ic"]}'})
            out.append({'v': m['single']['pi'], 'iv': m['single']['wilson'], 'col': '#1f77b4', 'shape': 's', 'label': f'S{m["ic"]}'})
        return out
    return _svg_panels(agg, 'IC pass rate: packed (P, filled) vs independent single (S, hollow), Wilson 95%', items,
                       'pass_c = no detector of IC c fired (B_open prefix)')


def render_svg_dependence(agg) -> str:
    def items(cs):
        out = [{'v': pr['delta'], 'iv': pr['wald'], 'col': '#2ca02c', 'shape': 'o', 'label': f'{pr["i"]}{pr["j"]}', 'ref': [0.0]}
               for pr in cs['pairwise']]
        out.append({'v': cs['any_pass']['D_P']['value'], 'iv': cs['any_pass']['D_P']['wald'], 'col': '#9467bd', 'shape': 'o', 'label': 'DP'})
        out.append({'v': cs['any_pass']['D_S']['value'], 'iv': cs['any_pass']['D_S']['wald'], 'col': '#8c564b', 'shape': 's', 'label': 'DS'})
        return out
    return _svg_panels(agg, 'Pairwise dependence delta_ij (Wald 95%) and any-pass differences D^P, D^S', items,
                       'delta_ij = pi_ij - pi_i pi_j (packed); D = a - (1 - prod(1 - pi_c)); dashed: 0')


def render_readme(agg: dict[str, Any]) -> str:
    sh = agg['shots']
    flags = agg['holm_flags']
    return '\n'.join([
        '# Internal d3 / d5 IC statistical follow-up (plan-04)', '',
        'Question: under the declared uniform depolarising model and the four fixed paper IC placements, do the IC pass '
        'events of one packed four-IC execution agree with independently constructed single-IC executions, and what '
        'IC-only yield and activated-qubit x TICK-block cost result?', '',
        '## Status of the evidence', '',
        f'- Primary evidence stays the deterministic C0-C3 certificate (`_ic_internal_packing`, restored byte for byte). '
        'By C0 the packed and single executions are equal in law within the declared model; this Monte Carlo is a '
        'diagnostic for implementation errors, not new physical evidence.',
        f'- Event: {agg["event"]}.',
        '- Not certified: ' + '; '.join(agg['not_certified']) + '.',
        '- No postselection on the B_read end MPP, observables, winner selection or early abort; no distance 15 on an IC.', '',
        '## Statistics', '',
        f'- Holm FWER alpha = {agg["alpha"]} over {agg["family_size"]} pre-registered tests (per (d, p): Delta_c x4 and '
        'delta_ij x6 by Fisher exact two-sided, X^2 upper tail and D^P two-sided by randomisation conditional on the '
        f'observed IC marginals, B = {agg["B"]}); seeds 0..2 pooled, per-seed values descriptive.',
        f'- Holm flags: {len(flags)}' + (f' ({", ".join(flags)}): interpretation is stopped and reported to the user.' if flags
                                          else ' (none).  Non-rejection never implies independence or equivalence.'),
        '- The FWER statement is a probability statement under H0 over the observed sample and the conditional '
        'randomisation, assuming the modelled sampling design (independent runs of the same circuit) and an idealised '
        'PRNG; fixed seeds only make the run reproducible.  Fisher is conservative; the randomisation p has resolution '
        '1 / (B + 1).',
        '- Intervals are individual 95% intervals (Wilson, Newcombe, Wald); D^S and sparse-cell Wald intervals are '
        'approximate; MDE values are approximate; no equivalence test.', '',
        '## Accounting', '',
        f'- {COST_CONVENTION}.',
        '- Reserved area is reported separately (reservation only; padding is never activated by C1).', '',
        '## Samples', '',
        f'- Analysis: {sh["analysis_stored"]} circuit shots stored ({sh["shots_per_stream_per_seed"]} per stream per seed, '
        f'5 streams, seeds 0..2, 2 dcolors x 3 noise strengths).',
        f'- p=0 control: {sh["zero_control_stored"]}; pilot (not aggregated): {sh["pilot_stored"]}; excluded generations: '
        f'{sh["excluded_stored"]}; stored total (approved): {sh["stored_total_approved"]}.',
        f'- Replay (not stored): the pre-registered batch-0 replay of the 30 seed-0 streams ({sh["replay_per_verification_run"]} '
        f'shots) is a subset of the full replay of every approved batch ({sh["full_replay_per_verification_run"]} shots) run by '
        f'raw verification, aggregation and attestation, each with the shot-wise independent path.  Randomisation: '
        f'{sh["randomization_replicate_tables"]} replicate tables (not circuit shots).',
        '- Provenance: `provenance.json` attests, for the current module / sampling source / environment / configuration, '
        'that every approved batch is re-generated byte for byte; module digests recorded by earlier stored data are listed '
        'with their history.  Aggregation refuses unless the full raw verification is clean.',
        f'- {sh["metadata_note"]}.', '',
        '## Files', '',
        '- `preregistration.json` (constants and hash, written before any generation), `config.json`, '
        '`fingerprints_d{3,5}.json` (stream digests, harness mapping, certified baseline A_cert / meas_global / masks, '
        'preconditions, cost ledgers), `stim_streams/`.',
        '- `raw/gen-*/`, `pilot/gen-*/`: immutable batches (`bNN.npy` + manifest with spawn key, stim seed, digests); '
        '`excluded.json`; `zero_control_d{3,5}.json`.',
        '- `aggregate.json`, `summary.tsv` (tab-separated; `.csv` under `code/assets` is a protected pattern), '
        '`tables.md`, `pass_rates.svg`, `dependence.svg`.', '',
        '## Reproduction (configured checks only)', '',
        '- `./collab.sh check pytest-packing --target code/src/cultiv/_ic_internal_stats_run_test.py::test_aggregate`',
        '- `./collab.sh check pytest-packing --target code/src/cultiv/_ic_internal_stats_test.py` (replay, integrity, '
        're-aggregation, negative controls).',
        '- Replay reproduces bits only with the same stim build and SIMD width (`versions` in the fingerprints).', ''])


OUTPUT_FILES = ('aggregate.json', 'summary.tsv', 'tables.md', 'pass_rates.svg', 'dependence.svg', 'README.md')


def render_all(agg: dict[str, Any]) -> dict[str, str]:
    return {'aggregate.json': dumps(agg), 'summary.tsv': render_tsv(agg), 'tables.md': render_tables(agg),
            'pass_rates.svg': render_svg_pass(agg), 'dependence.svg': render_svg_dependence(agg), 'README.md': render_readme(agg)}


def write_outputs(store: Store = STORE) -> dict[str, Any]:
    agg = aggregate(store)
    for name, text in render_all(agg).items():
        write_replace(store.path(name), text.encode())
    return agg


def verify_outputs(store: Store = STORE, fresh: dict[str, Any] | None = None) -> list[str]:
    """Re-aggregation from the approved raw data and namespace 7 only: equal values (volatile fields excluded) and
    byte-identical renders."""
    fresh = fresh if fresh is not None else aggregate(store)
    probs = []
    renders = render_all(fresh)
    for name in OUTPUT_FILES:
        p = store.path(name)
        if not p.exists():
            probs.append(f'{name} missing')
            continue
        if name == 'aggregate.json':
            try:
                stored = json.loads(p.read_text())
            except ValueError as ex:
                probs.append(f'aggregate.json unreadable: {ex}')
                continue
            a, b = strip_volatile(stored), strip_volatile(json.loads(renders[name]))
            if a != b:
                probs.append(f'aggregate.json differs at {next((k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)), None)!r}')
        elif p.read_text() != renders[name]:
            probs.append(f'{name} not reproduced byte for byte')
    return probs
