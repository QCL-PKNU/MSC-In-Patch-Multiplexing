"""Explicit execution proposals and CLI telemetry. Never invokes a model to discover one."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import importlib.util

_spec = importlib.util.spec_from_file_location('collab_optimization', Path(__file__).with_name('optimization.py'))
optimization = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(optimization)


def fingerprint(program, env, root):
    if os.sep in program:
        path = Path(program)
        if not path.is_absolute():
            path = root / path
    else:
        found = shutil.which(program, path=env.get('PATH', os.defpath))
        if not found:
            raise ValueError(f'Missing CLI: {program}')
        path = Path(found)
    path = path.resolve()
    result = subprocess.run([str(path), '--version'], env=env, cwd=root,
                            capture_output=True, text=True, timeout=15)
    if result.returncode or not result.stdout.strip():
        raise ValueError(f'Cannot read CLI version: {program}')
    return {'path': str(path), 'version': result.stdout.strip(),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def proposal(project, options, overrides=None):
    overrides = overrides or {}
    if not isinstance(overrides, dict) or set(overrides) - {
            'models', 'max_cost_usd', 'allow_unknown_cost', 'allow_unverified_codex_model'}:
        raise ValueError('Execution settings: unexpected fields')
    data = {'models': overrides.get('models', project.data['models']),
            'max_cost_usd': overrides.get('max_cost_usd', project.data['max_cost_usd']),
            'allow_unknown_cost': overrides.get('allow_unknown_cost', False),
            'allow_unverified_codex_model': overrides.get('allow_unverified_codex_model', False),
            'limits': dict(options),
            'classification': optimization.classification(options),
            'fast_mode': False,
            'cli': {who: fingerprint(program, project.environment(project.root), project.root)
                    for who, program in project.agents.items()},
            'notice': 'Codex exec JSON currently omits actual model ID and USD cost. Unknown is not zero. '
                      'A cost cap bounds reported costs; Claude also receives --max-budget-usd. '
                      'Claude may report auxiliary helper models separately. No inference is used for discovery.'}
    for name in ("planning_watch", "continuation_watch"):
        if name in project.data:
            data[name] = dict(project.data[name])
    validate_settings(data, complete=False)
    data['sha256'] = canonical_hash(data)
    return data


def validate_settings(data, complete=True):
    for name in ('planning_watch', 'continuation_watch'):
        if name not in data:
            continue
        watch = data[name]
        if (not isinstance(watch, dict) or set(watch) != {'notify_interval'}
                or type(watch['notify_interval']) is not int or watch['notify_interval'] <= 0):
            raise ValueError(f'{name} needs a positive notify_interval')
    if data.get('classification') != optimization.classification(data['limits']) or data.get('fast_mode') is not False:
        raise ValueError('Task classification must match confirmed limits; fast mode is disabled')
    models = data.get('models')
    if not isinstance(models, dict) or set(models) != {'claude', 'codex'}:
        raise ValueError('Both Claude and Codex model settings are required')
    for who, value in models.items():
        if not isinstance(value, dict) or set(value) != {'model', 'effort'}:
            raise ValueError('Each model setting needs model and effort')
        model, effort = value['model'], value['effort']
        if not isinstance(model, str) or not isinstance(effort, str):
            raise ValueError('Model/effort must be strings')
        if complete and (not model or model in {'default', 'best', 'opus', 'sonnet', 'haiku', 'fable', 'opusplan'}):
            raise ValueError('Choose an explicit model ID; unset values and moving aliases are not confirmations')
        if model.startswith('-') or any(c.isspace() for c in model):
            raise ValueError('Invalid model ID')
        efforts = {'low', 'medium', 'high', 'xhigh', 'max'} | ({'ultra'} if who == 'codex' else set())
        if (complete or effort) and effort not in efforts:
            raise ValueError(f'Unsupported effort for {who}')
    cap = data.get('max_cost_usd')
    if cap is not None and (type(cap) not in (float, int) or not math.isfinite(cap) or cap <= 0):
        raise ValueError('Cost limit must be null or a positive finite number')
    for key in ('allow_unknown_cost', 'allow_unverified_codex_model'):
        if type(data.get(key)) is not bool:
            raise ValueError(f'{key} must be boolean')
        if complete and not data[key]:
            raise ValueError(f'{key}=true requires explicit user acknowledgement for this CLI protocol')


def verify_confirmation(data, expected_hash):
    if not data or expected_hash != data.get('sha256'):
        raise ValueError('Execution confirmation must match the displayed proposal hash')
    body = {k: v for k, v in data.items() if k != 'sha256'}
    if canonical_hash(body) != expected_hash:
        raise ValueError('Execution proposal was modified after it was displayed')
    validate_settings(data)


def observed(events, who):
    models, init_models, usages, cost, auxiliary = set(), set(), [], None, {}
    for event in events:
        model = event.get('model')
        if isinstance(model, str):
            models.add(model)
            if event.get('type') == 'system': init_models.add(model)
        # Claude assistant events can expose a provider-remapped primary model.
        message = event.get('message')
        if isinstance(message, dict) and isinstance(message.get('model'), str):
            models.add(message['model'])
        if isinstance(event.get('usage'), dict):
            usages.append(event['usage'])
        if who == 'claude' and event.get('type') == 'result':
            value = event.get('total_cost_usd')
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                cost = value
            auxiliary = event.get('modelUsage', {})
    return {'actual_models': sorted(models), 'reported_cost_usd': cost,
            'init_models': sorted(init_models), 'usage': usages[-1] if usages else None, 'model_usage': auxiliary}


def models_match(who, selected, metadata):
    actual = metadata['actual_models']
    if who != 'claude': return not actual or all(m == selected for m in actual)
    # Claude init includes the explicitly selected context suffix, assistant messages omit it.
    # Keep init exact: selecting the base ID never silently opts into a [1m] variant.
    allowed = {selected}
    if selected.endswith('[1m]'): allowed.add(selected[:-4])
    return metadata['init_models'] == [selected] and all(m in allowed for m in actual)


def usage_records(folder):
    p = Path(folder) / 'usage.json'
    return json.loads(p.read_text()) if p.exists() else []


def record_usage(folder, item):
    items = usage_records(folder)
    items.append(item)
    p = Path(folder) / 'usage.json'
    tmp = p.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def reported_total(folder):
    return sum(item['increment_usd'] for item in cost_breakdown(usage_records(folder))
               if item['increment_usd'] is not None)


def _cumulative_session_key(item):
    """Use only the Claude CLI protocol verified by the 2026-10-13 incident.

    Other versions, missing telemetry, and non-resumed calls remain additive.
    The raw usage records are never rewritten to make a budget check pass.
    """
    cli = item.get('cli') or {}
    sid = item.get('session_id')
    if (item.get('agent') != 'claude' or cli.get('version') != '2.1.287 (Claude Code)'
            or not cli.get('path') or not cli.get('sha256')
            or not optimization.valid_id(sid) or item.get('requested_session_id') != sid):
        return None
    models = item.get('model_usage')
    if not isinstance(models, dict) or not models:
        return None
    amounts = [model.get('costUSD') for model in models.values() if isinstance(model, dict)]
    if (len(amounts) != len(models) or any(type(x) not in (int, float)
            or not math.isfinite(x) or x < 0 for x in amounts)
            or not math.isclose(sum(amounts), item['reported_cost_usd'], rel_tol=1e-9, abs_tol=1e-9)):
        return None
    return (sid, canonical_hash(cli), item.get('requested_model'))


def cost_breakdown(records):
    """Per-call contributions, retaining unknown costs and conservative fallbacks."""
    previous = {}
    result = []
    for item in records:
        raw = item.get('reported_cost_usd')
        if raw is None:
            result.append({'call': item.get('call'), 'reported_usd': None,
                           'increment_usd': None, 'basis': 'unknown'})
            continue
        if type(raw) not in (int, float) or not math.isfinite(raw) or raw < 0:
            raise ValueError('Invalid reported cost in usage records')
        key = _cumulative_session_key(item)
        prior = previous.get(key) if key else None
        amount, basis = raw, 'reported-call-or-unverified-scope'
        if key and item.get('resumed') is True and prior:
            # A reset/decrease or incomplete model ledger must not reduce the cap.
            old_cost, old_models = prior
            new_models = item['model_usage']
            monotonic = (raw >= old_cost and old_models.keys() <= new_models.keys()
                         and all(new_models[name]['costUSD'] >= model['costUSD']
                                 for name, model in old_models.items()))
            if monotonic:
                amount, basis = raw - old_cost, 'verified-claude-session-increment'
            else:
                basis = 'session-counter-reset-conservative'
        elif key:
            basis = 'verified-claude-session-first-observation'
        if key:
            previous[key] = raw, item['model_usage']
        result.append({'call': item.get('call'), 'reported_usd': raw,
                       'increment_usd': amount, 'basis': basis})
    return result
