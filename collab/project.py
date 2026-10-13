#!/usr/bin/env python3
"""Project configuration: validate collab.json and compile deterministic check commands.

Pure stdlib. No shell interpolation, no eval, no network. The controller (runner.py)
imports this module to learn a project's environment and validation checks without any
language- or project-specific hardcoding.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import string
import sys
from zoneinfo import ZoneInfo

SCALARS = ("project", "worktree", "controller_python")
RESERVED = {".git", ".collab", ".worktrees"}
SLUG = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
LIMIT_DEFAULTS = {"max_plan_rounds": 4, "max_code_rounds": 4,
                  "call_timeout": 900, "test_timeout": 300, "wall_timeout": 7200}
TOP_KEYS = {"schema_version", "name", "instructions", "language", "timezone", "environment",
            "shared_paths", "required_paths", "agents", "limits", "checks", "required_checks",
            "models", "max_cost_usd", "protected_paths", "test_patterns", "require_plan_approval",
            "research_paths", "idle_timeout", "review_packet_bytes", "reuse_sessions", "planning_watch", "continuation_watch"}
CHECK_KEYS = {"id", "argv", "cwd", "timeout", "fixed_targets", "target_roots", "isolation"}


class ConfigError(RuntimeError):
    """A rejected or malformed collaboration configuration."""


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


def _positive_int(value, name):
    # json has no int/bool distinction, so reject booleans explicitly.
    _require(type(value) is int and value > 0, f"{name} must be a positive integer")
    return value


def _string(value, name):
    _require(isinstance(value, str) and value != "", f"{name} must be a nonempty string")
    return value


def _string_list(value, name):
    _require(isinstance(value, list), f"{name} must be a list")
    for item in value:
        _string(item, f"{name} entry")
    return list(value)


def _placeholders(text, allowed, name):
    """Only bare {token} for a named scalar is allowed; literal braces use {{ and }}.

    Attribute access, indexing, conversions, format specifiers, nested format fields
    and positional fields are all rejected so a placeholder can never reach an object's
    internals or expand into unexpected text.
    """
    try:
        parsed = list(string.Formatter().parse(text))
    except ValueError as exc:
        raise ConfigError(f"{name}: invalid format string ({exc})") from exc
    for _, field, format_spec, conversion in parsed:
        if field is None:
            continue
        _require(conversion is None, f"{name}: conversions are not allowed ({{{field}!{conversion}}})")
        _require(not format_spec, f"{name}: format specifiers/nested fields are not allowed ({{{field}:...}})")
        _require(field in allowed, f"{name}: unknown or malformed placeholder {{{field}}}")


def _rel_path(value, name, *, allow_dot):
    """A project-relative path with no escape, absolute root, or reserved component."""
    _string(value, name)
    if value == ".":
        _require(allow_dot, f"{name}: '.' is not allowed here")
        return "."
    path = PurePosixPath(value)
    _require(not path.is_absolute(), f"{name}: absolute paths are not allowed ({value})")
    parts = path.parts
    _require(parts and "" not in parts, f"{name}: empty path component ({value})")
    _require(".." not in parts, f"{name}: '..' is not allowed ({value})")
    _require(not (set(parts) & RESERVED), f"{name}: reserved path component ({value})")
    # Return the normalized form so a trailing slash cannot survive into a Git ignore
    # rule that would then fail to ignore a dependency symlink (which is not a directory).
    return str(path)


def _within_root(root, rel):
    if root == ".":
        return True
    try:
        PurePosixPath(rel).relative_to(PurePosixPath(root))
        return True
    except ValueError:
        return False


def _static_target(target, roots, name):
    """Validate a target string without touching the filesystem (planning time)."""
    _require(not target.startswith("-"), f"{name}: targets cannot be CLI flags ({target})")
    file_part = target.split("::", 1)[0]
    _rel_path(file_part, f"{name} target", allow_dot=False)
    _require(any(_within_root(root, file_part) for root in roots),
             f"{name}: target {target} is outside the configured target_roots")
    return file_part


class Project:
    def __init__(self, root, data):
        self._root = Path(root)
        self._data = _normalize(self._root, data)
        self._by_id = {check["id"]: check for check in self._data["checks"]}

    @classmethod
    def load(cls, root):
        root = Path(root)
        path = root / "collab.json"
        _require(path.is_file(), "collab.json not found; install the collaboration module first")
        try:
            data = json.loads(path.read_text())
        except ValueError as exc:
            raise ConfigError(f"collab.json is not valid JSON: {exc}") from exc
        return cls(root, data)

    @property
    def root(self):
        return self._root

    @property
    def data(self):
        return self._data

    def _canonical(self):
        return json.dumps(self._data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    @property
    def sha256(self):
        return hashlib.sha256(self._canonical().encode("utf-8")).hexdigest()

    # Convenience accessors -------------------------------------------------
    @property
    def instructions(self):
        return self._data["instructions"]

    @property
    def language(self):
        return self._data["language"]

    @property
    def timezone(self):
        return self._data["timezone"]

    @property
    def agents(self):
        return dict(self._data["agents"])

    @property
    def limits(self):
        return dict(self._data["limits"])

    @property
    def shared_paths(self):
        return list(self._data["shared_paths"])

    @property
    def required_paths(self):
        return list(self._data["required_paths"])

    @property
    def required_checks(self):
        return list(self._data["required_checks"])

    def check_ids(self):
        return [check["id"] for check in self._data["checks"]]

    def accepts_targets(self, check_id):
        _require(check_id in self._by_id, f"Unknown check: {check_id}")
        return "{targets}" in self._by_id[check_id]["argv"]

    def catalog(self):
        """Describe checks for the generic planner/reviewer prompt."""
        return [{"id": check["id"], "command": list(check["argv"]),
                 "accepts_targets": "{targets}" in check["argv"],
                 "required": check["id"] in self._data["required_checks"],
                 "fixed_targets": list(check["fixed_targets"]),
                 "target_roots": list(check["target_roots"]),
                 "cwd": check["cwd"], "timeout": check["timeout"], "isolation": check["isolation"]}
                for check in self._data["checks"]]

    # Compiled outputs ------------------------------------------------------
    def _subst(self, worktree):
        return {"project": str(self._root), "worktree": str(worktree),
                "controller_python": sys.executable}

    def environment(self, worktree):
        """Return the process environment for running checks and model CLIs."""
        worktree = Path(worktree)
        subst = self._subst(worktree)
        env = os.environ.copy()
        for name, value in self._data["environment"]["variables"].items():
            env[name] = value.format(**subst)
        prepend = [entry.format(**subst) for entry in self._data["environment"]["path_prepend"]]
        if prepend:
            env["PATH"] = os.pathsep.join(prepend + ([env["PATH"]] if env.get("PATH") else []))
        return env

    def _resolve_cwd(self, cwd, worktree):
        resolved = (worktree / cwd).resolve()
        _require(resolved == worktree.resolve() or worktree.resolve() in resolved.parents,
                 f"check cwd escapes the worktree ({cwd})")
        return resolved

    def _expand_targets(self, check, targets, worktree, must_exist):
        expanded = []
        for target in targets:
            file_part = _static_target(target, check["target_roots"], f"check {check['id']}")
            resolved = (worktree / file_part).resolve()
            _require(resolved == worktree.resolve() or worktree.resolve() in resolved.parents,
                     f"check {check['id']}: target {target} escapes the worktree")
            if must_exist:
                _require(resolved.exists(), f"check {check['id']}: target {target} does not exist")
            expanded.append(str(worktree / file_part) + target[len(file_part):])
        return expanded

    def commands(self, requests, worktree, must_exist=False):
        """Compile ordered {id, argv, cwd, timeout} dicts; required checks always run."""
        worktree = Path(worktree)
        subst = self._subst(worktree)
        _require(isinstance(requests, list), "check requests must be a list")
        requested = {}
        for request in requests:
            _require(isinstance(request, dict) and set(request) == {"id", "targets"},
                     "Each check request needs exactly 'id' and 'targets'")
            check_id = request["id"]
            _string(check_id, "check request id")
            _require(check_id in self._by_id, f"Unknown check: {check_id}")
            _require(check_id not in requested, f"Duplicate requested check: {check_id}")
            requested[check_id] = _string_list(request["targets"], f"check {check_id} targets")

        commands = []
        for check in self._data["checks"]:
            check_id = check["id"]
            is_required = check_id in self._data["required_checks"]
            if check_id not in requested and not is_required:
                continue
            extra = requested.get(check_id, [])
            if "{targets}" in check["argv"]:
                targets = list(dict.fromkeys(check["fixed_targets"] + extra))
                _require(targets, f"check {check_id}: a selected target check needs at least one "
                                  "target; refusing to run it over the whole tree")
                expanded = self._expand_targets(check, targets, worktree, must_exist)
            else:
                _require(not extra, f"Check {check_id} does not accept targets")
                expanded = None
            argv = []
            for element in check["argv"]:
                if element == "{targets}":
                    argv.extend(expanded)
                else:
                    argv.append(element.format(**subst))
            commands.append({"id": check_id, "argv": argv,
                             "cwd": self._resolve_cwd(check["cwd"], worktree),
                             "timeout": check["timeout"], "isolation": check["isolation"]})
        return commands


def _normalize_check(raw):
    _require(isinstance(raw, dict), "each check must be an object")
    extra = set(raw) - CHECK_KEYS
    _require(not extra, f"unknown check keys: {sorted(extra)}")
    check_id = raw.get("id")
    _require(isinstance(check_id, str) and SLUG.fullmatch(check_id),
             f"check id must be a lowercase slug ({check_id!r})")
    argv = raw.get("argv")
    _require(isinstance(argv, list) and argv and all(isinstance(a, str) and a for a in argv),
             f"check {check_id}: argv must be a nonempty list of nonempty strings")
    targets_elements = sum(1 for a in argv if a == "{targets}")
    _require(targets_elements <= 1, f"check {check_id}: at most one standalone {{targets}} element")
    is_target = targets_elements == 1
    for element in argv:
        if element != "{targets}":
            _placeholders(element, SCALARS, f"check {check_id} argv")

    cwd = raw.get("cwd", ".")
    _rel_path(cwd, f"check {check_id} cwd", allow_dot=True)
    timeout = _positive_int(raw.get("timeout", 300), f"check {check_id} timeout")
    fixed = _string_list(raw.get("fixed_targets", []), f"check {check_id} fixed_targets")
    roots = _string_list(raw.get("target_roots", []), f"check {check_id} target_roots")

    if is_target:
        _require(roots, f"check {check_id}: a target check requires target_roots")
        for root in roots:
            _rel_path(root, f"check {check_id} target_root", allow_dot=True)
        for target in fixed:
            _static_target(target, roots, f"check {check_id} fixed_targets")
    else:
        _require(not fixed and not roots,
                 f"check {check_id}: a standalone check must not declare targets")
    isolation = raw.get("isolation", "worktree")
    _require(isolation in ("worktree", "copy"), "check isolation must be worktree or copy")
    return {"id": check_id, "argv": list(argv), "cwd": cwd, "timeout": timeout, "isolation": isolation,
            "fixed_targets": fixed, "target_roots": roots}


def _normalize_environment(raw):
    _require(isinstance(raw, dict), "environment must be an object")
    extra = set(raw) - {"variables", "path_prepend"}
    _require(not extra, f"unknown environment keys: {sorted(extra)}")
    variables = raw.get("variables", {})
    _require(isinstance(variables, dict), "environment.variables must be a map")
    clean = {}
    for name, value in variables.items():
        _require(isinstance(name, str) and ENV_NAME.fullmatch(name),
                 f"invalid environment variable name: {name!r}")
        _require(isinstance(value, str), f"environment variable {name} must be a string")
        _placeholders(value, SCALARS, f"environment variable {name}")
        clean[name] = value
    prepend = _string_list(raw.get("path_prepend", []), "environment.path_prepend")
    for entry in prepend:
        _placeholders(entry, SCALARS, "environment.path_prepend entry")
    return {"variables": clean, "path_prepend": prepend}


def _normalize_path_list(values, name, *, forbid_overlap):
    paths = [_rel_path(raw, name, allow_dot=False) for raw in _string_list(values, name)]
    if forbid_overlap:
        for i, outer in enumerate(paths):
            for j, inner in enumerate(paths):
                if i != j and _within_root(outer, inner):
                    raise ConfigError(f"{name}: overlapping paths {outer!r} and {inner!r}")
    return paths


def _normalize(root, data):
    _require(isinstance(data, dict), "collab.json must be a JSON object")
    extra = set(data) - TOP_KEYS
    _require(not extra, f"unknown top-level keys: {sorted(extra)}")
    # json has no int/bool distinction; reject True/False which otherwise equal 1/0.
    _require(type(data.get("schema_version")) is int and data.get("schema_version") == 1,
             "schema_version must be the integer 1")
    name = _string(data.get("name"), "name")

    instructions = data.get("instructions", "")
    _require(isinstance(instructions, str), "instructions must be a string")
    language = data.get("language", "Korean")
    _require(isinstance(language, str) and language, "language must be a nonempty string")
    timezone = data.get("timezone", "Asia/Seoul")
    _require(isinstance(timezone, str) and timezone, "timezone must be a nonempty string")
    try:
        ZoneInfo(timezone)
    except Exception as exc:  # noqa: BLE001 - surface any zoneinfo failure as config error
        raise ConfigError(f"unknown timezone: {timezone}") from exc

    environment = _normalize_environment(data.get("environment", {}))
    # shared_paths become worktree symlinks and Git ignore rules, so overlap is ambiguous.
    # required_paths are mere existence prerequisites and may legitimately nest (dir + child).
    shared = _normalize_path_list(data.get("shared_paths", []), "shared_paths", forbid_overlap=True)
    required_paths = _normalize_path_list(data.get("required_paths", []), "required_paths", forbid_overlap=False)

    agents_raw = data.get("agents", {})
    _require(isinstance(agents_raw, dict), "agents must be an object")
    extra = set(agents_raw) - {"claude", "codex"}
    _require(not extra, f"unknown agents: {sorted(extra)}")
    agents = {"claude": "claude", "codex": "codex"}
    for key in ("claude", "codex"):
        if key in agents_raw:
            agents[key] = _string(agents_raw[key], f"agents.{key}")

    limits_raw = data.get("limits", {})
    _require(isinstance(limits_raw, dict), "limits must be an object")
    extra = set(limits_raw) - set(LIMIT_DEFAULTS)
    _require(not extra, f"unknown limits: {sorted(extra)}")
    limits = dict(LIMIT_DEFAULTS)
    for key in LIMIT_DEFAULTS:
        if key in limits_raw:
            limits[key] = (None if key in {"call_timeout", "wall_timeout"} and limits_raw[key] is None
                           else _positive_int(limits_raw[key], f"limits.{key}"))

    checks_raw = data.get("checks")
    _require(isinstance(checks_raw, list) and checks_raw, "checks must be a nonempty list")
    checks = [_normalize_check(check) for check in checks_raw]
    ids = [check["id"] for check in checks]
    _require(len(ids) == len(set(ids)), "duplicate check ids")

    required = data.get("required_checks", [])
    _require(isinstance(required, list) and required,
             "required_checks must be a nonempty list naming at least one baseline check")
    # Validate element types before any set/membership use so lists/dicts raise ConfigError
    # (not an uncaught TypeError from hashing an unhashable value).
    for check_id in required:
        _string(check_id, "required_checks entry")
    _require(len(required) == len(set(required)), "duplicate required_checks")
    by_id = {check["id"]: check for check in checks}
    for check_id in required:
        _require(check_id in by_id, f"required check does not exist: {check_id}")
        check = by_id[check_id]
        if "{targets}" in check["argv"]:
            _require(check["fixed_targets"],
                     f"required target check {check_id} needs nonempty fixed_targets")

    protected = _patterns(data.get("protected_paths", []), "protected_paths")
    tests = _patterns(data.get("test_patterns", ["tests/**", "**/*_test.py", "**/test_*.py"]), "test_patterns")
    research = _patterns(data.get("research_paths", []), "research_paths")
    approval = data.get("require_plan_approval", True)
    _require(type(approval) is bool, "require_plan_approval must be boolean")
    models = normalize_models(data.get("models", {}))
    cost = data.get("max_cost_usd")
    _require(cost is None or (type(cost) in (int, float) and math.isfinite(cost) and cost > 0),
             "max_cost_usd must be null or a positive finite number")
    idle = data.get("idle_timeout", 180)
    if idle is not None:
        idle = _positive_int(idle, "idle_timeout")
    packet_bytes = _positive_int(data.get('review_packet_bytes', 100_000), 'review_packet_bytes')
    _require(packet_bytes >= 4096, 'review_packet_bytes must be at least 4096')
    reuse = data.get('reuse_sessions', True)
    _require(type(reuse) is bool, 'reuse_sessions must be boolean')
    watch = {}
    if "planning_watch" in data:
        raw = data["planning_watch"]
        _require(isinstance(raw, dict) and set(raw) == {"notify_interval"},
                 "planning_watch needs exactly notify_interval")
        watch["planning_watch"] = {"notify_interval": _positive_int(raw["notify_interval"], "planning_watch.notify_interval")}
    if "continuation_watch" in data:
        raw = data["continuation_watch"]
        _require(isinstance(raw, dict) and set(raw) == {"notify_interval"},
                 "continuation_watch needs exactly notify_interval")
        watch["continuation_watch"] = {"notify_interval": _positive_int(raw["notify_interval"], "continuation_watch.notify_interval")}
    return {**watch, "schema_version": 1, "name": name, "instructions": instructions,
            "language": language, "timezone": timezone, "environment": environment,
            "shared_paths": shared, "required_paths": required_paths, "agents": agents,
            "limits": limits, "checks": checks, "required_checks": list(required),
            "models": models, "max_cost_usd": cost, "protected_paths": protected,
            "test_patterns": tests, "research_paths": research, "require_plan_approval": approval,
            "idle_timeout": idle, 'review_packet_bytes': packet_bytes, 'reuse_sessions': reuse}


def _patterns(values, name):
    values = _string_list(values, name)
    for value in values:
        _rel_path(value, name, allow_dot=False)
    return values


def normalize_models(raw):
    _require(isinstance(raw, dict) and not (set(raw) - {"claude", "codex"}), "models must name claude/codex")
    result = {}
    for who in ("claude", "codex"):
        value = raw.get(who, {})
        _require(isinstance(value, dict) and not (set(value) - {"model", "effort"}), "model settings need model/effort")
        model, effort = value.get("model", ""), value.get("effort", "")
        _require(isinstance(model, str) and isinstance(effort, str), "model/effort must be strings")
        _require(not model or (not model.startswith('-') and not any(c.isspace() for c in model)), "invalid model ID")
        _require(not effort or effort in {"low", "medium", "high", "xhigh", "max", "ultra"}, "unsupported effort")
        result[who] = {"model": model, "effort": effort}
    return result
