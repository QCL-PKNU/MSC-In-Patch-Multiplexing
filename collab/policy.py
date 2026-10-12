"""Content protections and independent check workspaces (not an OS security sandbox)."""
from __future__ import annotations
import fnmatch
import hashlib
import os
from pathlib import Path
import shutil


def matches(name, patterns):
    return any(fnmatch.fnmatchcase(name, p) or
               (p.startswith('**/') and fnmatch.fnmatchcase(name, p[3:])) or
               (p.endswith('/**') and name == p[:-3]) for p in patterns)


def file_hash(path):
    if path.is_symlink():
        return 'link:' + os.readlink(path)
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root, patterns, shared=()):
    root = Path(root)
    result = {}
    for current, dirs, files in os.walk(root, followlinks=False):
        rel = Path(current).relative_to(root)
        kept = []
        for name in dirs:
            path = Path(current) / name
            local = (rel / name).as_posix()
            if name in {'.git', '.collab', '.worktrees', '__pycache__', '.pytest_cache'} or local in shared:
                continue
            if path.is_symlink():
                if matches(local, patterns):
                    result[local] = file_hash(path)
            else:
                kept.append(name)
        dirs[:] = kept
        for name in files:
            local = (rel / name).as_posix()
            if matches(local, patterns):
                result[local] = file_hash(root / local)
    return result


def changed(before, after):
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def check_protections(root, worktree, state, project):
    for base, key in [(root, 'original_data'), (worktree, 'worktree_data')]:
        current = snapshot(base, project.data['protected_paths'], project.shared_paths)
        differences = changed(state[key], current)
        if differences:
            raise ValueError('Protected data changed: ' + ', '.join(differences[:12]))
    current_tests = snapshot(worktree, project.data['test_patterns'], project.shared_paths)
    allowed = set(state.get('approved_test_changes', []))
    for path, expected in state['existing_tests'].items():
        if current_tests.get(path) != expected and path not in allowed:
            raise ValueError('Existing test changed without approved test_changes: ' + path)
    for path, expected in state.get('locked_tests', {}).items():
        if file_hash(worktree / path) != expected:
            raise ValueError('Locked acceptance test changed: ' + path)
    changes = [p for p in changed(state['research_baseline'], snapshot(worktree, project.data['research_paths'], project.shared_paths))
               if not matches(p, project.data['test_patterns'])]
    if changes and not state.get('approved_research_change'):
        raise ValueError('Research source changed without research validation and user plan approval: ' + ', '.join(changes[:8]))


def clone_project(root, destination, shared):
    """Private file copies; only configured ignored dependencies are shared."""
    root, destination = Path(root), Path(destination)
    def ignore(current, names):
        rel = Path(current).relative_to(root)
        return [n for n in names if n in {'.git', '.claude', '.collab', '.worktrees', '__pycache__', '.pytest_cache'}
                or (rel / n).as_posix() in shared]
    # Reject source links outside the project, except configured dependencies handled below.
    for current, dirs, files in os.walk(root, followlinks=False):
        excluded = set(ignore(current, dirs + files))
        dirs[:] = [n for n in dirs if n not in excluded]
        for name in dirs + [n for n in files if n not in excluded]:
            p = Path(current) / name
            if p.is_symlink():
                raise ValueError(f'Copy-isolated checks require regular project files: {p}')
    shutil.copytree(root, destination, ignore=ignore, symlinks=False)
    for rel in shared:
        dest = destination / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to((root / rel).resolve(), target_is_directory=True)
    return destination
