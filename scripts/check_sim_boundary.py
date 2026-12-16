#!/usr/bin/env python3
"""Verify the Simulation Plane vs Presentation Plane dependency boundary.

Inspects `cargo metadata --format-version 1 --all-features --locked` (or a supplied
metadata JSON file) and ensures no Simulation Plane crate transitively depends
on any internal presentation-plane crate or external GPU/windowing/audio/UI
crate via `normal` or `build` dependency edges. `dev`-only edges are ignored.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

SIMULATION_PLANE_CRATES: frozenset[str] = frozenset(
    {
        "tethys-core",
        "tethys-ecs",
        "tethys-sim",
        "tethys-script",
        "tethys-scene",
        "tethys-argus",
        "tethys-net",
    }
)

FORBIDDEN_PREFIXES: tuple[str, ...] = (
    # Internal presentation-plane crates
    "tethys-render",
    "tethys-gpu",
    "tethys-window",
    "tethys-audio",
    "tethys-ui",
    "tethys-editor",
    "tethys-player",
    # External GPU / shader / UI crate families
    "wgpu",
    "vulkan",
    "slang",
    "egui",
)

FORBIDDEN_EXACT: frozenset[str] = frozenset(
    {
        "ash",
        "metal",
        "d3d12",
        "glow",
        "glutin",
        "winit",
        "sdl2",
        "glfw",
        "cpal",
        "rodio",
        "kira",
        "symphonia",
        "naga",
        "eframe",
        "libslang",
        "raw-window-handle",
    }
)


def normalize_crate_name(name: str) -> str:
    return name.lower().replace("_", "-")


def is_forbidden_crate(name: str) -> bool:
    normalized = normalize_crate_name(name)
    if normalized in FORBIDDEN_EXACT:
        return True
    return any(normalized.startswith(prefix) for prefix in FORBIDDEN_PREFIXES)


def is_active_dep_edge(dep: dict[str, Any]) -> bool:
    """Return True if a resolve dep includes a normal (`None`) or `build` edge.

    If `dep_kinds` is absent or empty in a minimal fixture, treat it as `normal`
    so synthetic fixtures remain safe-by-default.
    """
    dep_kinds = dep.get("dep_kinds")
    if not dep_kinds:
        return True
    return any(kind_entry.get("kind") in (None, "build") for kind_entry in dep_kinds)


def load_cargo_metadata(manifest_path: str | None) -> dict[str, Any]:
    cmd = ["cargo", "metadata", "--format-version", "1", "--all-features", "--locked"]
    if manifest_path:
        cmd.extend(["--manifest-path", manifest_path])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"`{' '.join(cmd)}` failed with exit code {proc.returncode}:\n{proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def check_metadata(metadata: dict[str, Any]) -> tuple[list[str], int, list[list[str]]]:
    """Validate Simulation Plane dependency boundaries against cargo metadata.

    Returns `(checked_roots, traversed_pkg_count, violation_chains)`.
    Raises `ValueError` if metadata is malformed or contains zero Simulation
    Plane workspace members.
    """
    packages = metadata.get("packages")
    workspace_members = metadata.get("workspace_members")
    resolve = metadata.get("resolve")
    if not isinstance(packages, list) or not isinstance(workspace_members, list):
        raise ValueError("Invalid cargo metadata: missing 'packages' or 'workspace_members'.")
    if not isinstance(resolve, dict) or not isinstance(resolve.get("nodes"), list):
        raise ValueError("Invalid cargo metadata: missing 'resolve.nodes'.")

    id_to_name: dict[str, str] = {}
    for pkg in packages:
        pkg_id = pkg.get("id")
        pkg_name = pkg.get("name")
        if isinstance(pkg_id, str) and isinstance(pkg_name, str):
            id_to_name[pkg_id] = pkg_name

    # Build adjacency list over normal + build dependency edges only.
    adj: dict[str, list[str]] = {}
    for node in resolve["nodes"]:
        node_id = node.get("id")
        if not isinstance(node_id, str):
            continue
        neighbors: list[str] = []
        if "deps" in node and isinstance(node["deps"], list):
            for dep in node["deps"]:
                pkg_id = dep.get("pkg")
                if isinstance(pkg_id, str) and is_active_dep_edge(dep):
                    neighbors.append(pkg_id)
        elif "dependencies" in node and isinstance(node["dependencies"], list):
            for pkg_id in node["dependencies"]:
                if isinstance(pkg_id, str):
                    neighbors.append(pkg_id)
        adj[node_id] = neighbors

    sim_roots: list[tuple[str, str]] = []
    for member_id in workspace_members:
        name = id_to_name.get(member_id)
        if name is not None and normalize_crate_name(name) in SIMULATION_PLANE_CRATES:
            sim_roots.append((member_id, name))

    if not sim_roots:
        raise ValueError(
            "Zero Simulation Plane crates found in workspace metadata "
            f"(expected at least one of: {', '.join(sorted(SIMULATION_PLANE_CRATES))})."
        )

    sim_roots.sort(key=lambda item: item[1])
    traversed_ids: set[str] = set()
    violations: list[list[str]] = []

    for root_id, root_name in sim_roots:
        visited: set[str] = {root_id}
        traversed_ids.add(root_id)
        queue: deque[tuple[str, list[str]]] = deque([(root_id, [root_name])])

        while queue:
            current_id, chain = queue.popleft()
            for neighbor_id in adj.get(current_id, []):
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                traversed_ids.add(neighbor_id)
                neighbor_name = id_to_name.get(neighbor_id, neighbor_id)
                next_chain = [*chain, neighbor_name]
                if is_forbidden_crate(neighbor_name):
                    violations.append(next_chain)
                    # Do not traverse past a forbidden crate so diagnostics report
                    # the shortest first-contact boundary breach.
                    continue
                queue.append((neighbor_id, next_chain))

    checked_root_names = [name for _, name in sim_roots]
    return checked_root_names, len(traversed_ids), violations


def _make_fixture(
    packages: list[str],
    workspace_members: list[str],
    edges: dict[str, list[tuple[str, list[str | None] | None]]],
) -> dict[str, Any]:
    """Construct a minimal cargo-metadata v1 dict for `--self-test`."""
    pkg_list = [{"id": f"{name}#0.1.0", "name": name} for name in packages]
    member_ids = [f"{name}#0.1.0" for name in workspace_members]
    nodes: list[dict[str, Any]] = []
    for name in packages:
        deps = []
        for target, kinds in edges.get(name, []):
            dep_entry: dict[str, Any] = {
                "name": target.replace("-", "_"),
                "pkg": f"{target}#0.1.0",
            }
            if kinds is not None:
                dep_entry["dep_kinds"] = [{"kind": k, "target": None} for k in kinds]
            deps.append(dep_entry)
        nodes.append({"id": f"{name}#0.1.0", "deps": deps})
    return {
        "packages": pkg_list,
        "workspace_members": member_ids,
        "resolve": {"nodes": nodes},
    }


def run_self_tests() -> int:
    # 1. Clean Simulation Plane graph -> PASS
    clean_meta = _make_fixture(
        packages=["tethys-core", "blake3", "glam"],
        workspace_members=["tethys-core"],
        edges={
            "tethys-core": [("blake3", [None]), ("glam", [None])],
        },
    )
    roots, count, violations = check_metadata(clean_meta)
    assert roots == ["tethys-core"], f"unexpected roots: {roots}"
    assert count == 3, f"unexpected traversed count: {count}"
    assert violations == [], f"expected no violations, got {violations}"

    # 2. Normal transitive forbidden external edge -> FAIL with shortest chain
    ext_meta = _make_fixture(
        packages=["tethys-core", "helper", "wgpu-core"],
        workspace_members=["tethys-core"],
        edges={
            "tethys-core": [("helper", [None])],
            "helper": [("wgpu-core", [None])],
        },
    )
    _, _, violations = check_metadata(ext_meta)
    assert violations == [["tethys-core", "helper", "wgpu-core"]], (
        f"expected ['tethys-core', 'helper', 'wgpu-core'], got {violations}"
    )

    # 3. Build-dependency forbidden internal edge -> FAIL with chain
    build_meta = _make_fixture(
        packages=["tethys-sim", "tethys-render-macros"],
        workspace_members=["tethys-sim"],
        edges={
            "tethys-sim": [("tethys-render-macros", ["build"])],
        },
    )
    _, _, violations = check_metadata(build_meta)
    assert violations == [["tethys-sim", "tethys-render-macros"]], (
        f"expected ['tethys-sim', 'tethys-render-macros'], got {violations}"
    )

    # 4. Dev-only edge to forbidden crate -> PASS
    dev_meta = _make_fixture(
        packages=["tethys-core", "winit"],
        workspace_members=["tethys-core"],
        edges={
            "tethys-core": [("winit", ["dev"])],
        },
    )
    _, _, violations = check_metadata(dev_meta)
    assert violations == [], f"expected dev-only edge to be ignored, got {violations}"

    # 5. Missing dep_kinds defaults to normal (safe-by-default) -> FAIL
    omitted_kinds_meta = _make_fixture(
        packages=["tethys-core", "rodio"],
        workspace_members=["tethys-core"],
        edges={
            "tethys-core": [("rodio", None)],
        },
    )
    _, _, violations = check_metadata(omitted_kinds_meta)
    assert violations == [["tethys-core", "rodio"]], (
        f"expected omitted dep_kinds to be treated as normal, got {violations}"
    )

    # 6. Zero Simulation Plane crates -> raises ValueError (no vacuous pass)
    empty_meta = _make_fixture(
        packages=["unrelated-tool"],
        workspace_members=["unrelated-tool"],
        edges={},
    )
    try:
        check_metadata(empty_meta)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when zero Simulation Plane crates exist")

    print("PASS: check_sim_boundary --self-test (6/6 scenarios verified)")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Simulation Plane crates do not depend on Presentation Plane crates."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--manifest-path",
        help="Optional path to Cargo.toml passed to `cargo metadata`.",
    )
    group.add_argument(
        "--metadata-file",
        help="Optional path to a pre-generated cargo metadata JSON file.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit/negative tests against synthetic metadata graphs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    if args.self_test:
        return run_self_tests()

    try:
        if args.metadata_file:
            metadata = json.loads(Path(args.metadata_file).read_text(encoding="utf-8"))
        else:
            metadata = load_cargo_metadata(args.manifest_path)
        checked_roots, traversed_count, violations = check_metadata(metadata)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if violations:
        print(
            "FAIL: Simulation Plane dependency boundary violation(s) detected:",
            file=sys.stderr,
        )
        for chain in violations:
            print(f"  {' -> '.join(chain)}", file=sys.stderr)
        return 1

    print(
        f"PASS: Simulation Plane boundary clean "
        f"(checked crates: {', '.join(checked_roots)}; traversed packages: {traversed_count})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
