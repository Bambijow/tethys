#!/usr/bin/env python3
"""Negative-test Clippy's `disallowed_types` guard in an isolated temp copy.

Copies the workspace into a temporary directory (excluding large/unneeded
directories such as `target`, `.git`, `.gearbox`, `__pycache__`, and `.tethys`),
injects a valid `std::collections::HashMap` probe into
`crates/tethys-core/src/lib.rs`, and verifies that
`cargo clippy --workspace --all-targets -- -D warnings` fails specifically due
to `disallowed_types`. Never mutates the real repository working tree.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        "target",
        ".git",
        ".gearbox",
        "__pycache__",
        ".tethys",
    }
)

PROBE_SNIPPET = """
#[allow(dead_code, missing_docs)]
fn __clippy_disallowed_probe() -> std::collections::HashMap<u32, u32> {
    std::collections::HashMap::new()
}
"""


def _ignore_excluded(_directory: str, entries: list[str]) -> set[str]:
    return {entry for entry in entries if entry in EXCLUDED_DIRS}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    probe_relpath = Path("crates") / "tethys-core" / "src" / "lib.rs"
    if not (repo_root / probe_relpath).is_file():
        print(
            f"ERROR: expected source file not found at {repo_root / probe_relpath}",
            file=sys.stderr,
        )
        return 1

    with tempfile.TemporaryDirectory(prefix="tethys-clippy-neg-") as tmp_dir:
        tmp_workspace = Path(tmp_dir) / "workspace"
        shutil.copytree(repo_root, tmp_workspace, ignore=_ignore_excluded)

        lib_rs = tmp_workspace / probe_relpath
        original = lib_rs.read_text(encoding="utf-8")
        lib_rs.write_text(original.rstrip() + "\n" + PROBE_SNIPPET, encoding="utf-8")

        env = os.environ.copy()
        # Keep build artifacts strictly inside the temp directory and never
        # introduce a raw RUSTFLAGS override.
        env["CARGO_TARGET_DIR"] = str(Path(tmp_dir) / "target")

        cmd = ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"]
        proc = subprocess.run(
            cmd,
            cwd=tmp_workspace,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        combined = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode == 0:
            print(
                "FAIL: `cargo clippy` unexpectedly succeeded despite injected "
                "`std::collections::HashMap` probe!",
                file=sys.stderr,
            )
            if combined.strip():
                print(combined, file=sys.stderr)
            return 1

        if "disallowed_types" not in combined:
            print(
                f"FAIL: `cargo clippy` exited with code {proc.returncode}, "
                "but output did not cite `disallowed_types` (likely a syntax, "
                "toolchain, or unrelated compile error):",
                file=sys.stderr,
            )
            print(combined, file=sys.stderr)
            return 1

    print("PASS: Clippy `disallowed_types` guard rejected injected `std::collections::HashMap` probe.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
