"""Check DFL cache invalidation using synthetic files, without importing data loaders.

Run from the repository root: .venv/bin/python scripts/check_dfl_cache.py
"""

import ast
import glob
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def main():
    source = Path(__file__).with_name("dfl_emissions.py")
    tree = ast.parse(source.read_text(), filename=str(source))
    # Execute the actual cache functions and dependency declaration in isolation.
    # Importing the full pipeline is unnecessary and could initialize data loaders.
    assignments = {"CODE_FILES", "FEATURE_VERSION"}
    functions = {"_sha_file", "_match_key"}
    nodes = [
        node for node in tree.body
        if (isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in assignments
                    for target in node.targets))
        or (isinstance(node, ast.FunctionDef) and node.name in functions)
    ]
    assert len(nodes) == len(assignments) + len(functions)
    module = compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec")

    with TemporaryDirectory(prefix="mtah-dfl-cache-") as directory:
        root = Path(directory)
        namespace = {
            "ROOT": directory,
            "os": os,
            "glob": glob,
            "hashlib": hashlib,
            "dfl_lib": SimpleNamespace(DDIR=directory),
        }
        exec(module, namespace)
        for filename in namespace["CODE_FILES"]:
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Synthetic cache dependency.\n")
        deadlib = root / "scripts" / "explore" / "deadlib.py"
        assert str(deadlib) in namespace["CODE_FILES"], "deadlib must be hashed"
        for kind in ("02_01_matchinformation", "03_02_events_raw",
                     "04_03_positions_raw_observed"):
            (root / f"DFL_{kind}_fixture_DFL-MAT-synthetic.xml").write_text("<fixture/>\n")

        key = namespace["_match_key"]
        clean_before = key("synthetic")
        degraded_before = key("synthetic", "synthetic-degradation")
        assert clean_before != degraded_before, "clean and degraded caches must differ"
        assert degraded_before == key("synthetic", "synthetic-degradation")

        deadlib.write_text("# Changed synthetic truncation implementation.\n")
        clean_after = key("synthetic")
        degraded_after = key("synthetic", "synthetic-degradation")
        assert clean_before != clean_after, "dependency edits must invalidate clean keys"
        assert degraded_before != degraded_after, "deadlib edits must invalidate degraded keys"
        assert clean_after != degraded_after

    print("PASS: deadlib edits invalidate cache keys; clean/degraded keys are distinct.")


if __name__ == "__main__":
    main()
