#!/usr/bin/env python3
"""
Update .env with the best chunk configuration found by run_evaluation.py.
Usage:
    python tests/update_env.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.visualizer import load_results


def main() -> None:
    project_root = Path(__file__).parent.parent
    best_file = project_root / "tests" / "results" / "best_config.json"
    env_file = project_root / ".env"

    if not best_file.exists():
        print("ERROR: Run tests/run_evaluation.py first to generate results.")
        sys.exit(1)

    results = load_results(str(best_file)) if str(best_file).endswith(".json") else {}
    # Load as dict
    import json
    with open(best_file, encoding="utf-8") as f:
        best = json.load(f)

    chunk_size = best.get("chunk_size", 650)
    chunk_overlap = best.get("chunk_overlap", 150)

    with open(env_file, encoding="utf-8") as f:
        content = f.read()

    # Update CHUNK_SIZE
    content = re.sub(
        r"^CHUNK_SIZE\s*=\s*.*$",
        f"CHUNK_SIZE={chunk_size}",
        content,
        flags=re.MULTILINE,
    )

    # Update CHUNK_OVERLAP
    content = re.sub(
        r"^CHUNK_OVERLAP\s*=\s*.*$",
        f"CHUNK_OVERLAP={chunk_overlap}",
        content,
        flags=re.MULTILINE,
    )

    with open(env_file, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n  Updated .env:")
    print(f"    CHUNK_SIZE     = {chunk_size}")
    print(f"    CHUNK_OVERLAP = {chunk_overlap}")
    print(f"\n  Done! Restart your app to use the new values.")


if __name__ == "__main__":
    main()
