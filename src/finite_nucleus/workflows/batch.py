"""Run representative example calculations without import-time execution."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


CASES = {
    "O16": "examples/PKO1_O16.json",
    "O18": "examples/DD-ME2_O18_rhb.json",
    "Ca48": "examples/PKO1_Ca48.json",
    "Sn120": "examples/PKO1_Sn120_rhfb.json",
}


def main(root: str | Path | None = None) -> int:
    """Run missing cases using examples and output paths under ``root``."""
    root = Path.cwd() if root is None else Path(root).resolve()
    config_root = root / "output" / "all_nuclei_configs"
    output_root = root / "output" / "all_nuclei"
    config_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    for nucleus, example_name in CASES.items():
        config = json.loads((root / example_name).read_text(encoding="utf-8"))
        config["solver"]["backend"] = "python"
        config["output"]["directory"] = str(output_root / nucleus)
        config_path = config_root / f"{nucleus}.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        result_path = output_root / nucleus / "result.json"
        if result_path.exists():
            print(f"Skipping {nucleus}: {result_path}")
            continue
        print(f"Running {nucleus} from {example_name}", flush=True)
        subprocess.run([sys.executable, str(root / "run.py"), str(config_path)], check=True)
    return 0
