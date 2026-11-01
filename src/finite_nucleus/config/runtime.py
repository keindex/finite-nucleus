"""Execute a resolved calculation and persist its complete run artifacts."""
from contextlib import contextmanager
import dataclasses
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def _solver_parameters(name, values):
    """Expose resolved parameters only while the selected solver is executing."""
    from finite_nucleus.interactions.parameters import PARAMETER_SETS

    original = PARAMETER_SETS[name]
    PARAMETER_SETS[name] = type(original)(**values)
    try:
        yield
    finally:
        PARAMETER_SETS[name] = original


def run(function, call, resolved, *, configuration_path):
    """Run the selected solver in a fresh output directory with failure reporting."""
    call = dict(call)
    out = Path(resolved["output"]["directory"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Output directory must be empty to preserve previous runs: {out}")
    write_json(out / "resolved_config.json", resolved)
    import numpy as np
    import scipy
    metadata = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "source_root": str(ROOT), "configuration": str(Path(configuration_path).resolve()),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "run_metadata.json", metadata)
    started = time.monotonic()
    with (out / "iterations.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        def progress(row):
            text = json.dumps(row, allow_nan=False)
            log.write(text + "\n")
            print(text, flush=True)
        call["progress"] = progress
        call["checkpoint"] = out / "state.npz" if resolved["output"]["checkpoint"] else None
        try:
            with _solver_parameters(call["parameter_set"], resolved["resolved_parameters"]):
                result, profiles, history = function(**call)
            data = dataclasses.asdict(result)
            from finite_nucleus.observables.output_conventions import selected_observables
            data["selected_observables"] = selected_observables(data, resolved["output"]["observables"])
            data["parameter_overrides"] = resolved["parameter_overrides"]
            data["stability_status"] = "Stationary SCF solution; no collective minimum/global-ground-state certification"
            write_json(out / "result.json", data)
            write_json(out / "history.json", history)
            if resolved["output"]["profiles"]:
                np.savez_compressed(out / "profiles.npz", **profiles)
                keys = list(profiles)
                np.savetxt(out / "profiles.csv", np.column_stack([profiles[k] for k in keys]), delimiter=",", header=",".join(keys), comments="")
            write_json(out / "status.json", {"success": True, "elapsed_seconds": time.monotonic()-started})
            print(f"Result: {out / 'result.json'}", flush=True)
        except Exception as exc:
            write_json(out / "status.json", {"success": False, "error": str(exc), "elapsed_seconds": time.monotonic()-started})
            (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
    return 0
