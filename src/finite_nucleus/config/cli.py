"""Configuration-file command line, including dry runs and parameter listing."""
import argparse
import dataclasses
import json
from pathlib import Path

from .resolution import BUILTINS, resolve
from .runtime import run


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="finite-nucleus",
        description="finite-nucleus（相对论有限核）: configuration-file entry point for spherical RHF/RHFB.")
    parser.add_argument("config", nargs="?", type=Path, default=Path("input.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-parameters", action="store_true")
    args = parser.parse_args(argv)
    if args.list_parameters:
        from finite_nucleus.interactions.parameters import get_parameters
        print(json.dumps({name: dataclasses.asdict(get_parameters(name)) for name in BUILTINS}, indent=2))
        return 0
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    function, call, resolved = resolve(config)
    if args.dry_run:
        print(json.dumps(resolved, ensure_ascii=False, indent=2))
        return 0
    return run(function, call, resolved, configuration_path=args.config)
