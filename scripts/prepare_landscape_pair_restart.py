#!/usr/bin/env python3
"""Rescale only a checkpoint's initial pairing field, retaining its physics identity."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(source, output, factor, species):
    if not 0 < factor <= 1:
        raise ValueError("A positive pairing seed factor <= 1 is required")
    if output.exists():
        raise ValueError("Refuse to overwrite a prepared initial condition")
    raw = source.read_bytes()
    from io import BytesIO
    with np.load(BytesIO(raw), allow_pickle=False) as state:
        payload = {key: state[key].copy() for key in state.files}
    prefix = f"restart_pair_field_{0 if species == 'n' else 1}_"
    keys = [key for key in payload if key.startswith(prefix)]
    if not keys or "restart_metadata_json" not in payload:
        raise ValueError("A modern restart with the selected pairing field is required")
    for key in keys:
        payload[key] *= factor
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    metadata = dict(source=str(source.resolve()), source_sha256=hashlib.sha256(raw).hexdigest(),
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), factor=factor, species=species,
        changed_keys=keys, physics_identity_changed=False,
        purpose="New initial condition only; the subsequent solver must recompute densities, fields, energies and residuals")
    output.with_suffix(".initialization.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factor", type=float, default=.01)
    parser.add_argument("--species", choices=("n", "p"), default="n")
    args = parser.parse_args()
    prepare(args.source, args.output, args.factor, args.species)
