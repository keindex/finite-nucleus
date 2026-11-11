#!/usr/bin/env python3
"""Extract AME2020 entries from locally archived, checksum-verified tables."""

import argparse
import hashlib
import json
from pathlib import Path

from run_nuclear_landscape import ROOT, SYMBOLS, name, read, write


def number(value, uncertainty):
    value, uncertainty = value.strip(), uncertainty.strip()
    if not value or "*" in value:
        return None
    return dict(value_mev=float(value.replace("#", "."))/1000,
                uncertainty_mev=float(uncertainty.replace("#", "."))/1000,
                extrapolated="#" in value or "#" in uncertainty,
                reported_value_kev=value, reported_uncertainty_kev=uncertainty)


def extract(directory, output):
    references = read(ROOT / "references/two_nucleon_experiment.json")
    mass_reference = read(ROOT / "references/finite_nucleus_experiment.json")["sources"]["AME2020"]
    source_paths = dict(reaction=directory / "rct1.mas20.txt", mass=directory / "mass_iaea.txt")
    source_descriptions = dict(reaction=references["source"], mass=mass_reference)
    sources = {}
    for key, path in source_paths.items():
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != source_descriptions[key]["download_sha256"]:
            raise ValueError("Archived reference checksum differs: " + str(path))
        sources[key] = source_descriptions[key] | dict(local_archive=str(path.resolve()), sha256=sha)
    rows = {}
    for line in source_paths["reaction"].read_text(encoding="utf-8").splitlines():
        try:
            a, z = int(line[1:4]), int(line[8:11])
        except ValueError:
            continue
        n = a-z
        if z not in SYMBOLS or not 2 <= z <= 22 or n < 2 or n % 2:
            continue
        label = name(z, n)
        rows[label] = dict(case=label, Z=z, N=n, A=a, S2n=number(line[12:24], line[24:34]),
                           S2p=number(line[34:46], line[46:56]), reaction_source_record=line)
    for line in source_paths["mass"].read_text(encoding="utf-8").splitlines():
        try:
            n, z, a = int(line[4:9]), int(line[9:14]), int(line[14:19])
        except ValueError:
            continue
        label = name(z, n)
        if label not in rows:
            continue
        rows[label]["mass_excess"] = number(line[28:42], line[42:54])
        rows[label]["mass_source_record"] = line
    result = dict(schema="landscape-AME2020-v1", sources=sources,
        scope="AME2020 evaluated mass-derived quantities; # estimates retained and flagged; no claim of latest measurements",
        uncertainty_policy="Use quoted separation-energy uncertainties directly; no independent parent/daughter error propagation",
        nuclei=list(rows.values()))
    write(output, result)
    print(json.dumps(dict(entries=len(rows), output=str(output)), ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / ".scratch/experiment_sources")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.archive, args.output)
