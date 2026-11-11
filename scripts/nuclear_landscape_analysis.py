"""Observable arithmetic for an even-even spherical RHFB survey.

Missing endpoints and failed calculations propagate as unknown values. A
finite-basis stationary solution is never by itself classified as bound.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


MASS_NEUTRON_MINUS_HYDROGEN_MEV = .782347
GOGNY_D1S = dict(mu=[.7, 1.2], W=[-1720.3, 103.639], B=[1300., -163.483],
                H=[-1813.53, 162.812], M=[1397.6, -223.934])


def survey_model_matches(settings, parameter_overrides):
    """Prevent numerical retries from silently changing the survey physics."""
    expected = dict(pairing_strength_n=1., pairing_strength_p=1., fock_scale=1.,
        isovector_fock_scale=1., pion_vertex_scale=1., rho_tensor_vertex_scale=1.,
        no_sea="full", pairing_components="long2010_radial", pairing_spin="full")
    return (not parameter_overrides and all(settings.get(k) == v for k, v in expected.items())
            and settings.get("pairing_force", "").startswith("Gogny D1S")
            and settings.get("pairing_parameters") == GOGNY_D1S
            and settings.get("derivative_cusp_correction") is True
            and settings.get("delta_extension", {}).get("coupling", 0.) == 0.)


def attach_separations(rows):
    index = {(r["Z"], r["N"]): r for r in rows if r["accepted"]}
    result = []
    for raw in rows:
        row = dict(raw)
        for kind, dz, dn in (("S2n", 0, 2), ("S2p", 2, 0)):
            daughter = index.get((row["Z"] - dz, row["N"] - dn))
            value = (daughter["energy_mev"] - row["energy_mev"]
                     if row["accepted"] and daughter is not None else None)
            row[kind + "_mev"] = value
            row[kind + "_daughter"] = daughter["case"] if daughter is not None else None
        row["positive_lambda_n"] = row.get("lambda_n_mev", -math.inf) > 0 if row["accepted"] else None
        row["positive_lambda_p"] = row.get("lambda_p_mev", -math.inf) > 0 if row["accepted"] else None
        row["two_particle_emission_status"] = "unknown"
        values = [row["S2n_mev"], row["S2p_mev"]]
        if row["accepted"] and any(v is not None and v <= 0 for v in values):
            row["two_particle_emission_status"] = "open_in_at_least_one_calculated_channel"
        elif row["accepted"] and all(v is not None and v > 0 for v in values):
            row["two_particle_emission_status"] = "closed_in_both_calculated_channels"
        s2n = row["S2n_mev"]
        row["weak_neutron_binding_screen"] = bool(row["accepted"] and s2n is not None
            and 0 < s2n < 2 and row["lambda_n_mev"] < 0)
        row["diffuse_low_l_screen"] = bool(row["accepted"]
            and row.get("neutrons_beyond_core_plus_2fm", 0) > .1
            and row.get("low_l_fraction_of_neutron_tail", 0) > .5)
        row["halo_candidate_screen"] = row["weak_neutron_binding_screen"] and row["diffuse_low_l_screen"]
        s2p = row["S2p_mev"]
        row["weak_proton_binding_screen"] = bool(row["accepted"] and s2p is not None
            and 0 < s2p < 2 and row["lambda_p_mev"] < 0)
        row["proton_halo_candidate_screen"] = bool(row["weak_proton_binding_screen"]
            and row.get("protons_beyond_neutron_core_plus_2fm", 0) > .1
            and row.get("low_l_fraction_of_proton_tail", 0) > .5)
        # A compact, diagnostic mass offset within one isobar. The omitted
        # A*m_n term is constant. Electron binding is neglected (< few keV here).
        row["isobar_atomic_mass_offset_mev"] = (row["energy_mev"] - MASS_NEUTRON_MINUS_HYDROGEN_MEV * row["Z"]
                                                 if row["accepted"] else None)
        result.append(row)
    return result


def drip_crossings(rows, *, kind):
    if kind not in ("S2n", "S2p"):
        raise ValueError("kind must be S2n or S2p")
    fixed, varied = ("Z", "N") if kind == "S2n" else ("N", "Z")
    crossings, limits = [], []
    values = sorted({r[fixed] for r in rows})
    for value in values:
        chain = sorted([r for r in rows if r[fixed] == value], key=lambda r: r[varied])
        locations = {r[varied]: r for r in chain}
        chain_crossings = []
        for row in chain:
            next_row = locations.get(row[varied] + 2)
            if next_row is None:
                continue
            before, after = row.get(kind + "_mev"), next_row.get(kind + "_mev")
            if before is not None and after is not None and before > 0 and after <= 0:
                record = dict(kind=kind, fixed_coordinate=fixed, fixed_value=value,
                              last_positive=row["case"], first_nonpositive=next_row["case"],
                              last_positive_Z=row["Z"], last_positive_N=row["N"],
                              first_nonpositive_Z=next_row["Z"], first_nonpositive_N=next_row["N"],
                              last_positive_separation_mev=before, first_nonpositive_separation_mev=after,
                              last_positive_lambda_mev=row.get("lambda_n_mev" if kind == "S2n" else "lambda_p_mev"),
                              near_threshold=min(abs(before), abs(after)) < .5,
                              status="finite_basis_sign_change_needs_refinement")
                chain_crossings.append(record)
        crossings.extend(chain_crossings)
        accepted = [r for r in chain if r["accepted"]]
        known = [r for r in accepted if r.get(kind + "_mev") is not None]
        missing = [r["case"] for r in chain if not r["accepted"]]
        reentries = []
        for row in chain:
            nxt = locations.get(row[varied] + 2)
            a, b = row.get(kind + "_mev"), nxt.get(kind + "_mev") if nxt else None
            if a is not None and b is not None and a <= 0 < b:
                reentries.append([row["case"], nxt["case"]])
        limits.append(dict(kind=kind, fixed_coordinate=fixed, fixed_value=value,
            positive_to_nonpositive_crossings=len(chain_crossings), reentries=reentries,
            failed_or_unknown=missing,
            last_scanned=chain[-1]["case"],
            last_known_separation_mev=known[-1][kind + "_mev"] if known else None,
            coverage_status="crossing_found" if chain_crossings else "no_sign_change_bracketed",
            no_crossing_is_not_a_drip_line=True))
    return crossings, limits


def even_isobar_minima(rows):
    accepted = [r for r in rows if r["accepted"]]
    index = {(r["Z"], r["N"]): r for r in accepted}
    result = []
    for a in sorted({r["A"] for r in accepted}):
        isobars = [r for r in accepted if r["A"] == a]
        candidate = min(isobars, key=lambda r: r["isobar_atomic_mass_offset_mev"])
        c = candidate["isobar_atomic_mass_offset_mev"]
        minus = index.get((candidate["Z"]-2, candidate["N"]+2))
        plus = index.get((candidate["Z"]+2, candidate["N"]-2))
        result.append(dict(A=a, case=candidate["case"], Z=candidate["Z"], N=candidate["N"],
            compared_even_isobars=len(isobars),
            localization_and_known_channels_compatible=bool(candidate["lambda_n_mev"] < 0
                and candidate["lambda_p_mev"] < 0 and not any(candidate.get(key) is not None
                    and candidate[key] <= 0 for key in ("S2n_mev", "S2p_mev"))),
            both_neighbouring_even_isobars_computed=minus is not None and plus is not None,
            mass_rise_towards_smaller_Z_mev=minus["isobar_atomic_mass_offset_mev"]-c if minus else None,
            mass_rise_towards_larger_Z_mev=plus["isobar_atomic_mass_offset_mev"]-c if plus else None,
            scope="minimum among sampled even-even isobars; beta/alpha/fission stability untested"))
    return result


def localization_crossings(rows):
    """Keep chemical-potential thresholds distinct from separation thresholds."""
    result = []
    for species, fixed, varied in (("n", "Z", "N"), ("p", "N", "Z")):
        key = f"lambda_{species}_mev"
        for value in sorted({r[fixed] for r in rows}):
            chain = {r[varied]: r for r in rows if r[fixed] == value and r["accepted"]}
            for coordinate, row in sorted(chain.items()):
                nxt = chain.get(coordinate+2)
                if nxt and row[key] < 0 <= nxt[key]:
                    result.append(dict(species=species, fixed_coordinate=fixed, fixed_value=value,
                        last_negative=row["case"], first_nonnegative=nxt["case"],
                        before_mev=row[key], after_mev=nxt[key],
                        scope="finite-basis localization diagnostic; not an independent measured drip line"))
    return result


def density_observables(state, result):
    r, w = state["r"], state["w"]
    # Profiles use the saved radial quadrature; no different integration rule.
    profiles = np.load(Path(result["_directory"]) / "profiles.npz")
    density = np.stack([profiles["rho_n_fm3"], profiles["rho_p_fm3"]])
    profiles.close()
    wr2 = 4 * np.pi * w * r*r
    numbers = density @ wr2
    cumulative = np.cumsum(density * wr2, axis=1)
    quantiles = np.array([[np.interp(q*numbers[t], cumulative[t], r) for q in (.5, .9, .99)]
                          for t in (0, 1)])
    core_edge = max(5., float(quantiles[1, 1] + 2.))
    neutron_core_edge = max(5., float(quantiles[0, 1] + 2.))
    outside = r > core_edge
    output = {f"R{int(q*100)}_{label}_fm": float(quantiles[t, i])
              for t, label in ((0, "n"), (1, "p")) for i, q in enumerate((.5, .9, .99))}
    for t, label in ((0, "n"), (1, "p")):
        for radius in (6., 8., 10.):
            output[f"{label}_beyond_{int(radius)}fm"] = float(np.sum(wr2[r > radius]*density[t, r > radius]))
    output["tail_core_radius_fm"] = core_edge
    output["neutrons_beyond_core_plus_2fm"] = float(np.sum(wr2[outside]*density[0, outside]))
    output["proton_tail_core_radius_fm"] = neutron_core_edge
    output["protons_beyond_neutron_core_plus_2fm"] = float(np.sum(
        wr2[r > neutron_core_edge]*density[1, r > neutron_core_edge]))
    output["density_integral_n"] = float(numbers[0])
    output["density_integral_p"] = float(numbers[1])
    return output


def low_l_tail(state, space, radius, species="neutron"):
    r, w = space.r, space.w
    n_tail = low_tail = 0.
    t = 0 if species == "neutron" else 1
    for k in space.kappas:
        b, rho = space.basis[k], state[f"rho_{t}_{k}"]
        radial = np.sum((b @ rho)*b, axis=(0, 2))
        exterior = float(2*abs(k)*np.sum(w[r > radius]*radial[r > radius]))
        n_tail += exterior
        ell = k if k > 0 else -k-1
        if ell <= 1:
            low_tail += exterior
    return {f"{species}_tail_from_normal_matrix": n_tail,
            f"low_l_{species}s_in_tail": low_tail,
            f"low_l_fraction_of_{species}_tail": low_tail/n_tail if n_tail > 1e-12 else 0.}
