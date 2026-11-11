#!/usr/bin/env python3
"""Postprocess accepted RHFB Ca48/Pb208 states into CREX/PREX-II asymmetries."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
from finite_nucleus.constants import ALPHA, HBARC
from finite_nucleus.observables.parity_violating import (
    FERMI_FM2, acceptance_average, current_transforms, inverse_transform,
    lab_to_cm, phase_response, radial_potentials, scattering_observables,
)

MODELS = ("RHF-NK1", "RHF-NK1-DELTA", "RHF-NK2", "RHF-NK2-DELTA", "PKO1", "PKO2", "PKO3", "PKA1")
KINEMATICS = {
    "Ca48": dict(energy_mev=2180., q_fm_inverse=.8733, weak_charge=-26.,
                 experiment_ppb=2668., stat_ppb=106., syst_ppb=40.,
                 arxiv="2205.11593", acceptance="CREX_AcceptanceFunction.txt"),
    "Pb208": dict(energy_mev=953., q_fm_inverse=np.sqrt(.00616)/(HBARC/1000),
                  weak_charge=-117.9, experiment_ppb=550., stat_ppb=16., syst_ppb=8.,
                  arxiv="2102.10767", acceptance="PREX-2_AcceptanceFunction.txt"),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_currents(run, spacing=.05):
    result, config = read(run/"result.json"), read(run/"resolved_config.json")
    if not result["converged"] or result["mode"] != "rhfb":
        raise ValueError(f"A converged RHFB state is required: {run}")
    settings, nucleus = config["solver"], result["nucleus"]
    with np.load(run/"state.npz", allow_pickle=False) as data:
        identity = json.loads(str(data["restart_metadata_json"].item()))
        b = identity["basis"]["oscillator_length"]
        basis = DiracOscillatorBasis(nucleus["A"], shells=settings["shells"],
            kappa_max=settings["kappa_max"], spacing=spacing, radius=settings["radius"],
            oscillator_length=b, parameter_set=settings["parameter_set"])
        vector, tensor = np.zeros((2, len(basis.r))), np.zeros((2, len(basis.r)))
        for species in (0, 1):
            for kappa in basis.kappas:
                normal = data[f"rho_{species}_{kappa}"]
                up, low = basis.basis[kappa]
                factor = 2*abs(kappa)
                vector[species] += factor*(np.einsum("ri,ij,rj->r", up, normal, up)
                                           +np.einsum("ri,ij,rj->r", low, normal, low))
                tensor[species] += 2*factor*np.einsum("ri,ij,rj->r", up, normal, low)
    r = np.r_[0., basis.r]
    vector, tensor = np.c_[np.zeros(2), vector], np.c_[np.zeros(2), tensor]
    numbers = simpson(vector, x=r, axis=1)
    np.testing.assert_allclose(numbers, [nucleus["N"], nucleus["Z"]], atol=2e-6, rtol=0)
    # Remove round-off in normalizations, with the same factor for both currents.
    scale = np.array([nucleus["N"], nucleus["Z"]])/numbers
    vector *= scale[:, None]
    tensor *= scale[:, None]
    return r, vector, tensor, result, config, numbers


def evaluate_case(run, nucleus, acceptance_path, *, fine=False, include_spin_orbit=True,
                  weak_scale=0., coulomb_lmax=4000, nmax_extra=0, matching_radius=24.):
    kin = KINEMATICS[nucleus]
    r, vector, tensor, result, config, numbers = load_currents(run, .025 if fine else .05)
    q = np.linspace(0, 12, 1201 if fine else 601)
    charge_q, weak_q = current_transforms(q, r, vector, tensor,
        mass_mev=config["resolved_parameters"]["M"], include_spin_orbit=include_spin_orbit)
    weak_scale_factor = kin["weak_charge"]/weak_q[0]
    weak_q *= weak_scale_factor
    rout = np.linspace(0, matching_radius, round(matching_radius/(.02 if fine else .04))+1)
    rho_ch, rho_w = inverse_transform(q, charge_q, rout), inverse_transform(q, weak_q, rout)
    potential, axial, z_integral = radial_potentials(rout, rho_ch, rho_w)
    z, n, mass = result["nucleus"]["Z"], result["nucleus"]["N"], result["nucleus"]["A"]
    np.testing.assert_allclose(z_integral, z, atol=2e-5, rtol=0)
    weak_integral = 4*np.pi*simpson(rout*rout*rho_w, x=rout)
    np.testing.assert_allclose(weak_integral, kin["weak_charge"], atol=2e-5, rtol=0)
    target_mass = mass*config["resolved_parameters"]["M"]+result["energy_with_microscopic_cm"]
    table = np.loadtxt(acceptance_path, skiprows=1 if nucleus == "Ca48" else 0)
    angles_lab, acceptance = np.deg2rad(table[:, 0]), table[:, 1]
    k, angles_cm, jacobian = lab_to_cm(kin["energy_mev"], target_mass, angles_lab)
    nmax = int(np.ceil(k*15)+20+nmax_extra)
    s, response = phase_response(k, potential, axial, matching_radius, z_integral,
        nmax=nmax, rtol=4e-11 if fine else 2e-10, max_step=.02 if fine else .04,
        weak_scale=weak_scale)
    apv, dsigma_cm = scattering_observables(k, z_integral, s, response, angles_cm,
                                           coulomb_lmax=coulomb_lmax)
    dsigma_lab = dsigma_cm*jacobian
    average = acceptance_average(angles_lab, acceptance, dsigma_lab, apv)
    q_angles = 2*k*np.sin(angles_cm/2)
    ch_angles = CubicSpline(q, charge_q)(q_angles)
    w_angles = CubicSpline(q, weak_q)(q_angles)
    born = -FERMI_FM2*q_angles*q_angles/(4*np.pi*ALPHA*np.sqrt(2))*w_angles/ch_angles*1e9
    mott = (ALPHA/(2*k))**2*np.cos(angles_cm/2)**2/np.sin(angles_cm/2)**4
    born_cross = mott*ch_angles**2*jacobian
    qref = kin["q_fm_inverse"]
    fch = float(CubicSpline(q, charge_q)(qref)/z)
    fw = float(CubicSpline(q, weak_q)(qref)/kin["weak_charge"])
    weights = np.sin(angles_lab)*acceptance*dsigma_lab
    row = dict(model=run.name.rsplit("_", 1)[0], nucleus=nucleus,
        apv_dwba_ppb=average,
        apv_pwba_acceptance_ppb=acceptance_average(angles_lab, acceptance, born_cross, born),
        apv_pwba_reference_ppb=float(-FERMI_FM2*qref*qref/(4*np.pi*ALPHA*np.sqrt(2))
            *kin["weak_charge"]/z*fw/fch*1e9),
        f_charge_reference=fch, f_weak_reference=fw, f_charge_minus_weak=fch-fw,
        experiment_ppb=kin["experiment_ppb"], experiment_stat_ppb=kin["stat_ppb"],
        experiment_syst_ppb=kin["syst_ppb"], theory_minus_experiment_ppb=average-kin["experiment_ppb"],
        neutron_skin_fm=result["neutron_rms_radius"]-result["proton_rms_radius"],
        mean_angle_deg=float(weights @ table[:, 0]/weights.sum()),
        mean_q2_gev2=float(weights @ (q_angles*HBARC/1000)**2/weights.sum()),
        weak_charge=kin["weak_charge"], weak_density_rescale=float(weak_scale_factor),
        charge_integral=z_integral, weak_integral=float(weak_integral),
        reconstructed_neutrons=float(numbers[0]), reconstructed_protons=float(numbers[1]),
        nmax=nmax, maximum_phase_response=float(np.max(np.abs(response))),
        matching_radius_fm=matching_radius, spin_orbit=include_spin_orbit,
        massless_electron=True, center_of_mass_density_correction=False)
    curves = dict(angle_lab_deg=table[:, 0], acceptance=acceptance, apv_dwba_ppb=apv,
                  dsigma_dwba_fm2_sr=dsigma_lab, apv_pwba_ppb=born, dsigma_pwba_fm2_sr=born_cross)
    return row, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"output/li2026_delta_comparison_20261101")
    parser.add_argument("--output", type=Path, default=ROOT/"validation/apv_crex_prex_20261103")
    parser.add_argument("--acceptance-directory", type=Path, default=ROOT/"examples/parity_violation")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--nuclei", nargs="+", choices=list(KINEMATICS), default=list(KINEMATICS))
    parser.add_argument("--fine", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Use a new output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    for nucleus in args.nuclei:
        apath = args.acceptance_directory/KINEMATICS[nucleus]["acceptance"]
        hashes[str(apath)] = sha(apath)
        for model in args.models:
            run = args.source/"runs"/f"{model}_{nucleus}"
            row, curves = evaluate_case(run, nucleus, apath, fine=args.fine)
            rows.append(row)
            np.savez_compressed(args.output/f"{model}_{nucleus}_angular.npz", **curves)
            write(args.output/f"{model}_{nucleus}.json", row)
            for filename in ("result.json", "resolved_config.json", "state.npz", "profiles.npz"):
                hashes[str(run/filename)] = sha(run/filename)
            print(f"{model:16s} {nucleus:5s} DWBA={row['apv_dwba_ppb']:.3f} ppb "
                  f"PWBA={row['apv_pwba_acceptance_ppb']:.3f} ppb", flush=True)
    write(args.output/"summary.json", rows)
    with (args.output/"summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for p in (Path(__file__), ROOT/"src/finite_nucleus/observables/parity_violating.py"):
        hashes[str(p)] = sha(p)
    write(args.output/"provenance.json", dict(generated_utc=datetime.now(timezone.utc).isoformat(),
        kinematics=KINEMATICS, fine=args.fine, source_sha256=hashes,
        method="Massless Dirac Coulomb distorted waves and first-order weak response; official angular acceptance",
        current="Relativistic one-body vector plus tensor currents, dipole/Galster form factors, zero strangeness",
        weak_charge_policy="PDG2020 nucleon charges (-0.9890,0.0711); full weak density uniformly rescaled to experiment-specific QW, approximating gamma-Z spatial dependence by an overall factor",
        limitations=["No removal of nuclear center-of-mass motion from densities",
                     "No two-body electroweak currents or nuclear dispersion correction",
                     "No theoretical, form-factor, or basis-extrapolation uncertainty estimated",
                     "Finite electron mass omitted, with m_e/E below 0.00054",
                     "Acceptance tables include experiment simulations; no separate event-level radiative transport"],
        software=dict(numpy=np.__version__)))


if __name__ == "__main__":
    main()
