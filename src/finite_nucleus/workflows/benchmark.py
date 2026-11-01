"""Independent bulk and thermodynamic checks against printed literature."""

from dataclasses import asdict
import numpy as np
from scipy.optimize import minimize_scalar

from finite_nucleus.solvers.matter import solve_matter

# Sun et al. Table III; precision is that of the printed table.
REFERENCES = {
    "PKO1": {"density": 0.1520, "energy_per_particle": -15.996,
             "incompressibility": 250.239, "symmetry_energy": 34.371},
    "PKO2": {"density": 0.1510, "energy_per_particle": -16.027,
             "incompressibility": 249.597, "symmetry_energy": 32.492},
    "PKO3": {"density": 0.1530, "energy_per_particle": -16.041,
             "incompressibility": 262.469, "symmetry_energy": 32.987},
}
TOLERANCES = {"density": 1e-4, "energy_per_particle": 0.01,
              "incompressibility": 0.15, "symmetry_energy": 0.08}


def saturation(parameter_set="PKO1", points=48):
    """Locate minimum, then take five-point density/isospin derivatives."""
    def e(rho, alpha=0):
        return solve_matter(rho, alpha, parameter_set, points=points).energy_per_particle

    minimum = minimize_scalar(e, bounds=(0.12, 0.19), method="bounded",
                              options={"xatol": 1e-10})
    if not minimum.success:
        raise RuntimeError("Saturation search did not converge")
    rho, e0 = float(minimum.x), float(minimum.fun)
    h, a = 0.0003, 0.015
    curvature = (-e(rho+2*h)+16*e(rho+h)-30*e0+16*e(rho-h)-e(rho-2*h))/(12*h*h)
    symmetry = (-e(rho, 2*a)+16*e(rho, a)-30*e0+16*e(rho, -a)-e(rho, -2*a))/(24*a*a)
    state = solve_matter(rho, 0, parameter_set, points=points)
    values = {"density": rho, "energy_per_particle": e0,
              "incompressibility": 9*rho*rho*curvature, "symmetry_energy": symmetry}
    reference = REFERENCES[parameter_set.upper()]
    errors = {key: values[key]-reference[key] for key in values}
    checks = {key: abs(errors[key]) <= TOLERANCES[key] for key in errors}
    return {"parameter_set": parameter_set.upper(), "calculated": values,
            "reference": reference, "error": errors, "tolerance": TOLERANCES,
            "checks": checks, "passed": all(checks.values()),
            "state_at_saturation": asdict(state)}


def thermodynamic_check(density=0.152, asymmetry=0.4, parameter_set="PKO1", points=48):
    """Chemical potentials vs independent partial density derivatives.

    Uses separate converged solves, not the self-energy expressions under test.
    Interior compositions only; pure-species boundaries need one-sided limits.
    """
    if abs(asymmetry) >= 1:
        raise ValueError("Thermodynamic check requires both species present")
    base = solve_matter(density, asymmetry, parameter_set, points=points)
    nn, np_ = density*(1+asymmetry)/2, density*(1-asymmetry)/2
    h = min(1e-5, nn/10, np_/10)

    def energy(n, p):
        return solve_matter(n+p, (n-p)/(n+p), parameter_set, points=points).energy_density

    numerical_mu = {}
    for species in ("n", "p"):
        def displaced(k):
            return energy(nn+k*h, np_) if species == "n" else energy(nn, np_+k*h)
        numerical_mu[species] = (displaced(-2)-8*displaced(-1)+8*displaced(1)-displaced(2))/(12*h)
    mu_error = {sp: base.chemical_potentials[sp]-numerical_mu[sp] for sp in numerical_mu}
    dr = density*1e-4
    eplus = solve_matter(density+dr, asymmetry, parameter_set, points=points).energy_per_particle
    eminus = solve_matter(density-dr, asymmetry, parameter_set, points=points).energy_per_particle
    numerical_pressure = density**2*(eplus-eminus)/(2*dr)
    pressure_error = base.pressure-numerical_pressure
    return {"parameter_set": parameter_set, "density": density, "asymmetry": asymmetry,
            "chemical_potentials": base.chemical_potentials,
            "numerical_chemical_potentials": numerical_mu,
            "chemical_potential_error_mev": mu_error,
            "pressure": base.pressure, "numerical_pressure": numerical_pressure,
            "pressure_error": pressure_error,
            "rearrangement_mev": base.rearrangement,
            "passed": max(abs(v) for v in mu_error.values()) < 2e-5 and abs(pressure_error) < 2e-6}


def run_benchmarks(points=48):
    bulk = [saturation(name, points) for name in REFERENCES]
    thermodynamics = [thermodynamic_check(parameter_set=name, points=points) for name in REFERENCES]
    convergence = []
    for name in REFERENCES:
        # High density/asymmetry challenges the pion angular kernel more than saturation.
        states = [solve_matter(0.30, 0.7, name, points=n) for n in (24, 48, 80)]
        difference = abs(states[-1].energy_per_particle-states[-2].energy_per_particle)
        convergence.append({"parameter_set": name, "points": [24, 48, 80],
                            "energy_per_particle": [s.energy_per_particle for s in states],
                            "last_difference_mev": difference, "passed": difference < 1e-5})
    return {"source": "https://arxiv.org/abs/0910.4236 (Table III)",
            "scope": "homogeneous zero-temperature nucleonic DDRHF; no finite nuclei",
            "points": points, "bulk": bulk, "thermodynamics": thermodynamics,
            "quadrature_convergence": convergence,
            "passed": all(row["passed"] for rows in (bulk, thermodynamics, convergence) for row in rows)}
