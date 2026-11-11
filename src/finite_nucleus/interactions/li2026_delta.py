"""Traceable Table-I models from Li et al., arXiv:2608.13902v1.

The paper studies uniform matter, not finite-nucleus fits. Its Eq. (2)
uses sigma/omega amplitudes at rho0 whereas Table I labels them at zero
density. Both readings are exposed explicitly. Meson masses not given in
Table I are external assumptions and are recorded in every model identity.
No published PKO/PKA entry is changed or registered by this module.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Real

from finite_nucleus.constants import HBARC
from .delta_channel import ConstantDeltaExtension
from .parameters import DDParameters


PAPER_TITLE = "Role of the δ Meson in Softening the Symmetry Energy within the DDRHF Model"
PAPER_SOURCE = "references/2608.13902v1.pdf-1f149e91-2c7c-41d1-8115-202109f1a6b4/full.md"
MODEL_NAMES = ("RHF-NK1", "RHF-NK1-DELTA", "RHF-NK2", "RHF-NK2-DELTA")
DEFAULT_MASSES_MEV = {
    "M": 938.9, "m_omega": 783.0, "m_rho": 769.0,
    "m_pi": 138.0, "m_delta": 980.0,
}

# Values are the printed Table-I digits, without inferred extra precision.
_TABLE_I = {
    "RHF-NK1": {
        "rho0": .1550, "m_sigma": 541.4493,
        "g_sigma_table": 8.1814, "g_omega_table": 10.0446,
        "a_sigma": .8964, "b_sigma": 12.1538,
        "c_sigma": 10.8202, "d_sigma": .1755,
        "a_omega": .9386, "b_omega": 3.2379,
        "c_omega": 3.0045, "d_omega": .3331,
        "g_rho": 4.2595, "a_rho": .9520,
        "rho_tensor_vertex_fm": 1.1059, "a_rho_tensor": .2275,
        "f_pi": 1.3248, "a_pi": 1.4845, "g_delta": 0.,
    },
    "RHF-NK2": {
        "rho0": .1645, "m_sigma": 535.0394,
        "g_sigma_table": 7.7963, "g_omega_table": 9.4614,
        "a_sigma": .9981, "b_sigma": 15.1500,
        "c_sigma": 15.1197, "d_sigma": .1485,
        "a_omega": .9991, "b_omega": 2.9831,
        "c_omega": 2.9798, "d_omega": .3345,
        "g_rho": 2.1604, "a_rho": .6569,
        "rho_tensor_vertex_fm": .9097, "a_rho_tensor": .3831,
        "f_pi": 1.4321, "a_pi": .5059, "g_delta": 0.,
    },
}
_DELTA_REFITS = {
    "RHF-NK1": {"g_omega_table": 9.0387, "g_rho": 7.4242,
                "a_rho": .4833, "rho_tensor_vertex_fm": .4467,
                "f_pi": .0028, "g_delta": 5.4281},
    "RHF-NK2": {"g_omega_table": 8.5418, "g_rho": 6.9236,
                "a_rho": .4103, "rho_tensor_vertex_fm": .4831,
                "f_pi": .5851, "g_delta": 5.7828},
}
_TABLE_II = {
    "RHF-NK1": {"rho0_fm3": .155, "energy_per_particle_mev": -15.823,
                "K_mev": 267.568, "Q_sat_mev": 324.377,
                "Mstar_over_M": .638, "E_sym_mev": 32.198,
                "L_mev": 73.717, "K_sym_mev": 110.090},
    "RHF-NK1-DELTA": {"rho0_fm3": .155, "energy_per_particle_mev": -15.830,
                      "K_mev": 267.543, "Q_sat_mev": -407.518,
                      "Mstar_over_M": .639, "E_sym_mev": 32.185,
                      "L_mev": 31.935, "K_sym_mev": -49.675},
    "RHF-NK2": {"rho0_fm3": .165, "energy_per_particle_mev": -15.877,
                "K_mev": 250.643, "Q_sat_mev": 36.159,
                "Mstar_over_M": .656, "E_sym_mev": 30.788,
                "L_mev": 72.960, "K_sym_mev": 68.545},
    "RHF-NK2-DELTA": {"rho0_fm3": .165, "energy_per_particle_mev": -15.879,
                      "K_mev": 250.649, "Q_sat_mev": -349.770,
                      "Mstar_over_M": .645, "E_sym_mev": 30.768,
                      "L_mev": 31.990, "K_sym_mev": -59.242},
}


def _density_factor(table, channel, x):
    y = x + table["d_" + channel]
    return (table["a_" + channel]
            * (1. + table["b_" + channel] * y * y)
            / (1. + table["c_" + channel] * y * y))


@dataclass(frozen=True)
class Li2026Model:
    """Resolved paper parameters plus explicit assumptions and delta vertex."""

    parameters: DDParameters
    delta: ConstantDeltaExtension
    metadata: dict

    def to_configuration(self, z, n, *, output_directory, calculation="rhfb",
                         solver_options=None, output_options=None):
        """Export a standard configuration through full parameter overrides.

        PKA1 is a transport label only. All numerical fields are overridden
        and the untouched PKA1 set remains available for a true comparator.
        Save ``metadata`` beside the run to retain the actual paper-model
        identity, because the configuration schema has no provenance field.
        """
        if calculation not in ("rhf", "rhfb"):
            raise ValueError("Paper models require calculation='rhf' or 'rhfb'")
        if any(isinstance(v, bool) or not isinstance(v, int)
               or v < 2 or v % 2 for v in (z, n)):
            raise ValueError("Require positive even N and Z >= 2")
        if output_directory is None or not str(output_directory):
            raise ValueError("output_directory must be nonempty")
        solver_options = {} if solver_options is None else dict(solver_options)
        protected = {"parameter_set", "delta_extension", "physical_profile",
                     "resolved_parameter_profile", "z", "n"}
        if protected & solver_options.keys():
            raise ValueError("Solver options cannot replace paper-model identity or nucleus")
        scales = ("fock_scale", "isovector_fock_scale", "pion_vertex_scale",
                  "rho_tensor_vertex_scale")
        if any(key in solver_options and solver_options[key] != 1. for key in scales):
            raise ValueError("Paper-model configurations require all physical vertices and Fock terms")
        output_options = {} if output_options is None else dict(output_options)
        if "directory" in output_options:
            raise ValueError("Pass output_directory explicitly")
        delta = {"type": "constant", **asdict(self.delta)}
        solver = {"parameter_set": "PKA1", "z": z, "n": n,
                  "delta_extension": delta, **solver_options}
        return {"schema_version": 1, "calculation": calculation,
                "solver": solver,
                "parameter_overrides": {key: value for key, value in
                                        asdict(self.parameters).items() if key != "name"},
                "output": {"directory": str(output_directory), **output_options}}


def build_model(name, *, amplitude_reference="rho0", masses=None):
    """Resolve a Table-I model without modifying global parameter tables.

    ``zero`` takes the Table-I labels literally and converts the sigma/omega
    amplitudes to the stored rational-function prefactors. The default,
    ``rho0``, follows Eq. (2) and agrees with the Table-II nuclear-matter
    checks under the recorded mass assumptions. This numerical evidence is
    not an author-confirmed resolution of the inconsistent Table-I labels.
    Printed ``a`` coefficients are never renormalized.

    ``masses`` accepts positive MeV overrides for M, m_omega, m_rho, m_pi,
    and m_delta. These quantities are not specified in the supplied paper.
    The sigma mass is the model-specific value explicitly printed in Table I.
    """
    if not isinstance(name, str) or name.strip().upper() not in MODEL_NAMES:
        raise ValueError("Unknown paper model; choose " + ", ".join(MODEL_NAMES))
    name = name.strip().upper()
    if amplitude_reference not in ("zero", "rho0"):
        raise ValueError("amplitude_reference must be 'zero' or 'rho0'")
    if masses is not None and not isinstance(masses, dict):
        raise ValueError("masses must be a mapping of explicit MeV assumptions")
    supplied_masses = {} if masses is None else dict(masses)
    unknown = set(supplied_masses) - set(DEFAULT_MASSES_MEV)
    if unknown:
        raise ValueError("Unknown mass assumptions: " + ", ".join(sorted(map(str, unknown))))
    resolved_masses = dict(DEFAULT_MASSES_MEV) | supplied_masses
    if any(isinstance(v, bool) or not isinstance(v, Real)
           or not math.isfinite(float(v)) or v <= 0 for v in resolved_masses.values()):
        raise ValueError("Mass assumptions must be finite positive MeV values")
    resolved_masses = {k: float(v) for k, v in resolved_masses.items()}
    base_name = name.removesuffix("-DELTA")
    table = dict(_TABLE_I[base_name])
    if name.endswith("-DELTA"):
        table.update(_DELTA_REFITS[base_name])
    amplitudes = {}
    for channel in ("sigma", "omega"):
        amplitudes["g_" + channel] = table["g_" + channel + "_table"]
        if amplitude_reference == "zero":
            amplitudes["g_" + channel] /= _density_factor(table, channel, 0.)
    f_rho = table["rho_tensor_vertex_fm"] * 2. * resolved_masses["M"] / HBARC
    table_fields = {key: value for key, value in table.items()
                    if key not in ("g_sigma_table", "g_omega_table",
                                   "rho_tensor_vertex_fm", "g_delta")}
    parameters = DDParameters(
        name=name, **table_fields, **amplitudes,
        **{k: v for k, v in resolved_masses.items() if k != "m_delta"},
        kappa_rho=f_rho / table["g_rho"],
    )
    delta = ConstantDeltaExtension(
        mass_mev=resolved_masses["m_delta"], coupling=table["g_delta"],
        label="li2026-" + name.lower() + "-constant-delta",
    )
    metadata = {
        "schema": "li2026-delta-model-v1", "model": name,
        "paper": {"title": PAPER_TITLE, "arxiv": "2608.13902v1",
                  "local_source": PAPER_SOURCE, "parameters": "Table I",
                  "density_laws": "Eqs. (2)-(4)", "bulk_reference": "Table II"},
        "amplitude_reference": amplitude_reference,
        "amplitude_reference_status": "Table I says g(0); Eq. (2) says g(rho0); both interpretations are exposed",
        "printed_table_i": table | {"a_delta": 0.},
        "density_factors_at_zero": {c: _density_factor(table, c, 0.) for c in ("sigma", "omega")},
        "density_factors_at_rho0": {c: _density_factor(table, c, 1.) for c in ("sigma", "omega")},
        "mass_assumptions_mev": resolved_masses,
        "mass_assumption_sources": {k: ("explicit caller assumption" if k in supplied_masses
                                        else "existing repository PKO/PKA convention; delta extension convention")
                                    for k in resolved_masses},
        "mass_status": "M, m_omega, m_rho, m_pi and m_delta are not specified in the supplied paper",
        "rho_tensor_conversion": "f_rho(0)=Table-I[f_rho(0)/(2M) in fm]*2*M(MeV)/HBARC(MeV fm)",
        "delta_vertex_convention": delta.settings()["vertex_convention"],
        "paper_saturation": dict(_TABLE_II[name]),
        "finite_nucleus_status": "Predictive extension of a uniform-matter fit; no finite-nucleus calibration or validation in this paper",
        "parameters": asdict(parameters), "delta_extension": delta.settings(),
        "configuration_transport_label": "PKA1 with every numerical parameter overridden; this is not the published PKA1 interaction",
    }
    payload = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
    metadata["sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return Li2026Model(parameters, delta, metadata)
