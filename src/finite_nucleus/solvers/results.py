"""Result records shared by the spherical production and reference solvers."""
from dataclasses import dataclass


@dataclass
class SphericalResult:
    nucleus: dict
    parameter_set: str
    mode: str
    converged: bool
    iterations: int
    field_residual_mev: float
    energy_no_cm: float
    energy_cm_oscillator: float
    energy_with_oscillator_cm: float
    energy_cm_microscopic: float
    energy_with_microscopic_cm: float
    energy_with_long2006_componentwise_cm: float
    neutron_rms_radius: float
    proton_rms_radius: float
    charge_rms_radius_simple: float
    charge_rms_radius: float
    neutron_rms_radius_intrinsic: float
    proton_rms_radius_intrinsic: float
    center_of_mass: dict
    particle_numbers: dict
    direct_energies: dict
    exchange_energies: dict
    occupied_levels: list
    settings: dict
    validation_status: str
    variational_check: dict | None
