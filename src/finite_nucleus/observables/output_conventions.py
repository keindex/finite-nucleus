"""Explicit postprocessing conventions; never alter the variational functional."""
import math
from finite_nucleus.solvers.solver_controls import object_options, finite


def resolve_observables(options, paired=False):
    values = object_options(options, dict(energy_cm="microscopic", radius_cm="microscopic",
        proton_charge_r2_fm2=.64, neutron_charge_r2_fm2=0.), "output.observables")
    if values["energy_cm"] not in ("none", "oscillator", "microscopic", "long2006"):
        raise ValueError("energy_cm must be none, oscillator, microscopic or long2006")
    if paired and values["energy_cm"] == "long2006":
        raise ValueError("long2006 componentwise CM is available only for RH/RHF")
    if values["radius_cm"] not in ("none", "microscopic"):
        raise ValueError("radius_cm must be none or microscopic")
    finite(values["proton_charge_r2_fm2"], "proton_charge_r2_fm2", nonnegative=True)
    finite(values["neutron_charge_r2_fm2"], "neutron_charge_r2_fm2")
    return values


def selected_observables(result, options):
    values = resolve_observables(options, result["mode"] in ("rhb", "rhfb"))
    nucleus, cm = result["nucleus"], result["center_of_mass"]
    corrections = dict(none=0., oscillator=-.75*41*nucleus["A"]**(-1/3),
                       microscopic=cm["energy_cm_mev"])
    if values["energy_cm"] == "long2006":
        corrections["long2006"] = cm["energy_cm_long2006_componentwise_mev"]
    charge_r2 = result["proton_rms_radius"]**2 + values["proton_charge_r2_fm2"]
    charge_r2 += nucleus["N"]/nucleus["Z"]*values["neutron_charge_r2_fm2"]
    if values["radius_cm"] == "microscopic":
        charge_r2 += cm["proton_r2_correction"]
    if charge_r2 <= 0:
        raise ValueError("Selected charge-radius convention gives nonpositive squared radius")
    correction = corrections[values["energy_cm"]]
    return dict(energy_mev=result["energy_no_cm"]+correction, energy_cm_mev=correction,
                charge_rms_radius_fm=math.sqrt(charge_r2), conventions=values,
                scope="Postprocessing only; charge radius includes only the explicitly listed finite-size and CM terms")
