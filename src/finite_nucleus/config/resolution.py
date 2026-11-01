"""Validate configuration and resolve solver calls without starting a run."""
import dataclasses
import inspect
import math


BUILTINS = ("PKO1", "PKO2", "PKO3", "PKA1", "DD-ME1", "DD-ME2", "DD-LZ1", "FSUGOLD", "FSUGOLD2", "NL3")

def reject_unknown(values, allowed, where):
    if not isinstance(values, dict):
        raise ValueError(f"{where} must be an object")
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {where} keys: {sorted(unknown)}")

def resolve(config):
    from finite_nucleus.solvers.spherical import solve_spherical
    from finite_nucleus.solvers.rhfb import solve_rhfb
    from finite_nucleus.interactions.parameters import get_parameters
    reject_unknown(config, {"schema_version", "calculation", "solver", "parameter_overrides", "resolved_parameters", "output"}, "configuration")
    if config.get("schema_version", 1) != 1:
        raise ValueError("Only schema_version=1 is supported")
    selected_name = config.get("solver", {}).get("parameter_set", "PKO2")
    mode = config.get("calculation", get_parameters(selected_name).fitted_ph_mode).lower()
    if mode not in ("rh", "rhf", "rhb", "rhfb"):
        raise ValueError("calculation must be rh, rhf, rhb or rhfb")
    paired = mode in ("rhb", "rhfb")
    function = solve_rhfb if paired else solve_spherical
    sig = inspect.signature(function)
    options = dict(config.get("solver", {}))
    allowed = set(sig.parameters) - {"progress", "checkpoint", "mode"}
    reject_unknown(options, allowed, "solver")
    resolved = {k: p.default for k, p in sig.parameters.items()
                if k in allowed and p.default is not inspect.Parameter.empty}
    resolved.update(options)
    resolved["parameter_set"] = str(resolved["parameter_set"]).strip().upper()
    name = resolved["parameter_set"]
    if name not in BUILTINS:
        raise ValueError(f"Choose a published built-in parameter set: {BUILTINS}")
    overrides = config.get("parameter_overrides", {})
    reject_unknown(overrides, {f.name for f in dataclasses.fields(get_parameters(name))} - {"name"}, "parameter_overrides")
    if overrides and any(resolved.get(k) is not None for k in ("physical_profile", "resolved_parameter_profile")):
        raise ValueError("Do not combine parameter_overrides and resolved profiles")
    parameters = dataclasses.replace(get_parameters(name), **overrides)
    from finite_nucleus.interactions.parameters import NonlinearParameters
    if isinstance(parameters, NonlinearParameters) and any(resolved.get(k) is not None for k in ('physical_profile','resolved_parameter_profile','delta_extension')):
        raise ValueError('Nonlinear Hartree presets do not accept density-profile or delta extensions')
    if "resolved_parameters" in config and config["resolved_parameters"] != dataclasses.asdict(parameters):
        raise ValueError("Saved resolved_parameters differs from the selected parameter set/overrides")
    for field in dataclasses.fields(parameters):
        if field.name != "name":
            value = getattr(parameters, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid parameter {field.name}")
    if mode in ("rh", "rhb"):
        if "fock_scale" in options and options["fock_scale"] != 0:
            raise ValueError("Hartree mode requires fock_scale=0 (or omit it)")
        resolved["fock_scale"] = 0.
    if parameters.fitted_ph_mode == "rh" and resolved["fock_scale"] != 0:
        raise ValueError(f"{name} is a Hartree fit; select calculation=rh/rhb")
    output = {"directory": "output", "checkpoint": True, "profiles": True, "observables": None}
    reject_unknown(config.get("output", {}), output, "output")
    output.update(config.get("output", {}))
    if not isinstance(output["directory"], str) or not output["directory"]:
        raise ValueError("output.directory must be a nonempty string")
    if any(type(output[k]) is not bool for k in ("checkpoint", "profiles")):
        raise ValueError("output.checkpoint/profiles must be boolean")
    from finite_nucleus.observables.output_conventions import resolve_observables
    from finite_nucleus.solvers.solver_controls import validate_controls
    output["observables"] = resolve_observables(output["observables"], paired)
    validate_controls(resolved, paired)
    if resolved["checkpoint_interval"] and not output["checkpoint"]:
        raise ValueError("checkpoint_interval requires output.checkpoint=true")
    for key in ("z", "n", "shells", "kappa_max", "threads", "fock_outer_workers", "max_iterations"):
        value = resolved[key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if any(resolved[k] < 2 or resolved[k] % 2 for k in ("z", "n")):
        raise ValueError("Only even-even spherical nuclei with N,Z>=2 are supported")
    for key in ("radius", "spacing", "tolerance", "mixing"):
        if not isinstance(resolved[key], (int, float)) or not 0 < resolved[key] < float('inf'):
            raise ValueError(f"{key} must be finite and positive")
    if resolved["backend"] not in ("auto", "python", "fortran", "native"):
        raise ValueError("backend must be auto or python (legacy fortran/native aliases are accepted)")
    resolved["backend"] = "python"
    if resolved["scf"] not in ("anderson", "linear"):
        raise ValueError("scf must be anderson or linear")
    if resolved['mixing'] > 1:
        raise ValueError('mixing must be in (0,1]')
    if resolved['fock_acceleration'] not in ('auto','dense','lowrank'):
        raise ValueError('fock_acceleration must be auto, dense or lowrank')
    if paired:
        if resolved['pairing_force'] not in ('gogny_d1s','tmr'):
            raise ValueError('pairing_force must be gogny_d1s or tmr')
        if resolved['no_sea'] not in ('full','projected'):
            raise ValueError('no_sea must be full or projected')
        for key in ('pairing_strength','pairing_seed'):
            if not isinstance(resolved[key], (int,float)) or not 0 <= resolved[key] < float('inf'):
                raise ValueError(f'{key} must be finite and nonnegative')
        if not 0 < resolved['pairing_mixing'] <= 1:
            raise ValueError('pairing_mixing must be in (0,1]')
        if resolved['pairing_force']=='tmr':
            if resolved['pairing_components'] not in (None,'upper') or resolved['pairing_spin'] not in (None,'singlet'):
                raise ValueError('TMR requires upper components and singlet spin')
    call = dict(resolved)
    delta = call.get("delta_extension")
    if delta is not None:
        from finite_nucleus.interactions.delta_channel import ConstantDeltaExtension, ExponentialDeltaExtension, QuadraticExponentialDeltaExtension
        kinds = {"constant": ConstantDeltaExtension, "exponential": ExponentialDeltaExtension,
                 "quadratic-exponential": QuadraticExponentialDeltaExtension}
        data = dict(delta)
        kind = data.pop("type", "constant")
        if kind not in kinds:
            raise ValueError(f"Unknown delta_extension.type {kind}")
        call["delta_extension"] = kinds[kind](**data)
    if not paired:
        call["mode"] = mode
    return function, call, {"schema_version": 1, "calculation": mode, "solver": resolved,
        "parameter_overrides": overrides, "resolved_parameters": dataclasses.asdict(parameters), "output": output}

