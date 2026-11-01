"""Validated production controls shared by spherical HF and HFB drivers."""
from dataclasses import asdict
import json
from pathlib import Path
import os
import numpy as np


def finite(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def object_options(value, defaults, name):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value)-set(defaults):
        raise ValueError(f"Unknown or invalid {name}; accepted keys: {sorted(defaults)}")
    return defaults | value


def initial_options(options):
    values = object_options(options, dict(upper_depth_mev=-60., lower_depth_mev=700.,
                                         radius_coefficient_fm=1.2, diffuseness_fm=.65), "initial_fields")
    for key, value in values.items():
        finite(value, key, positive=key in ("radius_coefficient_fm", "diffuseness_fm"))
    return values


def initial_fields(space, options):
    values = initial_options(options)
    exponent = (space.r-values["radius_coefficient_fm"]*space.mass_number**(1/3))/values["diffuseness_fm"]
    ws = 1/(1+np.exp(np.clip(exponent, -700, 700)))
    diagonal = np.array([values["upper_depth_mev"]*ws, values["lower_depth_mev"]*ws])
    return {(t, k): space.project_local(k, diagonal) for t in (0, 1) for k in space.kappas}, ws


def anderson_options(options):
    values = object_options(options, dict(history=6, start=3, regularization=1e-10,
        max_condition=1e10, max_coefficient_norm=100., max_step_factor=8., growth_limit=1.5,
        nondecrease_limit=None, backoff_factor=.5, coefficient_policy="fallback",
        ph_scale_mev=100., pp_scale_mev=1.), "anderson")
    finite(values["ph_scale_mev"], "ph_scale_mev", positive=True)
    finite(values["pp_scale_mev"], "pp_scale_mev", positive=True)
    finite(values["backoff_factor"], "backoff_factor", positive=True)
    if values["backoff_factor"] >= 1:
        raise ValueError("backoff_factor must be <1")
    from .scf_mixing import SafeguardedAnderson
    SafeguardedAnderson(**{k: v for k, v in values.items() if not k.endswith("_scale_mev")})
    return values


def make_accelerator(scf, mixing, options, pairing_mixing=None):
    values = anderson_options(options)
    if scf == "linear":
        if options:
            raise ValueError("anderson options require scf=anderson")
        return None
    from .scf_mixing import SafeguardedAnderson
    kwargs = {k: v for k, v in values.items() if not k.endswith("_scale_mev")}
    if pairing_mixing is None:
        return SafeguardedAnderson(rates=mixing, scales=values["ph_scale_mev"], **kwargs)
    return SafeguardedAnderson(rates={"ph": mixing, "pp": pairing_mixing},
        scales={"ph": values["ph_scale_mev"], "pp": values["pp_scale_mev"]}, **kwargs)


def pairing_options(force, options):
    if force == "tmr":
        values = object_options(options, dict(G=728., a_squared=.415, quadrature_order=None), "pairing_parameters")
        for key in ("G", "a_squared"):
            finite(values[key], key, positive=True)
        order = values["quadrature_order"]
        if order is not None and (type(order) is not int or order < 1):
            raise ValueError("quadrature_order must be a positive integer or null")
        return values
    from finite_nucleus.pairing.pairing import GognyParameters
    values = object_options(options, asdict(GognyParameters()), "pairing_parameters")
    return asdict(GognyParameters(**values))


def validate_controls(values, paired):
    """Validate before expensive kernels are built, also used by --dry-run."""
    initial_options(values.get("initial_fields"))
    anderson_options(values.get("anderson"))
    if values.get("scf") == "linear" and values.get("anderson"):
        raise ValueError("anderson options require scf=anderson")
    for name in ("energy_tolerance", "pairing_tolerance") if paired else ("energy_tolerance",):
        if values.get(name) is not None:
            finite(values[name], name, positive=True)
    interval = values.get("checkpoint_interval", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("checkpoint_interval must be a nonnegative integer")
    restart = values.get("restart_file")
    if restart is not None and (not isinstance(restart, (str, Path)) or not str(restart)):
        raise ValueError("restart_file must be a nonempty path or null")
    if restart is not None and values.get("initial_fields"):
        raise ValueError("restart_file and custom initial_fields are mutually exclusive")
    if paired:
        finite(values["number_tolerance"], "number_tolerance", positive=True)
        pairing_options(values["pairing_force"], values.get("pairing_parameters"))
        for species in ("n", "p"):
            strength = values.get(f"pairing_strength_{species}")
            strength = values["pairing_strength"] if strength is None else strength
            seed = values.get(f"pairing_seed_{species}")
            seed = values["pairing_seed"] if seed is None else seed
            finite(strength, f"pairing_strength_{species}", nonnegative=True)
            finite(seed, f"pairing_seed_{species}", nonnegative=True)
            if restart is None and strength > 0 and seed == 0:
                raise ValueError(f"Active {species} pairing requires a nonzero seed")


def energy_converged(history, tolerance):
    return tolerance is None or (len(history) > 1 and
        abs(history[-1]["energy_no_cm"]-history[-2]["energy_no_cm"]) < tolerance)


def checkpoint_identity(space, z, n, mode, **physics):
    # JSON canonicalization also makes tuple/list parameter representations identical.
    return json.loads(json.dumps(dict(format_version=1, z=z, n=n, mode=mode,
        basis=space.settings(), parameters=asdict(space.parameters), physics=physics), sort_keys=True, allow_nan=False))


def save_restart(path, identity, space, potentials, deltas, iteration, *, extras=None):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(extras or {})
    payload.update(r=space.r, w=space.w, restart_metadata_json=np.array(json.dumps(identity, sort_keys=True)),
                   saved_iteration=np.array(iteration))
    for name, blocks in (("potential", potentials), ("pair_field", deltas or {})):
        payload.update({f"restart_{name}_{t}_{k}": value for (t, k), value in blocks.items()})
    # Replace only after a complete write; an interrupted save leaves the previous file readable.
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    os.replace(temporary, path)


def load_restart(path, identity, space, *, paired=False):
    with np.load(path, allow_pickle=False) as data:
        if "restart_metadata_json" not in data:
            raise ValueError("Legacy postprocessing state has no restart metadata; create a new checkpoint")
        saved = json.loads(str(data["restart_metadata_json"].item()))
        if saved != identity:
            differing = [k for k in set(saved) | set(identity) if saved.get(k) != identity.get(k)]
            raise ValueError(f"Incompatible restart: {', '.join(sorted(differing))}")
        for name, expected in (("r", space.r), ("w", space.w)):
            if name not in data or not np.array_equal(data[name], expected):
                raise ValueError(f"Incompatible restart grid: {name}")
        result = []
        for kind in (("potential", "pair_field") if paired else ("potential",)):
            blocks = {}
            for t in (0, 1):
                for k in space.kappas:
                    key = f"restart_{kind}_{t}_{k}"
                    if key not in data:
                        raise ValueError(f"Missing restart field: {key}")
                    value = data[key]
                    if (value.dtype.kind != "f" or value.shape != space.kinetic[k].shape or
                            not np.all(np.isfinite(value)) or not np.allclose(value, value.T, rtol=0, atol=1e-9)):
                        raise ValueError(f"Invalid restart matrix: {key}")
                    blocks[t, k] = value.copy()
            result.append(blocks)
    return result if paired else result[0]
