"""Resolved broad-RHF parameter profiles for the PVES fitting campaign.

The profile stores all primitive and derived DDRHF parameters plus the
optional density-dependent delta channel.  A solver receives the immutable
identity rather than a collection of ad-hoc scale shifts, so every accepted
finite-nucleus calculation can be reproduced exactly.
"""

from dataclasses import asdict, replace
import hashlib
import json
import math
from numbers import Real

from .delta_channel import ExponentialDeltaExtension
from .parameters import DDParameters


COORDINATES = (
    "g_sigma", "g_omega", "g_rho", "f_pi", "f_rho",
    "b_sigma", "c_sigma", "d_sigma",
    "b_omega", "c_omega", "d_omega",
    "a_rho", "a_pi", "a_rho_tensor", "m_sigma",
    "delta_g0", "delta_a",
)


SCHEMA = "pves-flexible-rhf-17-v2"


def _canonical_coordinates(values):
    if set(values) != set(COORDINATES):
        missing = sorted(set(COORDINATES) - set(values))
        extra = sorted(set(values) - set(COORDINATES))
        raise ValueError(f"Require exactly seventeen coordinates; missing={missing}, extra={extra}")
    if any(isinstance(value, bool) or not isinstance(value, Real)
           or not math.isfinite(float(value)) for value in values.values()):
        raise ValueError("Coordinates must be finite real numbers")
    values = {name: float(value) for name, value in values.items()}
    for name in ("g_sigma", "g_omega", "g_rho", "m_sigma"):
        if values[name] <= 0:
            raise ValueError("Positive coordinate required: " + name)
    for name in ("f_pi", "delta_g0", "b_sigma", "c_sigma",
                 "b_omega", "c_omega"):
        if values[name] < 0:
            raise ValueError("Nonnegative coordinate required: " + name)
    # The relative sign of rho-vector and rho-tensor vertices is physical.
    # ``g_rho`` fixes the vector convention positive, while ``f_rho`` remains
    # signed so a global RHF draw can represent both VT interference branches.
    # These shape variables disappear when their corresponding vertex is off.
    # Fix them at zero so a sampler cannot count one physical profile many times.
    if values["delta_g0"] == 0. and values["delta_a"] != 0.:
        raise ValueError("delta_a must be zero when delta_g0 is zero")
    if values["f_pi"] == 0. and values["a_pi"] != 0.:
        raise ValueError("a_pi must be zero when f_pi is zero")
    if values["f_rho"] == 0. and values["a_rho_tensor"] != 0.:
        raise ValueError("a_rho_tensor must be zero when f_rho is zero")
    return values


def construct(base: DDParameters, values: dict):
    """Construct resolved DDRHF parameters and delta channel from 17 coordinates.

    The rational sigma/omega density factors are constrained to one at rho0:
    their omitted ``a`` coefficients are derived rather than sampled.  This
    removes the exact amplitude/shape normalization redundancy.
    """
    values = _canonical_coordinates(values)
    kwargs = {name: value for name, value in values.items()
              if name not in ("f_rho", "delta_g0", "delta_a")}
    kwargs["kappa_rho"] = values["f_rho"] / values["g_rho"]
    for channel in ("sigma", "omega"):
        y = 1.0 + values["d_" + channel]
        denominator = 1.0 + values["b_" + channel] * y * y
        if denominator <= 0.0:
            raise ValueError("Invalid rational density factor denominator")
        kwargs["a_" + channel] = (
            1.0 + values["c_" + channel] * y * y
        ) / denominator
    parameters = replace(base, **kwargs)
    delta = ExponentialDeltaExtension(
        coupling0=values["delta_g0"], a=values["delta_a"], rho0_fm3=base.rho0
    )
    identity = {
        "schema": SCHEMA,
        "base_parameters": asdict(base),
        "parameters": asdict(parameters),
        "delta": delta.settings(),
        "coordinates": dict(values),
        "normalization": "sigma/omega f(rho0)=1",
    }
    identity["sha256"] = hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    return parameters, delta, identity


def restore(identity: dict):
    """Reconstruct every resolved field and reject any altered identity."""
    if not isinstance(identity, dict):
        raise ValueError("Flexible profile must be a dictionary")
    if identity.get("schema") != SCHEMA:
        raise ValueError("Unknown flexible profile schema")
    try:
        base = DDParameters(**identity["base_parameters"])
        parameters, delta, expected = construct(base, identity["coordinates"])
    except KeyError as error:
        raise ValueError("Incomplete flexible profile") from error
    if identity != expected:
        raise ValueError("Flexible parameter identity does not reconstruct")
    return parameters, delta


def solve(identity: dict, z: int, n: int, **controls):
    """Run only through the resolved-profile solver route.

    Scale profiles and manually supplied delta objects are intentionally
    rejected here: the saved identity is the sole source of fit parameters.
    """
    from finite_nucleus.solvers.spherical import solve_spherical

    parameters, delta = restore(identity)
    forbidden = {"physical_profile", "delta_extension", "parameter_set",
                 "resolved_parameter_profile"} & controls.keys()
    if forbidden:
        raise ValueError("Parameter controls must come only from identity")
    return solve_spherical(
        z, n, parameter_set=parameters.name,
        resolved_parameter_profile=identity, delta_extension=delta, **controls,
    )
