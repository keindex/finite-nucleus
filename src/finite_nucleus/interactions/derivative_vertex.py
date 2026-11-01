"""Density laws for the pion-PV and rho-tensor RHF-only vertices.

These vertices have no CPREX direct Hartree counterpart.  Their density
derivatives are consumed by the existing derivative-channel Fock functional,
which already supplies the associated rearrangement self-energy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


def _density(value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError("baryon density must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class ConstantPionExtension:
    coupling: float = 0.0
    label: str = "pion-constant-v1"

    def __post_init__(self) -> None:
        if not math.isfinite(self.coupling) or self.coupling < 0.0:
            raise ValueError("pion coupling must be finite and nonnegative")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("pion extension label must be a nonempty string")

    def couplings(self, rho_baryon: float) -> float:
        _density(rho_baryon)
        return self.coupling

    def derivative(self, rho_baryon: float) -> float:
        _density(rho_baryon)
        return 0.0

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "f_pi/m_pi psi_bar gamma_5 gamma_mu tau psi partial_mu pi",
            "density_dependence": "constant",
        }


@dataclass(frozen=True)
class ExponentialPionExtension:
    coupling0: float = 0.0
    a: float = 0.0
    rho0_fm3: float = .16
    label: str = "pion-exponential-v1"

    def __post_init__(self) -> None:
        if not math.isfinite(self.coupling0) or self.coupling0 < 0.0:
            raise ValueError("pion coupling0 must be finite and nonnegative")
        if not math.isfinite(self.a):
            raise ValueError("pion density exponent must be finite")
        if not math.isfinite(self.rho0_fm3) or self.rho0_fm3 <= 0.0:
            raise ValueError("pion rho0 must be finite and positive (fm^-3)")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("pion extension label must be a nonempty string")

    def couplings(self, rho_baryon: float) -> float:
        return self.coupling0 * math.exp(-self.a * _density(rho_baryon) / self.rho0_fm3)

    def derivative(self, rho_baryon: float) -> float:
        return -self.a * self.couplings(rho_baryon) / self.rho0_fm3

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "f_pi/m_pi psi_bar gamma_5 gamma_mu tau psi partial_mu pi",
            "density_dependence": "exponential",
        }


@dataclass(frozen=True)
class ConstantRhoTensorExtension:
    coupling: float = 0.0
    label: str = "rho-tensor-constant-v1"

    def __post_init__(self) -> None:
        if not math.isfinite(self.coupling):
            raise ValueError("rho-tensor coupling must be finite")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("rho-tensor extension label must be a nonempty string")

    def couplings(self, rho_baryon: float) -> float:
        _density(rho_baryon)
        return self.coupling

    def derivative(self, rho_baryon: float) -> float:
        _density(rho_baryon)
        return 0.0

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "f_rho/(2M) psi_bar sigma_mu_nu tau psi partial_mu rho_nu",
            "density_dependence": "constant",
        }


@dataclass(frozen=True)
class ExponentialRhoTensorExtension:
    coupling0: float = 0.0
    a: float = 0.0
    rho0_fm3: float = .16
    label: str = "rho-tensor-exponential-v1"

    def __post_init__(self) -> None:
        if not math.isfinite(self.coupling0):
            raise ValueError("rho-tensor coupling0 must be finite")
        if not math.isfinite(self.a):
            raise ValueError("rho-tensor density exponent must be finite")
        if not math.isfinite(self.rho0_fm3) or self.rho0_fm3 <= 0.0:
            raise ValueError("rho-tensor rho0 must be finite and positive (fm^-3)")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("rho-tensor extension label must be a nonempty string")

    def couplings(self, rho_baryon: float) -> float:
        return self.coupling0 * math.exp(-self.a * _density(rho_baryon) / self.rho0_fm3)

    def derivative(self, rho_baryon: float) -> float:
        return -self.a * self.couplings(rho_baryon) / self.rho0_fm3

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "f_rho/(2M) psi_bar sigma_mu_nu tau psi partial_mu rho_nu",
            "density_dependence": "exponential",
        }


@dataclass(frozen=True)
class QuadraticExponentialPionExtension(ExponentialPionExtension):
    """Pion-PV vertex with ``exp(-a*x-b*x**2)`` density dependence."""

    b: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.b):
            raise ValueError("pion density curvature must be finite")

    def couplings(self, rho_baryon: float) -> float:
        density = _density(rho_baryon)
        x = density / self.rho0_fm3
        return self.coupling0 * math.exp(-self.a * x - self.b * x*x)

    def derivative(self, rho_baryon: float) -> float:
        density = _density(rho_baryon)
        x = density / self.rho0_fm3
        return -(self.a + 2.0*self.b*x) * self.couplings(density) / self.rho0_fm3

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "f_pi/m_pi psi_bar gamma_5 gamma_mu tau psi partial_mu pi",
            "density_dependence": "quadratic-exponential",
        }


@dataclass(frozen=True)
class QuadraticExponentialRhoTensorExtension(ExponentialRhoTensorExtension):
    """Signed rho-tensor vertex with ``exp(-a*x-b*x**2)`` density dependence."""

    b: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.b):
            raise ValueError("rho-tensor density curvature must be finite")

    def couplings(self, rho_baryon: float) -> float:
        density = _density(rho_baryon)
        x = density / self.rho0_fm3
        return self.coupling0 * math.exp(-self.a * x - self.b * x*x)

    def derivative(self, rho_baryon: float) -> float:
        density = _density(rho_baryon)
        x = density / self.rho0_fm3
        return -(self.a + 2.0*self.b*x) * self.couplings(density) / self.rho0_fm3

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "f_rho/(2M) psi_bar sigma_mu_nu tau psi partial_mu rho_nu",
            "density_dependence": "quadratic-exponential",
        }


__all__ = [
    "ConstantPionExtension", "ExponentialPionExtension",
    "ConstantRhoTensorExtension", "ExponentialRhoTensorExtension",
    "QuadraticExponentialPionExtension", "QuadraticExponentialRhoTensorExtension",
]
