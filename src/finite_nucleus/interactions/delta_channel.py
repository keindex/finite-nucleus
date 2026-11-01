"""Independent scalar-isovector channel metadata for the finite-range RHF code.

Published PKO/PKA tables deliberately remain represented by ``DDParameters``.
This object is an opt-in extension: its vertex convention is
``-g_delta * psi_bar tau_3 delta psi`` with ``tau_3(p)=+1``.  Consequently,
the CPREX convention of Zhao et al. (which writes ``g_delta/2`` at the
vertex) is represented here with ``g_delta=sqrt(g_delta_squared)/2``.
"""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ConstantDeltaExtension:
    r"""A finite-range \(\delta\) vertex with a constant coupling.

    This is intentionally limited to the constant-coupling first acceptance
    stage.  A density-dependent extension must provide its derivative and be
    added only together with direct and Fock rearrangement validation.
    """

    mass_mev: float = 980.0
    coupling: float = 0.0
    label: str = "delta-constant-v1"

    def __post_init__(self):
        if (not math.isfinite(self.mass_mev)) or self.mass_mev <= 0.0:
            raise ValueError("delta mass must be finite and positive (MeV)")
        if (not math.isfinite(self.coupling)) or self.coupling < 0.0:
            raise ValueError("delta coupling must be finite and nonnegative")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("delta extension label must be a nonempty string")

    @property
    def enabled(self) -> bool:
        return self.coupling != 0.0

    def couplings(self, rho_baryon: float) -> float:
        if not math.isfinite(float(rho_baryon)) or rho_baryon < 0.0:
            raise ValueError("baryon density must be finite and nonnegative")
        return self.coupling

    def derivative(self, rho_baryon: float) -> float:
        self.couplings(rho_baryon)
        return 0.0

    def settings(self) -> dict:
        """JSON-safe immutable provenance embedded in saved solver states."""
        return asdict(self) | {
            "vertex_convention": "-g_delta psi_bar tau_3 delta psi; tau_3(p)=+1",
            "density_dependence": "constant",
        }


def zhao_cprex_delta_extension(g_delta_squared: float, *, mass_mev: float = 980.0,
                               label: str = "zhao-cprex-delta-direct-v1") -> ConstantDeltaExtension:
    r"""Translate Zhao Table-4's \(g_\delta^2\) to this code's vertex convention."""
    value = float(g_delta_squared)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Zhao g_delta_squared must be finite and nonnegative")
    return ConstantDeltaExtension(mass_mev=mass_mev, coupling=math.sqrt(value) / 2.0, label=label)


@dataclass(frozen=True)
class ExponentialDeltaExtension:
    r"""Density-dependent \(\delta\) vertex \(g_0e^{-a\rho_B/\rho_0}\).

    The object supplies its analytic derivative.  The spherical functional
    inserts it in both direct and exchange rearrangement contractions.
    """

    mass_mev: float = 980.0
    coupling0: float = 0.0
    a: float = 0.0
    rho0_fm3: float = .16
    label: str = "delta-exponential-v1"

    def __post_init__(self):
        if (not math.isfinite(self.mass_mev)) or self.mass_mev <= 0.0:
            raise ValueError("delta mass must be finite and positive (MeV)")
        if (not math.isfinite(self.coupling0)) or self.coupling0 < 0.0:
            raise ValueError("delta coupling0 must be finite and nonnegative")
        if not math.isfinite(self.a):
            raise ValueError("delta density exponent must be finite")
        if (not math.isfinite(self.rho0_fm3)) or self.rho0_fm3 <= 0.0:
            raise ValueError("delta rho0 must be finite and positive (fm^-3)")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("delta extension label must be a nonempty string")

    @property
    def enabled(self) -> bool:
        return self.coupling0 != 0.0

    def couplings(self, rho_baryon: float) -> float:
        density = float(rho_baryon)
        if not math.isfinite(density) or density < 0.0:
            raise ValueError("baryon density must be finite and nonnegative")
        return self.coupling0 * math.exp(-self.a * density / self.rho0_fm3)

    def derivative(self, rho_baryon: float) -> float:
        return -self.a * self.couplings(rho_baryon) / self.rho0_fm3

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "-g_delta psi_bar tau_3 delta psi; tau_3(p)=+1",
            "density_dependence": "exponential",
        }


@dataclass(frozen=True)
class QuadraticExponentialDeltaExtension(ExponentialDeltaExtension):
    """Finite-range delta vertex with a quadratic density exponent.

    ``b=0`` is exactly :class:`ExponentialDeltaExtension`.  The explicit
    analytic derivative keeps the direct and Fock rearrangement terms tied to
    the same density law:

    ``g_delta(rho_B)=g_delta(0) exp[-a x-b x^2]``, ``x=rho_B/rho0``.
    """

    b: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.b):
            raise ValueError("delta density curvature must be finite")

    def couplings(self, rho_baryon: float) -> float:
        density = float(rho_baryon)
        if not math.isfinite(density) or density < 0.0:
            raise ValueError("baryon density must be finite and nonnegative")
        x = density / self.rho0_fm3
        return self.coupling0 * math.exp(-self.a * x - self.b * x*x)

    def derivative(self, rho_baryon: float) -> float:
        density = float(rho_baryon)
        x = density / self.rho0_fm3
        return -(self.a + 2.0*self.b*x) * self.couplings(density) / self.rho0_fm3

    def settings(self) -> dict:
        return asdict(self) | {
            "vertex_convention": "-g_delta psi_bar tau_3 delta psi; tau_3(p)=+1",
            "density_dependence": "quadratic-exponential",
        }
