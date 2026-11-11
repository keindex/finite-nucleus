"""Published PKO/PKA and DD-ME2 density-dependent couplings, without refitting.

Parameters: Long, Van Giai & Meng, arXiv:nucl-th/0608009v4, Table I;
independently reprinted by Sun et al., Phys. Rev. C 78, 065805 (2008),
Table II, https://doi.org/10.1103/PhysRevC.78.065805.
The six printed decimal places are retained; they are not unrounded fit data.
PKA1: Long et al., Phys. Rev. C 76, 034314 (2007), Table I and Eqs. (9)-(11),
https://doi.org/10.1103/PhysRevC.76.034314 (arXiv:0706.3497v1).
"""

from dataclasses import dataclass
import math

from finite_nucleus.constants import HBARC


PARAMETER_SOURCE = "https://arxiv.org/abs/nucl-th/0608009v4"
BENCHMARK_SOURCE = "https://doi.org/10.1103/PhysRevC.78.065805"
PKA1_PARAMETER_SOURCE = "https://arxiv.org/abs/0706.3497v1"
PKA1_BENCHMARK_SOURCE = "https://doi.org/10.1103/PhysRevC.76.034314"


@dataclass(frozen=True)
class DDParameters:
    """PKO/PKA parameters; masses in MeV, rho0 in fm^-3, dimensionless couplings.

    g_sigma and g_omega are the tabulated couplings at rho0.  g_rho and
    f_pi are the tabulated couplings at zero density.  PKO2 omits the pion;
    its f_pi = a_pi = 0 encode the table's dashes, not fitted zero values.
    PKA1 additionally has kappa_rho=f_rho(0)/g_rho(0) and a_rho_tensor=a_T.
    The f_rho property derives the zero-density tensor strength from the two
    printed table entries. A finite-density f_rho/g_rho is NOT constant.
    Vertex factors hbar*c/(2*M) and derivative momenta are not included here.
    """

    name: str
    rho0: float
    M: float
    m_sigma: float
    m_omega: float
    m_rho: float
    m_pi: float
    g_sigma: float
    g_omega: float
    g_rho: float
    f_pi: float
    a_sigma: float
    b_sigma: float
    c_sigma: float
    d_sigma: float
    a_omega: float
    b_omega: float
    c_omega: float
    d_omega: float
    a_rho: float
    a_pi: float
    kappa_rho: float = 0.0
    a_rho_tensor: float = 0.0

    @property
    def fitted_ph_mode(self) -> str:
        """Model metadata, kept outside the archived numerical parameter schema."""
        return "rh" if self.name in ("DD-ME1", "DD-ME2", "DD-LZ1") else "rhf"

    @property
    def f_rho(self) -> float:
        """Dimensionless f_rho(0), derived without rounding the table product."""
        return self.kappa_rho * self.g_rho

    def _density_ratio(self, rho: float) -> float:
        density = float(rho)
        if not math.isfinite(density) or density < 0.0:
            raise ValueError("Baryon density must be finite and nonnegative (fm^-3).")
        return density / self.rho0

    def couplings(self, rho: float) -> dict[str, float]:
        """Return dimensionless couplings at total baryon density rho.

        Implements Eqs. (8)-(10) of arXiv:nucl-th/0608009v4 directly.
        In particular, the rational functions are NOT divided by f_i(1).
        Original PKO sets retain exactly sigma/omega/rho/pi keys; the
        rho_tensor key is added only when kappa_rho is nonzero (PKA1).
        A parameter lookup does not certify a solver supports every channel.
        """
        x = self._density_ratio(rho)
        result = {}
        for channel in ("sigma", "omega"):
            a = getattr(self, "a_" + channel)
            b = getattr(self, "b_" + channel)
            c = getattr(self, "c_" + channel)
            y = x + getattr(self, "d_" + channel)
            result[channel] = getattr(self, "g_" + channel) * a * (1.0 + b * y * y) / (1.0 + c * y * y)
        result["rho"] = self.g_rho * math.exp(-self.a_rho * x)
        result["pi"] = self.f_pi * math.exp(-self.a_pi * x)
        if self.kappa_rho != 0.0:
            result["rho_tensor"] = self.f_rho * math.exp(-self.a_rho_tensor * x)
        return result

    def derivatives(self, rho: float) -> dict[str, float]:
        """Return d(coupling)/d(rho) in fm^3, including the 1/rho0 factor."""
        x = self._density_ratio(rho)
        result = {}
        for channel in ("sigma", "omega"):
            a = getattr(self, "a_" + channel)
            b = getattr(self, "b_" + channel)
            c = getattr(self, "c_" + channel)
            y = x + getattr(self, "d_" + channel)
            denominator = 1.0 + c * y * y
            result[channel] = (
                getattr(self, "g_" + channel) * a * 2.0 * y * (b - c)
                / (self.rho0 * denominator * denominator)
            )
        result["rho"] = -self.a_rho * self.g_rho * math.exp(-self.a_rho * x) / self.rho0
        result["pi"] = -self.a_pi * self.f_pi * math.exp(-self.a_pi * x) / self.rho0
        if self.kappa_rho != 0.0:
            result["rho_tensor"] = -self.a_rho_tensor * self.f_rho * math.exp(-self.a_rho_tensor * x) / self.rho0
        return result


def _ddme2_parameters() -> DDParameters:
    """Reconstruct the constrained DD-ME2 coefficients, PRC 71, 024312.

    Eqs. (5)-(7): f(1)=1, f''(0)=0 and f_sigma''(1)=f_omega''(1).
    Use the independent Table I inputs, as in official DIRHBS AESN_v1_0;
    do not treat its rounded dependent coefficients as independent inputs.
    Our common interface stores g_rho at ZERO density, not rho0.
    """
    bs, cs, cw = 1.0943, 1.7057, 1.4620
    ds, dw = 1/math.sqrt(3*cs), 1/math.sqrt(3*cw)
    ys, yw = 1+ds, 1+dw
    a_s = (1+cs*ys**2)/(1+bs*ys**2)
    curvature = 2*a_s*(bs-cs)*(1-3*cs*ys**2)/(1+cs*ys**2)**3
    ratio = curvature*(1+cw*yw**2)**2/(2*(1-3*cw*yw**2))
    bw = (cw+ratio)/(1-ratio*yw**2)
    aw = (1+cw*yw**2)/(1+bw*yw**2)
    return DDParameters(
        name="DD-ME2", rho0=0.152, M=939.,
        m_sigma=550.1238, m_omega=783., m_rho=763., m_pi=138.,
        g_sigma=10.5396, g_omega=13.0189, g_rho=3.6836*math.exp(.5647),
        f_pi=0., a_sigma=a_s, b_sigma=bs, c_sigma=cs, d_sigma=ds,
        a_omega=aw, b_omega=bw, c_omega=cw, d_omega=dw,
        a_rho=.5647, a_pi=0.,
    )


@dataclass(frozen=True)
class NonlinearParameters(DDParameters):
    """FSU convention: Phi=gs*sigma, W=gv*omega, B=grho(paper)*rho.

    This API stores the nucleon rho vertex grho(paper)/2, not grho(paper).
    kappa is in MeV; lambda, zeta and Lambda_v are dimensionless.
    """
    kappa_sigma_mev: float = 0.
    lambda_sigma: float = 0.
    zeta_omega: float = 0.
    lambda_omega_rho: float = 0.

    @property
    def fitted_ph_mode(self):
        return "rh"


def _nonlinear_parameters(name, ms, mv, gs2, gv2, gr2, kappa, lam, zeta, lv):
    return NonlinearParameters(
        name=name, rho0=.148, M=939., m_sigma=ms, m_omega=mv, m_rho=763., m_pi=138.,
        g_sigma=math.sqrt(gs2), g_omega=math.sqrt(gv2), g_rho=math.sqrt(gr2)/2,
        f_pi=0., a_sigma=1., b_sigma=0., c_sigma=0., d_sigma=0.,
        a_omega=1., b_omega=0., c_omega=0., d_omega=0., a_rho=0., a_pi=0.,
        kappa_sigma_mev=kappa, lambda_sigma=lam, zeta_omega=zeta, lambda_omega_rho=lv)


def _ddme1_parameters() -> DDParameters:
    """Niksic et al., PRC 66, 024306 (2002), Tables I-II, printed values.

    Only convert g_rho(rho0) to the zero-density convention of this API.
    Keep the printed dependent shape coefficients, with their rounding.
    """
    return DDParameters(
        name="DD-ME1", rho0=.152, M=939.,
        m_sigma=549.5255, m_omega=783., m_rho=763., m_pi=138.,
        g_sigma=10.4434, g_omega=12.8939, g_rho=3.8053*math.exp(.5008),
        f_pi=0., a_sigma=1.3854, b_sigma=.9781, c_sigma=1.5342, d_sigma=.4661,
        a_omega=1.3879, b_omega=.8525, c_omega=1.3566, d_omega=.4957,
        a_rho=.5008, a_pi=0.,
    )


def _ddlz1_parameters() -> DDParameters:
    """Wei et al., CPC 44, 074107 (2020), Table 1 and Eqs. (6)-(8).

    That paper normalizes sigma/omega at ZERO density. Convert the pair
    (g0, a) to (g0*f(1), a/f(1)) so this API keeps its rho0 convention.
    The entire density function and its derivatives remain unchanged.
    """
    def convert(g0, a, b, c, d):
        f1 = a*(1+b*(1+d)**2)/(1+c*(1+d)**2)
        return g0*f1, a/f1
    gs, a_s = convert(12.001429, 1.062748, 1.763627, 2.308928, .379957)
    gw, a_w = convert(14.292525, 1.059181, .418273, .538663, .786649)
    return DDParameters(
        name="DD-LZ1", rho0=.158100, M=938.9,
        m_sigma=538.619216, m_omega=783., m_rho=769., m_pi=138.,
        g_sigma=gs, g_omega=gw, g_rho=7.575467, f_pi=0.,
        a_sigma=a_s, b_sigma=1.763627, c_sigma=2.308928, d_sigma=.379957,
        a_omega=a_w, b_omega=.418273, c_omega=.538663, d_omega=.786649,
        a_rho=.776095, a_pi=0.,
    )


def _global_rational_rhf_base() -> DDParameters:
    """Implementation shell for an explicitly resolved global DDRHF profile.

    This is not a published interaction and is never a sampling anchor.  The
    flexible rational-profile route replaces every fit coordinate below
    (including ``m_sigma``) before a solver sees it.  The fixed masses and
    rho0 merely state the common finite-range convention for that global
    family, so a resolved profile does not need to masquerade as PKO or PKA
    just to construct a spherical basis.
    """
    return DDParameters(
        name="RHF-GLOBAL-RATIONAL", rho0=0.152, M=938.9,
        m_sigma=525.0, m_omega=783.0, m_rho=769.0, m_pi=138.0,
        g_sigma=9.0, g_omega=11.0, g_rho=3.5, f_pi=1.0,
        a_sigma=1.0, b_sigma=.5, c_sigma=.5, d_sigma=.5,
        a_omega=1.0, b_omega=.5, c_omega=.5, d_omega=.5,
        a_rho=.5, a_pi=1.0,
    )


PARAMETER_SETS = {
    # Li et al., arXiv:2608.13902v1, Table I and Eq. (2). The rho0
    # amplitude reading is supported by Table II; the literal zero-density
    # alternative is explicit in li2026_delta.build_model. Unspecified
    # masses use the documented repository convention, not a paper quote.
    "RHF-NK1": DDParameters(
        name="RHF-NK1", rho0=0.1550,
        M=938.9, m_sigma=541.4493, m_omega=783.0, m_rho=769.0, m_pi=138.0,
        g_sigma=8.181400, g_omega=10.044600, g_rho=4.259500, f_pi=1.324800,
        a_sigma=0.896400, b_sigma=12.153800, c_sigma=10.820200, d_sigma=0.175500,
        a_omega=0.938600, b_omega=3.237900, c_omega=3.004500, d_omega=0.333100,
        a_rho=0.952000, a_pi=1.484500,
        kappa_rho=(1.1059 * 2.0 * 938.9 / HBARC) / 4.2595,
        a_rho_tensor=0.227500,
    ),

    # Chen & Piekarewicz, PRC 90, 044305 (2014), Table I, FSU convention.
    "FSUGOLD": _nonlinear_parameters("FSUGOLD",491.500,782.500,112.1996,204.5469,138.4701,1.4203,.023762,.0600,.030000),
    "FSUGOLD2": _nonlinear_parameters("FSUGOLD2",497.479,782.500,108.0943,183.7893,80.4656,3.0029,-.000533,.0256,.000823),
    "NL3": _nonlinear_parameters("NL3",508.194,782.501,104.3871,165.5854,79.6000,3.8599,-.015905,0.,0.),
    "DD-ME1": _ddme1_parameters(),
    "DD-ME2": _ddme2_parameters(),
    "DD-LZ1": _ddlz1_parameters(),
    "RHF-GLOBAL-RATIONAL": _global_rational_rhf_base(),
    "PKO1": DDParameters(
        name="PKO1", rho0=0.151989,
        M=938.9, m_sigma=525.769084, m_omega=783.0, m_rho=769.0, m_pi=138.0,
        g_sigma=8.833239, g_omega=10.729933, g_rho=2.629000, f_pi=1.000000,
        a_sigma=1.384494, b_sigma=1.513190, c_sigma=2.296615, d_sigma=0.380974,
        a_omega=1.403347, b_omega=2.008719, c_omega=3.046686, d_omega=0.330770,
        a_rho=0.076760, a_pi=1.231976,
    ),
    "PKO2": DDParameters(
        name="PKO2", rho0=0.151021,
        M=938.9, m_sigma=534.461766, m_omega=783.0, m_rho=769.0, m_pi=138.0,
        g_sigma=8.920597, g_omega=10.550553, g_rho=4.068299, f_pi=0.0,
        a_sigma=1.375772, b_sigma=2.064391, c_sigma=3.052417, d_sigma=0.330459,
        a_omega=1.451420, b_omega=3.574373, c_omega=5.478373, d_omega=0.246668,
        a_rho=0.631605, a_pi=0.0,
    ),
    "PKO3": DDParameters(
        name="PKO3", rho0=0.153006,
        M=938.9, m_sigma=525.667686, m_omega=783.0, m_rho=769.0, m_pi=138.0,
        g_sigma=8.895635, g_omega=10.802690, g_rho=3.832480, f_pi=1.000000,
        a_sigma=1.244635, b_sigma=1.566659, c_sigma=2.074581, d_sigma=0.400843,
        a_omega=1.245714, b_omega=1.645754, c_omega=2.177077, d_omega=0.391293,
        a_rho=0.635336, a_pi=0.934122,
    ),
    "PKA1": DDParameters(
        name="PKA1", rho0=0.159996,
        M=938.9, m_sigma=488.227904, m_omega=783.0, m_rho=769.0, m_pi=138.0,
        g_sigma=8.372672, g_omega=11.270457, g_rho=3.649857, f_pi=1.030722,
        a_sigma=1.103589, b_sigma=16.490109, c_sigma=18.278714, d_sigma=0.135041,
        a_omega=1.126166, b_omega=0.108010, c_omega=0.141251, d_omega=1.536183,
        a_rho=0.544017, a_pi=1.200000, kappa_rho=3.199491, a_rho_tensor=0.820583,
    ),
}


def get_parameters(name: str = "PKO1") -> DDParameters:
    """Look up a published set, case-insensitively; check solver compatibility."""
    key = name.strip().upper()
    if key not in PARAMETER_SETS:
        raise ValueError(f"Unknown parameter set {name!r}; choose {', '.join(PARAMETER_SETS)}.")
    return PARAMETER_SETS[key]


# Reference outputs, not solver results or inputs. PKO: Sun et al., Table III.
# PKA1: Long et al., PRC 76, 034314 (2007), Table II (different print precision).
# rho0 is printed to four decimals here; use DDParameters.rho0 in couplings.
SATURATION_BENCHMARKS = {
    "PKO1": {
        "rho0": 0.1520,
        "energy_per_particle": -15.996,
        "incompressibility": 250.239,
        "symmetry_energy": 34.371,
        "scalar_mass_ratio": 0.5900,
    },
    "PKO2": {
        "rho0": 0.1510,
        "energy_per_particle": -16.027,
        "incompressibility": 249.597,
        "symmetry_energy": 32.492,
        "scalar_mass_ratio": 0.6025,
    },
    "PKO3": {
        "rho0": 0.1530,
        "energy_per_particle": -16.041,
        "incompressibility": 262.469,
        "symmetry_energy": 32.987,
        "scalar_mass_ratio": 0.5862,
    },
    "PKA1": {
        "rho0": 0.160,
        "energy_per_particle": -15.83,
        "incompressibility": 229.96,
        "symmetry_energy": 36.02,
        "relativistic_mass_ratio": 0.663,
        "nonrelativistic_mass_ratio": 0.681,
        "scalar_mass_ratio": 0.547,
    },
}
