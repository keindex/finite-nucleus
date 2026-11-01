"""Command definitions, including the shared finite-nucleus controls."""

import argparse
from pathlib import Path


def _add_finite_arguments(parser, *, paired):
    parser.add_argument("--set", choices=("PKO1", "PKO2", "PKO3", "PKA1", "DD-ME2"),
                        default="PKO2", dest="name")
    parser.add_argument("--z", type=int, default=8)
    parser.add_argument("--n", type=int, default=10 if paired else 8)
    parser.add_argument("--shells", type=int, default=8 if paired else 12)
    parser.add_argument("--kappa-max", type=int, default=3)
    parser.add_argument("--spacing", type=float, default=.12 if paired else .08,
                        help="radial spacing in fm")
    parser.add_argument("--radius", type=float, default=14.4 if paired else 16.8,
                        help="box radius in fm")
    parser.add_argument("--oscillator-length", type=float)
    backends = ("auto", "python", "native", "fortran")
    parser.add_argument("--backend", choices=backends if paired else backends + ("reference",),
                        default="auto", help="Python backend; native/fortran are compatibility aliases")
    parser.add_argument("--threads", type=int, default=1,
                        help="legacy total budget; must be divisible by fock-outer-workers")
    parser.add_argument("--fock-outer-workers", type=int, default=1,
                        help="Python Fock workers; only this option creates worker threads")
    parser.add_argument("--scf", choices=("anderson", "linear"), default="anderson")
    parser.add_argument("--mixing", type=float, default=.3 if paired else .25)
    parser.add_argument("--tolerance", type=float, default=2e-6)
    parser.add_argument("--max-iterations", type=int, default=400 if paired else 250)
    parser.add_argument("--pion-vertex-scale", type=float, default=1.)
    parser.add_argument("--rho-tensor-vertex-scale", type=float, default=1.)
    parser.add_argument("--fock-scale", type=float, default=1.,
                        help="fixed-coupling Fock intervention; scales energy, field and rearrangement")
    parser.add_argument("--isovector-fock-scale", type=float, default=1.,
                        help="scales strong Fock rho3 quadratic sector; keeps Coulomb unchanged")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profiles", type=Path, help="density profiles CSV")
    checkpoint_help = ("save rho/kappa/Delta/h matrices in NPZ" if paired
                       else "save occupied Dirac orbitals for form factors")
    parser.add_argument("--checkpoint", type=Path, help=checkpoint_help)


def build_parser():
    """Build the four supported subcommands without loading numerical modules."""
    parser = argparse.ArgumentParser(
        prog="finite-nucleus",
        description="finite-nucleus（相对论有限核）: Hartree / Hartree-Fock / Bogoliubov solver")
    subs = parser.add_subparsers(dest="command", required=True)

    matter = subs.add_parser("matter", help="solve uniform nucleonic matter")
    matter.add_argument("--set", choices=("PKO1", "PKO2", "PKO3", "DD-ME2"),
                        default="PKO1", dest="name")
    matter.add_argument("--density", type=float, default=.152, help="fm^-3")
    matter.add_argument("--asymmetry", type=float, default=0., help="(rho_n-rho_p)/rho")
    matter.add_argument("--mode", choices=("rh", "rhf"), default="rhf")
    matter.add_argument("--points", type=int, default=48)
    matter.add_argument("--output", type=Path)

    benchmark = subs.add_parser("benchmark", help="saturation + thermodynamics + quadrature checks")
    benchmark.add_argument("--points", type=int, default=48)
    benchmark.add_argument("--output", type=Path)

    finite = subs.add_parser("spherical", help="PKO/PKA spherical closed-shell finite nucleus")
    _add_finite_arguments(finite, paired=False)
    finite.add_argument("--mode", choices=("rh", "rhf"), default="rhf")
    finite.add_argument("--check-variation", action="store_true")

    paired = subs.add_parser("rhfb", help="spherical RHB/RHFB with Gogny D1S or TMR pairing")
    _add_finite_arguments(paired, paired=True)
    paired.add_argument("--pairing-strength", type=float, default=1.)
    paired.add_argument("--pairing-force", choices=("gogny_d1s", "tmr"), default="gogny_d1s")
    paired.add_argument("--pairing-components", choices=("long2010_radial", "upper", "dirac_singlet"),
                        default=None)
    paired.add_argument("--pairing-spin", choices=("full", "singlet"), default=None)
    paired.add_argument("--no-sea", choices=("full", "projected"), default="full")
    paired.add_argument("--pairing-mixing", type=float, default=.45)
    return parser
