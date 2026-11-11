"""Relativistic finite-nucleus Hartree, Hartree-Fock and Bogoliubov solvers."""

from importlib import import_module


_EXPORTS = {
    "get_parameters": (".interactions.parameters", "get_parameters"),
    "MatterResult": (".solvers.matter", "MatterResult"),
    "MatterSpectrumResult": (".solvers.matter", "MatterSpectrumResult"),
    "solve_matter": (".solvers.matter", "solve_matter"),
    "solve_matter_spectrum": (".solvers.matter", "solve_matter_spectrum"),
    "solve_spherical": (".solvers.spherical", "solve_spherical"),
    "solve_rhfb": (".solvers.rhfb", "solve_rhfb"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    # Keep NumPy unloaded until configuration has applied its thread policy.
    try:
        module, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value
