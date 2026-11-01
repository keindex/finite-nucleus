"""Translate subcommand arguments into solver calls and profile output."""

from dataclasses import asdict


def _solve_finite(args):
    common = (
        "z", "n", "shells", "kappa_max", "spacing", "radius", "oscillator_length",
        "backend", "threads", "fock_outer_workers", "scf", "mixing", "tolerance",
        "max_iterations", "pion_vertex_scale", "rho_tensor_vertex_scale", "fock_scale",
        "isovector_fock_scale", "checkpoint",
    )
    options = {name: getattr(args, name) for name in common}
    options["parameter_set"] = args.name
    if args.command == "spherical":
        from finite_nucleus.solvers.spherical import solve_spherical
        return solve_spherical(mode=args.mode, check_variation=args.check_variation, **options)

    from finite_nucleus.solvers.rhfb import solve_rhfb
    for name in ("pairing_strength", "pairing_components", "pairing_spin", "no_sea",
                 "pairing_force", "pairing_mixing"):
        options[name] = getattr(args, name)
    return solve_rhfb(**options)


def execute(args):
    """Run one parsed subcommand and return its JSON-compatible result."""
    if args.command == "matter":
        from finite_nucleus.solvers.matter import solve_matter
        return asdict(solve_matter(args.density, args.asymmetry, args.name,
                                  mode=args.mode, points=args.points))
    if args.command == "benchmark":
        from finite_nucleus.workflows.benchmark import run_benchmarks
        return run_benchmarks(args.points)

    state, profiles, history = _solve_finite(args)
    result = asdict(state)
    result["iteration_history"] = history
    if args.profiles:
        import numpy as np
        args.profiles.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.profiles, np.column_stack(list(profiles.values())),
                   delimiter=",", header=",".join(profiles), comments="")
    return result
