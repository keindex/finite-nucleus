"""Spherical PKO/PKA RHF using the shared density-matrix functional.
The independent PKO2 orbital-loop version remains in spherical_reference.
"""
from time import perf_counter
from pathlib import Path
import numpy as np
from .results import SphericalResult
from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
from finite_nucleus.functionals.parallel_functional import make_spherical_functional
from finite_nucleus.observables.spherical_cm import center_of_mass


def solve_spherical(z=8, n=8, *, mode="rhf", parameter_set="PKO2", shells=8, kappa_max=3,
                    spacing=.12, radius=14.4, oscillator_length=None,
                    mixing=.25, tolerance=2e-6, max_iterations=250,
                    progress=None, check_variation=False, checkpoint=None,
                    backend="auto", threads=1, fock_outer_workers=1, scf="anderson", fock_scale=1., isovector_fock_scale=1.,
                    pion_vertex_scale=1., rho_tensor_vertex_scale=1., derivative_cusp_correction=True,
                    physical_profile=None, delta_extension=None,
                    resolved_parameter_profile=None, fock_acceleration="auto",
                    initial_fields=None, restart_file=None, checkpoint_interval=0,
                    anderson=None, energy_tolerance=None):
    from . import solver_controls as controls
    controls.validate_controls(locals(), paired=False)
    if checkpoint_interval and checkpoint is None:
        raise ValueError("checkpoint_interval requires a checkpoint output path")
    resolved_parameters = None
    if resolved_parameter_profile is not None:
        if physical_profile is not None or backend == 'reference':
            raise ValueError('Flexible parameters require their own nonreference route')
        from finite_nucleus.interactions.flexible_pves_profile import restore
        resolved_parameters, expected_delta = restore(resolved_parameter_profile)
        if resolved_parameters.name != parameter_set or delta_extension != expected_delta:
            raise ValueError('Flexible profile and solver parameter/delta identity differ')
        if any(v != 1. for v in (fock_scale, isovector_fock_scale,
                                pion_vertex_scale, rho_tensor_vertex_scale)):
            raise ValueError('Flexible RHF fit requires full physical vertices and Fock')
    if physical_profile is not None:
        from finite_nucleus.interactions.physical_vertex_profile import restore_profile
        resolved_parameters = restore_profile(physical_profile)
        if resolved_parameters.name.upper() != parameter_set.upper():
            raise ValueError('Physical profile base differs from parameter_set')
        if any(value != 1. for value in (fock_scale,pion_vertex_scale,rho_tensor_vertex_scale)):
            raise ValueError('Physical profiles require unit total-Fock and derivative-vertex scales')
        # ``isovector_fock_scale`` is recorded separately in solver settings.
        # It does not mutate the authenticated vertex-amplitude profile and is
        # therefore safe to use for an explicitly labelled exchange diagnostic.
    if backend == "reference":
        if any((initial_fields, restart_file, checkpoint_interval, anderson, energy_tolerance)):
            raise ValueError("New production controls are unsupported by the archived reference backend")
        if (physical_profile is not None or parameter_set.upper() != "PKO2" or fock_scale != 1. or isovector_fock_scale != 1.
                or pion_vertex_scale != 1. or rho_tensor_vertex_scale != 1.):
            raise ValueError("The archived reference backend supports baseline PKO2 only, without vertex/Fock interventions")
        if delta_extension is not None and delta_extension.enabled:
            raise ValueError("The archived reference backend has no delta channel")
        from .spherical_reference import solve_spherical as reference
        return reference(z, n, mode=mode, shells=shells, kappa_max=kappa_max,
                         spacing=spacing, radius=radius, oscillator_length=oscillator_length,
                         mixing=mixing, tolerance=tolerance, max_iterations=max_iterations,
                         progress=progress, check_variation=check_variation, checkpoint=checkpoint)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (z, n, max_iterations)):
        raise ValueError("Particle numbers and iteration limit must be integers")
    if min(z, n) < 2 or z % 2 or n % 2:
        raise ValueError("Spherical time-reversal-invariant RHF requires even N,Z>=2")
    known_closure_kappa = {2: 1, 8: 2, 20: 3, 28: 4, 50: 5, 82: 6, 126: 7}
    if kappa_max < max(known_closure_kappa.get(count, 1) for count in (z, n)):
        raise ValueError("Insufficient angular blocks for occupied closed shells")
    if not np.isfinite(mixing) or not 0 < mixing <= 1 or not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid iteration settings")
    if scf not in ("linear", "anderson"):
        raise ValueError("scf must be 'linear' or 'anderson'")
    accelerator = controls.make_accelerator(scf, mixing, anderson)
    started = perf_counter()
    a = z+n
    space = DiracOscillatorBasis(a, shells=shells, kappa_max=kappa_max,
                                spacing=spacing, radius=radius, oscillator_length=oscillator_length,parameter_set=parameter_set)
    if resolved_parameters is not None:
        space.parameters = resolved_parameters
    functional = make_spherical_functional(
        space, mode=mode, backend=backend, threads=threads, fock_outer_workers=fock_outer_workers,
        fock_scale=fock_scale, isovector_fock_scale=isovector_fock_scale,
        pion_vertex_scale=pion_vertex_scale, rho_tensor_vertex_scale=rho_tensor_vertex_scale,
        derivative_cusp_correction=derivative_cusp_correction, delta_extension=delta_extension, fock_acceleration=fock_acceleration,
    )
    r, w, par = space.r, space.w, space.parameters
    potentials, _ = controls.initial_fields(space, initial_fields)
    identity = controls.checkpoint_identity(space, z, n, mode,
        fock_scale=functional.fock_scale, isovector_fock_scale=isovector_fock_scale,
        pion_vertex_scale=pion_vertex_scale, rho_tensor_vertex_scale=rho_tensor_vertex_scale,
        derivative_cusp_correction=derivative_cusp_correction,
        delta_extension=functional.delta_extension.settings(), physical_profile=physical_profile,
        resolved_parameter_profile=resolved_parameter_profile)
    if restart_file is not None:
        try:
            potentials = controls.load_restart(restart_file, identity, space)
        except Exception:
            if hasattr(functional, "close"):
                functional.close()
            raise
    setup_done = perf_counter()
    history = []
    for iteration in range(1, max_iterations+1):
        occupied = space.fill_hartree_fock(potentials, n, z)
        normal = space.normal_from_orbits(occupied)
        fields = functional.evaluate(normal)
        residual = max(float(np.max(np.abs(fields.potentials[key]-potentials[key]))) for key in potentials)
        energy = fields.energy_no_cm
        history.append({"iteration": iteration, "energy_no_cm": energy, "residual_mev": residual})
        if progress:
            progress(history[-1])
        if checkpoint_interval and iteration % checkpoint_interval == 0:
            controls.save_restart(checkpoint, identity, space, potentials, None, iteration)
        if residual < tolerance and controls.energy_converged(history, energy_tolerance):
            break
        if iteration == max_iterations:
            controls.save_restart(checkpoint, identity, space, potentials, None, iteration)
            continue
        if accelerator is not None:
            potentials = accelerator.update(potentials, fields.potentials, iteration)
        else:
            for key in potentials:
                potentials[key] += mixing*(fields.potentials[key]-potentials[key])
    else:
        if hasattr(functional, "close"):
            functional.close()
        raise RuntimeError(f"Spherical DDRHF did not converge: residual {residual:g} MeV")
    iteration_done = perf_counter()
    density = fields.density
    numbers = 4*np.pi*np.sum(w*r*r*density, axis=1)
    rms = np.sqrt(4*np.pi*np.sum(w*r**4*density, axis=1)/numbers)
    cm = -.75*41*a**(-1/3)
    microscopic = center_of_mass(occupied, r, w, par.M, a, z)
    intrinsic = np.sqrt(rms*rms+np.array([microscopic["neutron_r2_correction"], microscopic["proton_r2_correction"]]))
    if checkpoint is not None:
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        profile_payload = {}
        if resolved_parameter_profile is not None:
            import json
            profile_payload['resolved_parameter_profile_json'] = np.array(
                json.dumps(resolved_parameter_profile, sort_keys=True, allow_nan=False))
        if physical_profile is not None:
            import json
            profile_payload['physical_profile_json'] = np.array(json.dumps(physical_profile,sort_keys=True,allow_nan=False))
        profile_payload.update({key: [o[key] for o in occupied]
                            for key in ("species", "kappa", "degeneracy", "radial", "radial_derivative", "radial_p2")})
        controls.save_restart(path, identity, space, potentials, None, iteration, extras=profile_payload)
    variation = None
    if check_variation:
        target = occupied[0]
        k, t, original = target["kappa"], target["species"], target["vector"]
        direction = np.cos(np.arange(original.size)+.37)
        for orbit in occupied:
            if (orbit["species"], orbit["kappa"]) == (t, k):
                direction -= (direction @ orbit["vector"])*orbit["vector"]
        direction /= np.linalg.norm(direction)
        def rotated(angle):
            vector = np.cos(angle)*original+np.sin(angle)*direction
            rho = dict(normal)
            rho[t, k] = normal[t, k]+np.outer(vector, vector)-np.outer(original, original)
            return vector, functional.evaluate(rho)
        angle, step = .037, 1e-5
        vector, probe = rotated(angle)
        tangent = -np.sin(angle)*original+np.cos(angle)*direction
        predicted = 2*target["degeneracy"]*float(tangent @ (space.kinetic[k]+probe.potentials[t, k]) @ vector)
        numerical = (rotated(angle+step)[1].energy_no_cm-rotated(angle-step)[1].energy_no_cm)/(2*step)
        variation = {"analytic_derivative_mev": predicted, "numerical_derivative_mev": numerical,
                     "error_mev": predicted-numerical, "passed": abs(predicted-numerical) < 2e-5}
    settings = space.settings() | {"mixing": mixing, "tolerance": tolerance, "backend": functional.backend,
                "initial_fields": controls.initial_options(initial_fields), "restart_file": str(restart_file) if restart_file else None,
                "restart_semantics": "restore fields; rebuild mixer history; iteration count starts at 1",
                "checkpoint_interval": checkpoint_interval, "energy_tolerance": energy_tolerance,
                "anderson": controls.anderson_options(anderson) if scf == "anderson" else None,
                "fock_scale": functional.fock_scale,
                "isovector_fock_scale": functional.isovector_fock_scale,
                "pion_vertex_scale":pion_vertex_scale,"rho_tensor_vertex_scale":rho_tensor_vertex_scale,
                "delta_extension": functional.delta_extension.settings(),
                "derivative_cusp_correction":derivative_cusp_correction,"derivative_channel_details":fields.derivative_details,
                "fock_acceleration": functional.fock_acceleration, "scf": scf, "scf_statistics": accelerator.statistics if accelerator is not None else {},
                "threads": threads, "fock_outer_workers": fock_outer_workers,
                "requested_thread_budget": functional.requested_thread_budget,
                "fock_inner_threads": functional.inner_threads,
                "timings_seconds": {"setup": setup_done-started,
                "iterations": iteration_done-setup_done, "total": perf_counter()-started}}
    if physical_profile is not None:
        import copy
        settings['physical_profile'] = copy.deepcopy(physical_profile)
    if resolved_parameter_profile is not None:
        import copy
        settings['resolved_parameter_profile'] = copy.deepcopy(resolved_parameter_profile)
    result = SphericalResult(
        {"Z": z, "N": n, "A": a}, par.name, mode, True, iteration, residual,
        energy, cm, energy+cm, microscopic["energy_cm_mev"], energy+microscopic["energy_cm_mev"],
        energy+microscopic["energy_cm_long2006_componentwise_mev"],
        float(rms[0]), float(rms[1]), float(np.sqrt(rms[1]**2+.64)),
        float(np.sqrt(intrinsic[1]**2+.64)), float(intrinsic[0]), float(intrinsic[1]), microscopic,
        {"n": float(numbers[0]), "p": float(numbers[1])}, fields.direct_energies, fields.exchange_energies,
        [{"species": "n" if o["species"] == 0 else "p", "kappa": o["kappa"],
          "degeneracy": o["degeneracy"], "energy_minus_mass": float(o["energy"]-par.M)} for o in occupied],
        settings, "Spherical DDRHF; derivative channels include contact counterterms and rearrangement; finite-basis checks required", variation)
    if hasattr(functional, "close"):
        functional.close()
    return result, {"r_fm": r, "rho_n_fm3": density[0], "rho_p_fm3": density[1]}, history
