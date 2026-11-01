"""Production controls: actual SCF restart, species pairing and output conventions."""
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run
from finite_nucleus.solvers.spherical import solve_spherical
from finite_nucleus.solvers.rhfb import solve_rhfb
from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
from finite_nucleus.solvers import solver_controls as controls
from finite_nucleus.observables.output_conventions import selected_observables

BASE = dict(parameter_set="DD-ME2", shells=4, kappa_max=3, spacing=.24,
            radius=14.4, fock_scale=0., backend="python", tolerance=2e-6)


class ControlTests(unittest.TestCase):
    def test_default_initial_fields_identical(self):
        space = DiracOscillatorBasis(16, shells=4, spacing=.24)
        fields, _ = controls.initial_fields(space, None)
        for key, value in space.initial_potentials().items():
            np.testing.assert_array_equal(value, fields[key])
        changed, _ = controls.initial_fields(space, {"upper_depth_mev": -55.})
        self.assertGreater(max(np.max(abs(fields[k]-changed[k])) for k in fields), 1.)

    def test_bad_configuration_fails_before_calculation(self):
        cases = [dict(initial_fields={"diffuseness_fm": 0}), dict(anderson={"history": 0}),
            dict(anderson={"typo": 1}), dict(number_tolerance=False), dict(pairing_tolerance=-1.),
            dict(pairing_strength_n=-.1), dict(pairing_parameters={"G": 728}),
            dict(checkpoint_interval=1.5), dict(energy_tolerance=float("nan")),
            dict(restart_file="state.npz", initial_fields={"upper_depth_mev": -40}),
            dict(scf="linear", anderson={"history": 4})]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                run.resolve(dict(calculation="rhb", solver=dict(parameter_set="DD-ME2", **case)))
        with self.assertRaises(ValueError):
            run.resolve(dict(solver=dict(checkpoint_interval=5), output=dict(checkpoint=False)))
        with self.assertRaises(ValueError):
            run.resolve(dict(calculation="rhfb", output=dict(observables=dict(energy_cm="long2006"))))

    def test_hartree_restart_and_identity_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"state.npz"
            fresh, _, _ = solve_spherical(8, 8, mode="rh", **BASE)
            periodic_iterations = []
            def observe(row):
                if row["iteration"] == 3:
                    with np.load(path, allow_pickle=False) as saved:
                        periodic_iterations.append(int(saved["saved_iteration"]))
            with self.assertRaisesRegex(RuntimeError, "did not converge"):
                solve_spherical(8, 8, mode="rh", **BASE, checkpoint=path, checkpoint_interval=2, max_iterations=3, progress=observe)
            self.assertEqual(periodic_iterations, [2])
            self.assertTrue(path.exists())
            resumed, _, _ = solve_spherical(8, 8, mode="rh", **BASE, restart_file=path, checkpoint=path)
            self.assertLess(abs(fresh.energy_no_cm-resumed.energy_no_cm), 2e-6)
            final, _, _ = solve_spherical(8, 8, mode="rh", **BASE, restart_file=path)
            self.assertEqual(final.iterations, 1)
            self.assertAlmostEqual(final.energy_no_cm, resumed.energy_no_cm, places=11)
            for changed in (dict(n=20), dict(parameter_set="DD-ME1"), dict(shells=6), dict(oscillator_length=1.9)):
                kwargs = dict(BASE, z=8, n=8, mode="rh", restart_file=path) | changed
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "Incompatible restart"):
                    solve_spherical(**kwargs)

    def test_neutron_only_pairing_restart_and_force_parameters(self):
        for force in ("gogny_d1s", "tmr"):
            with self.subTest(force=force), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/"state.npz"
                options = dict(BASE, pairing_force=force, pairing_strength=0., pairing_strength_n=1.,
                    pairing_tolerance=3e-6, energy_tolerance=1e-7, number_tolerance=1e-8)
                result, _, _ = solve_rhfb(8, 10, **options, checkpoint=path)
                self.assertLess(result.pairing_energies["n"], -.01)
                self.assertEqual(result.pairing_energies["p"], 0.)
                self.assertLess(abs(result.particle_numbers["n"]-10), 2e-8)
                with self.assertRaisesRegex(RuntimeError, "did not converge"):
                    solve_rhfb(8, 10, **options, checkpoint=path, max_iterations=3, checkpoint_interval=2)
                resumed, _, _ = solve_rhfb(8, 10, **options, restart_file=path, checkpoint=path)
                self.assertLess(abs(result.energy_no_cm-resumed.energy_no_cm), 2e-6)
                self.assertLess(abs(result.average_pairing_gaps_mev["n"]-resumed.average_pairing_gaps_mev["n"]), 2e-5)
                with self.assertRaisesRegex(ValueError, "Incompatible restart"):
                    solve_rhfb(8, 10, **(options | dict(pairing_strength_n=.9)), restart_file=path)
                if force == "tmr":
                    custom, _, _ = solve_rhfb(8, 10, **options, pairing_parameters={"G": 760., "a_squared": .43})
                    self.assertEqual(custom.settings["pairing_G_mev_fm3"], 760.)
                    self.assertGreater(abs(custom.pairing_energies["n"]-result.pairing_energies["n"]), .01)

    def test_proton_only_pairing(self):
        result, _, _ = solve_rhfb(10, 8, **BASE, pairing_force="tmr", pairing_strength_n=0., pairing_strength_p=1.)
        self.assertEqual(result.pairing_energies["n"], 0.)
        self.assertLess(result.pairing_energies["p"], -.01)

    def test_checkpoint_rejects_legacy_and_nonfinite_matrices(self):
        space = DiracOscillatorBasis(16, shells=4, spacing=.24)
        fields, _ = controls.initial_fields(space, None)
        identity = controls.checkpoint_identity(space, 8, 8, "rh")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"state.npz"
            np.savez(path, r=space.r)
            with self.assertRaisesRegex(ValueError, "Legacy"):
                controls.load_restart(path, identity, space)
            fields[next(iter(fields))][0, 0] = np.nan
            controls.save_restart(path, identity, space, fields, None, 1)
            with self.assertRaisesRegex(ValueError, "Invalid restart matrix"):
                controls.load_restart(path, identity, space)

    def test_output_convention_analytic_shifts(self):
        result = dict(mode="rh", nucleus=dict(Z=8, N=10, A=18), proton_rms_radius=2.5,
            energy_no_cm=-120., center_of_mass=dict(energy_cm_mev=-7., proton_r2_correction=-.1,
                                                   energy_cm_long2006_componentwise_mev=-6.))
        default = selected_observables(result, None)
        changed = selected_observables(result, dict(energy_cm="none", radius_cm="none",
            proton_charge_r2_fm2=.77, neutron_charge_r2_fm2=-.116))
        self.assertEqual(default["energy_mev"], -127.)
        self.assertEqual(changed["energy_mev"], -120.)
        self.assertAlmostEqual(changed["charge_rms_radius_fm"]**2, 2.5**2+.77-10/8*.116)
        self.assertEqual(selected_observables(result, {"energy_cm": "long2006"})["energy_mev"], -126.)


if __name__ == "__main__":
    unittest.main()
