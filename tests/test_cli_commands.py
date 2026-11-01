"""Preserve command defaults, solver routing and output contracts."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from finite_nucleus import cli
from finite_nucleus.commands.parser import build_parser


@dataclass
class CompletedState:
    converged: bool = True


class CommandTests(unittest.TestCase):
    def test_finite_defaults_and_backend_choices(self):
        parser = build_parser()
        spherical = parser.parse_args(["spherical"])
        paired = parser.parse_args(["rhfb"])
        self.assertEqual((spherical.n, spherical.shells, spherical.spacing,
                          spherical.radius, spherical.mixing, spherical.max_iterations),
                         (8, 12, .08, 16.8, .25, 250))
        self.assertEqual((paired.n, paired.shells, paired.spacing, paired.radius,
                          paired.mixing, paired.max_iterations), (10, 8, .12, 14.4, .3, 400))
        self.assertEqual(parser.parse_args(["spherical", "--backend", "reference"]).backend,
                         "reference")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            parser.parse_args(["rhfb", "--backend", "reference"])
        self.assertEqual(error.exception.code, 2)

    def test_spherical_routing_and_result_files(self):
        from finite_nucleus.solvers import spherical
        profiles = {"r_fm": np.array([0., 1.]), "rho_n_fm3": np.array([.1, .2])}
        history = [{"iteration": 1}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested/result.json"
            csv = Path(directory) / "profiles/density.csv"
            with patch.object(spherical, "solve_spherical", return_value=(CompletedState(), profiles, history)) as solve:
                with redirect_stdout(io.StringIO()):
                    code = cli.main(["spherical", "--set", "PKO1", "--z", "10", "--n", "10",
                                     "--check-variation", "--backend", "reference",
                                     "--output", str(output), "--profiles", str(csv)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")),
                             {"converged": True, "iteration_history": history})
            self.assertEqual(csv.read_text(encoding="utf-8").splitlines()[0], "r_fm,rho_n_fm3")
            np.testing.assert_allclose(np.loadtxt(csv, delimiter=",", skiprows=1),
                                       np.column_stack(list(profiles.values())))
        options = solve.call_args.kwargs
        self.assertEqual((options["z"], options["n"], options["parameter_set"], options["mode"]),
                         (10, 10, "PKO1", "rhf"))
        self.assertTrue(options["check_variation"])
        self.assertNotIn("pairing_force", options)

    def test_paired_command_routes_pairing_controls(self):
        from finite_nucleus.solvers import rhfb
        with patch.object(rhfb, "solve_rhfb", return_value=(CompletedState(), {}, [])) as solve:
            output = io.StringIO()
            with redirect_stdout(output):
                code = cli.main(["rhfb", "--pairing-force", "tmr", "--pairing-strength", ".7",
                                 "--pairing-mixing", ".2", "--no-sea", "projected"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(output.getvalue())["converged"])
        options = solve.call_args.kwargs
        self.assertEqual((options["pairing_force"], options["pairing_strength"],
                          options["pairing_mixing"], options["no_sea"]),
                         ("tmr", .7, .2, "projected"))
        self.assertNotIn("check_variation", options)
        self.assertNotIn("mode", options)

    def test_execution_errors_and_benchmark_exit_status(self):
        with patch.object(cli, "execute", side_effect=ValueError("invalid model")):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                cli.main(["matter"])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(stderr.getvalue(), "error: invalid model\n")
        with patch.object(cli, "execute", return_value={"passed": False}):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["benchmark"]), 1)


if __name__ == "__main__":
    unittest.main()
