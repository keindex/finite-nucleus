"""Exercise installed-style entry points and configuration compatibility."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from finite_nucleus.application import main
from finite_nucleus.configuration import resolve


ROOT = Path(__file__).resolve().parents[1]


class PythonEntrypointTests(unittest.TestCase):
    def test_project_name_in_configuration_help(self):
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as error:
            main(["--help"])
        self.assertEqual(error.exception.code, 0)
        self.assertIn("finite-nucleus", output.getvalue())
        self.assertIn("相对论有限核", output.getvalue())

    def test_saved_profile_survives_project_rename(self):
        from finite_nucleus.interactions.parameters import get_parameters
        from finite_nucleus.interactions.physical_vertex_profile import restore_profile, scaled_vertices

        changed, saved = scaled_vertices(get_parameters("PKO1"), sigma=1.05)
        self.assertEqual(saved["schema"], "rhf_long.physical_vertex_profile.v1")
        self.assertEqual(restore_profile(json.loads(json.dumps(saved))), changed)

    def test_legacy_backend_is_recorded_as_python(self):
        for backend in ("auto", "python", "native", "fortran"):
            with self.subTest(backend=backend):
                _, call, resolved = resolve({"solver": {"backend": backend}})
                self.assertEqual(call["backend"], "python")
                self.assertEqual(resolved["solver"]["backend"], "python")

    def test_configuration_dry_run_does_not_create_output(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main([str(ROOT / "input.json"), "--dry-run"])
        self.assertEqual(result, 0)
        configuration = json.loads(output.getvalue())
        self.assertEqual(configuration["solver"]["backend"], "python")
        self.assertEqual(configuration["calculation"], "rh")

    def test_existing_matter_subcommand_dispatch(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["matter", "--points", "8", "--mode", "rh"])
        self.assertEqual(result, 0)
        data = json.loads(output.getvalue())
        self.assertIsInstance(data, dict)
        self.assertTrue(data)

    def test_source_entrypoint_runs_from_another_directory(self):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "run.py"), str(ROOT / "input.json"), "--dry-run"],
            cwd=ROOT.parent, capture_output=True, text=True, check=True,
        )
        self.assertEqual(json.loads(completed.stdout)["solver"]["backend"], "python")

    def test_package_defers_numpy_until_thread_policy_is_set(self):
        completed = subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
             "import finite_nucleus; assert 'numpy' not in sys.modules; "
             "from finite_nucleus.configuration import resolve; import os; "
             "assert os.environ['OPENBLAS_NUM_THREADS'] == '1'; "
             "from finite_nucleus import get_parameters, MatterResult, solve_matter; "
             "assert get_parameters('PKO1').name == 'PKO1'"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertEqual(completed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
