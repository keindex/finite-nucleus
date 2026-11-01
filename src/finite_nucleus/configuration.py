"""Compatible entry point for strict spherical RHF/RHFB configuration files."""
import sys

from finite_nucleus.config.cli import main
from finite_nucleus.config.resolution import BUILTINS, reject_unknown, resolve
from finite_nucleus.config.runtime import ROOT, write_json

__all__ = ["BUILTINS", "ROOT", "main", "reject_unknown", "resolve", "write_json"]


if __name__ == "__main__":
    sys.exit(main())
