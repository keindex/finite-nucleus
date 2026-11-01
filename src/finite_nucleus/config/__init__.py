"""Configuration validation, command dispatch and calculation persistence."""
import os


# Set the numeric thread budget before any scientific libraries are imported.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
