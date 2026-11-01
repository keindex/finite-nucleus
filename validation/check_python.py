"""Check Python dense/low-rank kernels against independent reference assembly."""
import json
import os
from pathlib import Path
import sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
import numpy as np
from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
from finite_nucleus.functionals.functional import SphericalFunctional
from finite_nucleus.functionals.parallel_functional import make_spherical_functional

rows=[]
for par in ('PKO1','PKA1'):
    space=DiracOscillatorBasis(16,shells=4,kappa_max=2,spacing=.20,radius=14.,parameter_set=par)
    occupied=space.fill_hartree_fock(space.initial_potentials(),8,8)
    rho=space.normal_from_orbits(occupied)
    # Fractional positive density exercises the HFB-compatible factorization.
    rho={k:.83*v for k,v in rho.items()}
    reference=SphericalFunctional(space,backend='python',fock_acceleration='dense').evaluate(rho)
    for acceleration,workers in [('dense',1),('lowrank',1),('lowrank',2)]:
        fn=make_spherical_functional(space,backend='python',fock_acceleration=acceleration,
                                     threads=2 if workers==2 else 1,fock_outer_workers=workers)
        actual=fn.evaluate(rho)
        error=max(float(np.max(np.abs(actual.potentials[k]-reference.potentials[k]))) for k in rho)
        e=abs(actual.energy_no_cm-reference.energy_no_cm)
        row=dict(parameter=par,acceleration=acceleration,workers=workers,field_error_mev=error,energy_error_mev=e)
        rows.append(row)
        if hasattr(fn,'close'):fn.close()
        assert error<2e-8 and e<2e-8,row
(root/'validation/python_equivalence.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
