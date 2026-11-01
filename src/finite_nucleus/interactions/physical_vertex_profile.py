"""Explicit local changes of physical vertices; does not modify published sets."""
from dataclasses import asdict,replace
import math
import hashlib
import json

def profile_digest(profile):
    payload={k:v for k,v in profile.items() if k!='sha256'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def scaled_vertices(base, *, sigma=1., omega=1., rho_vector=1., pion=1., rho_tensor=1.):
    """Hold density-shape parameters fixed; all scales strictly positive.

    f_rho(0)=kappa_rho*g_rho(0), so rho-vector changes require compensating
    kappa_rho to keep f_rho fixed. This helper is not registered in the solver.
    """
    scales=dict(sigma=sigma,omega=omega,rho_vector=rho_vector,pion=pion,rho_tensor=rho_tensor)
    if any(isinstance(x,bool) or not math.isfinite(x) or x<=0 for x in scales.values()):
        raise ValueError('Local vertex scales must be finite and positive')
    if base.kappa_rho==0 and rho_tensor!=1:
        raise ValueError('Cannot scale a tensor vertex absent from the base set')
    if base.f_pi==0 and pion!=1:
        raise ValueError('Cannot scale a pion vertex absent from the base set')
    changed=replace(base,g_sigma=base.g_sigma*sigma,g_omega=base.g_omega*omega,
        g_rho=base.g_rho*rho_vector,f_pi=base.f_pi*pion,
        kappa_rho=base.kappa_rho*rho_tensor/rho_vector)
    # Keep the persisted schema identity so existing profile digests remain valid.
    profile=dict(schema='rhf_long.physical_vertex_profile.v1',base_parameters=asdict(base),parameters=asdict(changed),scales=scales,
        scope='Physical vertex-amplitude profile at unchanged density shapes. Requires explicit solver and provenance integration before production use; base name alone is insufficient identity.')
    profile['sha256']=profile_digest(profile)
    return changed,profile

def restore_profile(profile):
    from .parameters import DDParameters, get_parameters
    if profile.get('schema')!='rhf_long.physical_vertex_profile.v1' or profile.get('sha256')!=profile_digest(profile):
        raise ValueError('Missing, unsupported or modified physical profile')
    base=DDParameters(**profile['base_parameters'])
    if asdict(get_parameters(base.name))!=asdict(base):
        raise ValueError('Base parameters differ from the published set in this runtime')
    changed,expected=scaled_vertices(base,**profile['scales'])
    if expected!=profile:
        raise ValueError('Saved parameters do not follow the recorded vertex changes')
    return changed
