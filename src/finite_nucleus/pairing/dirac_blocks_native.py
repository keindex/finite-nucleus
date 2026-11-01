"""Ordered SciPy evaluation of unequal-size Dirac blocks."""
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from scipy.linalg import eigh


class DiracBlockBatch:
    def __init__(self,workers,driver):
        if isinstance(workers,bool) or not isinstance(workers,Integral) or not 1<=workers<=64:
            raise ValueError('workers must be an integer in [1,64]')
        if driver not in ('evr','evd'):raise ValueError('driver must be evr or evd')
        self.workers,self.driver=int(workers),driver

    def evaluate(self,prepared,mu,gap):
        from .dirac_bogoliubov import _hfb_matrix, _select_eigensystem
        def evaluate_block(key):
            matrix=_hfb_matrix(prepared[key],mu)
            values,vectors=eigh(matrix,driver=self.driver,check_finite=False)
            return key,_select_eigensystem(prepared[key],matrix,values,vectors,gap)
        if self.workers==1:return dict(map(evaluate_block,prepared))
        with ThreadPoolExecutor(max_workers=min(self.workers,len(prepared))) as pool:
            return dict(pool.map(evaluate_block,prepared))
