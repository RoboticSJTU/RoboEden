"""Sparse acceleration for bounded attachment fitting."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(None)
def _load():
    try:
        f=ct.CDLL(str(Path(__file__).with_name('_cover.so'))).solve
    except OSError:
        return None
    f.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    return f

def solve(data,order,sizes):
    f=_load()
    if f is None:return None
    data=np.ascontiguousarray(data,np.uint8)
    n,m=data.shape
    out=np.empty(2*m+2,np.int32)
    order=np.ascontiguousarray(order,np.int32)
    k=f(n,m,data.ctypes.data,order.ctypes.data,out.ctypes.data)
    if k<0:return None
    if not k:return list(range(m))
    solutions=[]
    for _ in range(k):
        indices=out[1:1+out[0]].tolist()
        solutions.append(indices)
        out=out[1+out[0]:]
    result=min(solutions,key=lambda a:(len(a),-float(sizes[a].sum())))
    return result
