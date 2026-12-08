import numpy as np
import pandas as pd
from src.extra_experiments import CrossAssetMF
from src.statistical_tests import paired_day_bootstrap

def test_mf_frozen_and_observed_preserved():
    w=pd.DataFrame([[1.,2.,3.],[2.,4.,6.],[3.,6.,9.],[4.,8.,12.]],columns=list("ABC"))
    mf=CrossAssetMF(rank=1,iterations=3).fit(w)
    z=pd.DataFrame([[1.,np.nan,3.],[2.,4.,6.]],columns=w.columns)
    a=mf.transform(z)
    z.iloc[1]=[100.,200.,300.]
    b=mf.transform(z)
    np.testing.assert_allclose(a.iloc[0],b.iloc[0])
    assert a.iloc[0,0]==1 and a.iloc[0,2]==3 and np.isfinite(a.iloc[0,1])

def test_paired_day_bootstrap():
    a=pd.DataFrame({"asset":["A","A"],"timestamp":pd.to_datetime(["2021-07-01","2021-07-02"]),
                    "y":[1.,2.],"pred":[1.,2.]})
    b=a.assign(pred=[2.,3.])
    r=paired_day_bootstrap(a,b,draws=20)
    assert r["ci_low"]==r["ci_high"]==-1.
