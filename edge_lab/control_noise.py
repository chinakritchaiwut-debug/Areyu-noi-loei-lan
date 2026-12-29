"""026. Conditional variance from drawing one time per matched event."""
import numpy as np
import pandas as pd
from .control_balance import run_feed, OUT


def summarize(data):
    s=data.groupby(["feed","family","minutes"]).agg(
        n=("day","size"),entry=("entry","mean"),sample=("sample","mean"),
        uniform=("uniform","mean"),balanced=("balanced","mean"),var_sum=("variance","sum"))
    s["draw_se"]=np.sqrt(s.var_sum)/s.n
    s["draw_shift"]=s["sample"]-s.uniform
    s["weight_shift"]=s.uniform-s.balanced
    s["dominant"]=s.draw_se>s.weight_shift.abs()+1e-12
    sign=lambda col: np.sign((s.entry-s[col]).round(12))
    s["draw_flip"]=sign("sample")!=sign("uniform")
    s["weight_flip"]=sign("uniform")!=sign("balanced")
    return s


if __name__=="__main__":
    d=pd.DataFrame(row for f in ("MT5","legacy") for row in run_feed(f,moments=True))
    orig=pd.read_parquet(OUT/"025"/"controls.parquet")
    pd.testing.assert_frame_equal(d[orig.columns],orig)
    report=summarize(d)
    assert len(report)==92 and d.variance.ge(0).all()
    report.to_csv(OUT/"026"/"summary.csv",mode="x")
    d.to_parquet(OUT/"026"/"moments.parquet",index=False)
    print(report.groupby(level=0)[["dominant","draw_flip","weight_flip"]].sum())
    print(report.groupby(level=0).draw_se.median())
