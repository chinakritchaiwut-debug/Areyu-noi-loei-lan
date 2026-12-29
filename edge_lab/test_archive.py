import json,lzma,struct
import numpy as np
import pandas as pd
import pytest
from . import memory
from .duka import parse,pair_quotes
from .data import DATA,validate,sha
from .study import DEST,inputs,THAI

def test_importer():
    def quote(n):
        data=struct.pack(">5If",60,2000000+n,2000100+n,1999800+n,2000400+n,5)
        return parse(lzma.compress(data),"2025-06-01")
    bid,ask=quote(0),quote(200)
    x,m=pair_quotes(bid,ask)
    assert x.spread.iloc[0]==pytest.approx(.2) and x.high.iloc[0]==2000.4
    assert pair_quotes(ask,bid)[1]["crossed"]==1

def test_duplicate_protocol(tmp_path,monkeypatch):
    monkeypatch.setattr(memory,"OUT",tmp_path)
    monkeypatch.setattr(memory,"LOG",tmp_path/"test.csv")
    plan=tmp_path/"test.json"
    plan.write_text(json.dumps(dict(hypothesis="example",parameters={"n":1},data_version="v1",
                                    assumptions="fixed",prior_review="001",change="example")))
    memory.register("901",plan)
    with pytest.raises(ValueError,match="Duplicate"):
        memory.register("902",plan)

def test_published_data():
    for row in pd.read_csv(DATA/"manifest.csv").itertuples():
        path=DATA/row.provider/f"{row.source}_{row.tf}.parquet"
        assert sha(path)==row.sha256
        df=pd.read_parquet(path)
        assert len(df)==row.rows and df.provider.eq(row.provider).all()
        validate(df)

def test_archived_pairs():
    for name in ("MT5","legacy"):
        x=inputs(name)
        d=pd.read_parquet(DEST/f"{name}.parquet").query("status=='paired'")
        assert not d.duplicated(["day","family","scale"]).any()
        a,b=x.loc[d.time],x.loc[d.control]
        assert a.full.all() and b.full.all()
        assert (a.day.to_numpy()!=b.day.to_numpy()).all()
        assert np.array_equal(a.index.tz_convert(THAI).strftime("%Y-%m-%d"),d.day)
        for key in ["session","hour","quarter","regime"]:
            assert np.array_equal(a[key],b[key])
        for h in (5,15,30,60):
            assert (d[f"stress_{h}"]<=d[f"net_{h}"]).all()
            assert (d[f"mae_{h}"]>=0).all() and (d[f"mfe_{h}"]>=0).all()
            if h>5:
                prev={15:5,30:15,60:30}[h]
                for v in ("mae","mfe"):
                    assert (d[f"{v}_{h}"]>=d[f"{v}_{prev}"]).all()

