import pandas as pd
from .calendar_provenance import exclusions,check_paths


def test_midnight_and_unknown_times():
    d=pd.DataFrame(dict(date=["Mon Jan 05 2026","Wed Jan 07 2026"],time=["17:00",None],
                        currency="USD",impact="High"))
    assert exclusions(d)=={"2026-01-06","2026-01-07","2026-01-08"}


def test_unknown_day_is_not_clear():
    labels=pd.Series({"2026-01-05":"CLEAR"})
    assert check_paths(["2026-01-05 16:30+00:00"],labels)["violations"]==1
