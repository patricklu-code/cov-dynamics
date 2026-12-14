import numpy as np
import pandas as pd

from pipeline import panel as pp


def bars(day: str, minutes: list[str], prices: list[float], iid: int = 1) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(f"{day} {m}", tz=pp.TZ) for m in minutes])
    return pd.DataFrame({"instrument_id": iid, "close": prices, "volume": 1}, index=idx)


def test_session_table_is_computed_day_by_day():
    """The table of a day does not depend on the other days in the file, so cutting days is the same as files
    that begin later."""
    a = bars("2021-02-05", ["08:33", "08:35", "08:36", "08:40"], [10.0, 11.0, 12.0, 13.0])
    b = bars("2021-02-08", ["08:34", "08:36", "08:39"], [20.0, 21.0, 22.0])
    both = pp.session_table(pd.concat([a, b]), "08:35", "08:45", 5)
    alone = pp.session_table(b, "08:35", "08:45", 5)
    cut = pp.clip_days(both, "2021-02-08", None)
    for name in ("px", "traded", "info"):
        assert cut[name].equals(alone[name]), name
    assert list(cut["px"].index) == [pd.Timestamp("2021-02-08")]
    # the bar stamped 08:34 closes at 08:35 (grid time 0); 08:36 closes at grid time 2; 08:39 at grid time 5
    assert list(alone["px"].iloc[0, :6]) == [20.0, 20.0, 21.0, 21.0, 21.0, 22.0]
    assert list(alone["traded"].iloc[0, :5]) == [False, True, False, False, True]


def test_clip_days_is_inclusive_and_optional():
    days = pd.DatetimeIndex(["2022-10-28", "2022-10-31", "2022-11-01"])
    t = {"px": pd.DataFrame({"x": [1, 2, 3]}, index=days), "info": pd.DataFrame({"y": [4, 5, 6]}, index=days)}
    assert list(pp.clip_days(t, None, "2022-10-31")["px"].x) == [1, 2]
    assert list(pp.clip_days(t, "2022-10-31", "2022-10-31")["info"].y) == [5]
    assert list(pp.clip_days(t, "2022-10-29", None)["px"].x) == [2, 3]
    assert pp.clip_days(t, None, None)["px"].equals(t["px"])


def test_drop_reasons_lists_each_failing_root_with_its_rules():
    days = pd.DatetimeIndex(["2021-03-01", "2021-03-02", "2021-03-03"])
    roots = ["A", "B"]
    activity = pd.DataFrame({"A": [0.9, 0.4, 0.9], "B": [0.9, 0.9, 0.9]}, index=days)
    gap = pd.DataFrame({"A": [3, 30, 3], "B": [3, 3, 3]}, index=days)
    flat = pd.DataFrame({"A": [True, True, True], "B": [True, True, False]}, index=days)
    checks = {"low_activity": activity >= 0.5, "long_gap": gap < 20, "flat_window": flat}
    good = pd.concat(checks.values()).groupby(level=0).all().all(axis=1)
    out = pp.drop_reasons(checks, activity, gap, good)
    assert list(out.root) == ["A", "B"] and [str(d) for d in out.date] == ["2021-03-02", "2021-03-03"]
    assert list(out.low_activity) == [True, False] and list(out.long_gap) == [True, False] and list(out.flat_window) == [False, True]
    assert list(out.roots_failing) == [1, 1] and set(roots) == set(out.root)


def test_longest_gap():
    traded = pd.DataFrame([[True, False, False, True, False], [False] * 5, [True] * 5])
    assert list(pp.longest_gap(traded)) == [2, 5, 0]
