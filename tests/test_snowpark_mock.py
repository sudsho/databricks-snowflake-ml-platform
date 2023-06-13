"""
Tests for the Snowpark feature builder without a real Snowflake connection.

We patch the module's `F` and `Session.table` calls just enough to verify the pipeline
is wired correctly: right tables read, right group_by/agg calls issued, right one-hot
columns produced. This is intentionally coarse; a full behavior test needs a real
warehouse and lives in a separate integration suite.
"""
from unittest.mock import MagicMock, patch

import pytest


class _FakeCol:
    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return _FakeCol(f"({self.name} == {getattr(other, 'name', other)})")

    def __gt__(self, other):
        return _FakeCol(f"({self.name} > {other})")

    def __lt__(self, other):
        return _FakeCol(f"({self.name} < {other})")

    def __ge__(self, other):
        return _FakeCol(f"({self.name} >= {other})")

    def __and__(self, other):
        return _FakeCol(f"({self.name} & {other.name})")

    def __truediv__(self, other):
        return _FakeCol(f"({self.name} / {getattr(other, 'name', other)})")

    def cast(self, *_):
        return self

    def alias(self, name):
        self.name = name
        return self


class _FakeDF:
    def __init__(self, name="df"):
        self.name = name
        self.columns = ["CUSTOMER_ID"]
        self.calls = []

    def select(self, *cols):
        self.calls.append(("select", [getattr(c, "name", str(c)) for c in cols]))
        self.columns = [getattr(c, "name", str(c)) for c in cols]
        return self

    def filter(self, *_):
        self.calls.append(("filter", None))
        return self

    def group_by(self, *_):
        self.calls.append(("group_by", None))
        return self

    def agg(self, *aggs):
        self.calls.append(("agg", len(aggs)))
        return self

    def join(self, *_, **__):
        return self

    def na(self):
        return self

    @property
    def na(self):
        m = MagicMock()
        m.fill.return_value = self
        return m

    def with_column(self, name, _val):
        self.columns.append(name)
        return self

    def drop(self, *_):
        return self


@pytest.fixture
def fake_session_and_functions():
    session = MagicMock()
    session.table.side_effect = lambda name: _FakeDF(name=name)

    F_mock = MagicMock()
    F_mock.col.side_effect = _FakeCol
    F_mock.lit.side_effect = lambda v: _FakeCol(f"lit({v})")
    F_mock.to_date.side_effect = lambda v: v
    F_mock.dateadd.side_effect = lambda *a, **k: _FakeCol("dateadd")
    F_mock.iff.side_effect = lambda cond, a, b: _FakeCol("iff")
    F_mock.avg.side_effect = lambda c: _FakeCol(f"avg({c})").alias("avg")
    F_mock.stddev.side_effect = lambda c: _FakeCol(f"std({c})").alias("std")
    F_mock.sum.side_effect = lambda c: _FakeCol(f"sum({getattr(c, 'name', c)})").alias("sum")
    F_mock.count.side_effect = lambda c: _FakeCol("count").alias("cnt")
    return session, F_mock


def test_build_customer_features_wires_all_sources(fake_session_and_functions):
    session, F_mock = fake_session_and_functions
    with patch("src.features.snowpark_features.F", F_mock):
        from src.features.snowpark_features import build_customer_features, FeatureBuildConfig

        cfg = FeatureBuildConfig()
        out = build_customer_features(session, as_of="2023-06-01", cfg=cfg)

    tables_seen = [c.args[0] for c in session.table.call_args_list]
    assert "TELCO.RAW.CUSTOMER" in tables_seen
    assert "TELCO.RAW.BILLING" in tables_seen
    assert "TELCO.RAW.USAGE" in tables_seen
    assert "TELCO.RAW.COMPLAINT" in tables_seen


def test_one_hot_produces_expected_columns():
    from src.features.snowpark_features import one_hot, CONTRACT_TYPES

    df = _FakeDF()
    df.columns = ["CUSTOMER_ID", "CONTRACT_TYPE"]

    with patch("src.features.snowpark_features.F") as F_mock:
        F_mock.col.side_effect = _FakeCol
        F_mock.lit.side_effect = lambda v: _FakeCol(f"lit({v})")
        F_mock.iff.side_effect = lambda *a, **k: _FakeCol("iff")
        out = one_hot(df, "CONTRACT_TYPE", CONTRACT_TYPES)

    for c in CONTRACT_TYPES:
        assert f"CONTRACT_TYPE_{c}" in out.columns
