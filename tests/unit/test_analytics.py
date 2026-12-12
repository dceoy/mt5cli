"""Tests for mt5cli.analytics."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

import mt5cli.analytics as analytics_module
from mt5cli.analytics import create_analytics_views, publish_dashboard
from mt5cli.history import create_positions_reconstructed_view, get_table_columns
from mt5cli.observability import create_snapshot_tables, start_snapshot_run

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterator

_DEALS_DDL = (
    "CREATE TABLE history_deals ("
    " ticket INTEGER, position_id INTEGER, symbol TEXT, time TEXT, type INTEGER,"
    " entry INTEGER, volume REAL, price REAL, profit REAL, commission REAL,"
    " swap REAL, fee REAL, magic INTEGER)"
)
_DEALS: list[tuple[object, ...]] = [
    # 100: buy, full close, NULL fee -> net 100 - 4 - 1 = 95
    (1, 100, "EURUSD", "2024-01-01 10:00:00", 0, 0, 1.0, 1.1, 0.0, -2.0, 0.0, None, 1),
    (
        2,
        100,
        "EURUSD",
        "2024-01-01 12:00:00",
        1,
        1,
        1.0,
        1.2,
        100.0,
        -2.0,
        -1.0,
        None,
        1,
    ),
    # 101: buy, two partial closes on different days -> net 40 - 1 - 2 - 0.5 = 36.5
    (3, 101, "EURUSD", "2024-01-02 09:00:00", 0, 0, 2.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1),
    (4, 101, "EURUSD", "2024-01-02 10:00:00", 1, 1, 1.0, 1.1, 10.0, None, 0.0, 0.0, 1),
    (
        5,
        101,
        "EURUSD",
        "2024-01-03 10:00:00",
        1,
        1,
        1.0,
        1.3,
        30.0,
        None,
        -2.0,
        -0.5,
        1,
    ),
    # 102: sell loss for another magic -> net -50 - 1 = -51
    (6, 102, "GBPUSD", "2024-01-03 11:00:00", 1, 0, 1.0, 1.5, 0.0, -0.5, 0.0, 0.0, 2),
    (
        7,
        102,
        "GBPUSD",
        "2024-01-03 13:00:00",
        0,
        1,
        1.0,
        1.55,
        -50.0,
        -0.5,
        0.0,
        0.0,
        2,
    ),
    # 103: reversal (DEAL_ENTRY_INOUT) closes the original position
    (8, 103, "EURUSD", "2024-01-04 09:00:00", 0, 0, 1.0, 1.1, 0.0, 0.0, 0.0, 0.0, 1),
    (9, 103, "EURUSD", "2024-01-04 10:00:00", 1, 2, 2.0, 1.1, 0.0, 0.0, 0.0, 0.0, 1),
    # 104: still open; 105: only partially closed (no trade leg, but its
    # realized events still count)
    (10, 104, "EURUSD", "2024-01-05 09:00:00", 0, 0, 1.0, 1.1, 0.0, 0.0, 0.0, 0.0, 1),
    (12, 105, "EURUSD", "2024-01-06 09:00:00", 0, 0, 2.0, 1.1, 0.0, 0.0, 0.0, 0.0, 1),
    (13, 105, "EURUSD", "2024-01-06 10:00:00", 1, 1, 1.0, 1.2, 5.0, 0.0, 0.0, 0.0, 1),
    # Balance row and position_id 0 are excluded.
    (11, 0, "", "2024-01-05 10:00:00", 2, 0, 0.0, 0.0, 500.0, 0.0, 0.0, 0.0, 0),
]


def _make_db(
    path: Path, ddl: str = _DEALS_DDL, rows: list[tuple[object, ...]] | None = None
) -> Path:
    with sqlite3.connect(path) as conn:
        conn.execute(ddl)
        data = _DEALS if rows is None else rows
        if data:
            marks = ", ".join("?" * len(data[0]))
            conn.executemany(f"INSERT INTO history_deals VALUES ({marks})", data)  # ruff: ignore[hardcoded-sql-expression]
    return path


def _query(path: Path, sql: str) -> pd.DataFrame:
    with sqlite3.connect(path) as conn:
        return pd.read_sql_query(sql, conn)  # pyright: ignore[reportUnknownMemberType]


def _approx(expected: object) -> object:
    return pytest.approx(expected)  # pyright: ignore[reportUnknownMemberType]


_GENERATION_FILE = re.compile(r"^(?P<name>[a-z_]+)\.\d{8}T\d{6}Z-[0-9a-f]{8}\.parquet$")


def _dataset(out: Path, manifest: dict[str, Any], name: str) -> pd.DataFrame:
    entry = next(d for d in manifest["datasets"] if d["name"] == name)
    return pd.read_parquet(out / entry["file"])


def _manifest_files(manifest: dict[str, Any]) -> set[str]:
    return {d["file"] for d in manifest["datasets"]}


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """SQLite history database with the shared deal scenarios."""
    path = _make_db(tmp_path / "history.db")
    with sqlite3.connect(path) as conn:
        assert create_analytics_views(conn)
    return path


class TestAnalyticsTrades:
    """Tests for the canonical analytics_trades view."""

    def test_reconstructs_closed_positions_only(self, db: Path) -> None:
        """Open/partial positions, balance rows, and position_id 0 are excluded."""
        trades = _query(db, "SELECT * FROM analytics_trades ORDER BY position_id")
        assert trades["position_id"].tolist() == [100, 101, 102, 103]

    @pytest.mark.parametrize(
        ("position_id", "expected"),
        [
            (
                100,
                {
                    "side": "buy",
                    "magic": 1,
                    "volume": 1.0,
                    "profit": 100.0,
                    "commission": -4.0,
                    "swap": -1.0,
                    "fee": 0.0,
                    "net_profit": 95.0,
                    "holding_seconds": 7200,
                    "open_time": "2024-01-01 10:00:00",
                    "close_time": "2024-01-01 12:00:00",
                    "close_date": "2024-01-01",
                    "entry_price": 1.1,
                    "exit_price": 1.2,
                },
            ),
            (
                101,
                {
                    "side": "buy",
                    "magic": 1,
                    "volume": 2.0,
                    "profit": 40.0,
                    "commission": -1.0,
                    "swap": -2.0,
                    "fee": -0.5,
                    "net_profit": 36.5,
                    "holding_seconds": 90000,
                    "close_date": "2024-01-03",
                    "exit_price": 1.2,
                },
            ),
            (
                102,
                {
                    "side": "sell",
                    "magic": 2,
                    "net_profit": -51.0,
                    "close_date": "2024-01-03",
                },
            ),
            (103, {"reversal_count": 1, "deals_count": 2, "net_profit": 0.0}),
        ],
        ids=["full-close", "partial-closes", "sell-loss", "inout-reversal"],
    )
    def test_trade_values(
        self, db: Path, position_id: int, expected: dict[str, object]
    ) -> None:
        """Trade rows carry weighted prices, costs, and fee-inclusive net P/L."""
        row = _query(
            db,
            f"SELECT * FROM analytics_trades WHERE position_id = {position_id}",  # ruff: ignore[hardcoded-sql-expression]
        ).iloc[0]
        for column, value in expected.items():
            assert row[column] == _approx(value), column

    def test_scale_in_with_float_lots_counts_as_closed(self, tmp_path: Path) -> None:
        """Lots that sum with float error (0.1 + 0.2 vs 0.3) still close a trade."""
        rows: list[tuple[object, ...]] = [
            (
                1,
                20,
                "EURUSD",
                "2024-01-01 10:00:00",
                0,
                0,
                0.1,
                1.1,
                0.0,
                0.0,
                0.0,
                0.0,
                1,
            ),
            (
                2,
                20,
                "EURUSD",
                "2024-01-01 10:01:00",
                0,
                0,
                0.2,
                1.1,
                0.0,
                0.0,
                0.0,
                0.0,
                1,
            ),
            (
                3,
                20,
                "EURUSD",
                "2024-01-01 11:00:00",
                1,
                1,
                0.3,
                1.2,
                9.0,
                0.0,
                0.0,
                0.0,
                1,
            ),
        ]
        path = _make_db(tmp_path / "float.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        trades = _query(path, "SELECT position_id, net_profit FROM analytics_trades")
        assert trades["position_id"].tolist() == [20]
        assert trades["net_profit"].tolist() == _approx([9.0])

    def test_missing_optional_columns_default(self, tmp_path: Path) -> None:
        """Missing ticket, magic and cost columns fall back to rowid, NULL and zero."""
        ddl = (
            "CREATE TABLE history_deals (position_id INTEGER,"
            " symbol TEXT, time INTEGER, type INTEGER, entry INTEGER,"
            " volume REAL, price REAL, profit REAL)"
        )
        rows: list[tuple[object, ...]] = [
            (7, "EURUSD", 1000, 0, 0, 1.0, 1.1, 0.0),
            (7, "EURUSD", 2000, 1, 1, 1.0, 1.2, 5.0),
        ]
        path = _make_db(tmp_path / "old.db", ddl, rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        row = _query(path, "SELECT * FROM analytics_trades").iloc[0]
        assert pd.isna(row["magic"])
        assert (row["commission"], row["swap"], row["fee"]) == (0, 0, 0)
        assert row["net_profit"] == _approx(5.0)
        assert row["holding_seconds"] == 1000

    def test_missing_required_columns_skips_views(self, tmp_path: Path) -> None:
        """History without reconstruction columns creates no analytics views."""
        path = _make_db(
            tmp_path / "bad.db", "CREATE TABLE history_deals (symbol TEXT)", []
        )
        with sqlite3.connect(path) as conn:
            assert not create_analytics_views(conn)
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        assert not {n for n in names if n.startswith("analytics_")}

    def test_idempotent(self, db: Path) -> None:
        """Rebuilding the views is safe."""
        with sqlite3.connect(db) as conn:
            assert create_analytics_views(conn)
            count = conn.execute("SELECT COUNT(*) FROM analytics_trades").fetchone()
        assert count == (4,)


class TestAggregateViews:
    """Tests for daily, strategy, and equity views."""

    def test_daily_pnl_is_cash_basis_by_symbol_and_magic(self, db: Path) -> None:
        """Daily rows hold deal-time cash flows split by symbol and magic."""
        daily = _query(db, "SELECT * FROM analytics_daily_pnl ORDER BY date, symbol")
        assert daily[["date", "symbol", "magic"]].to_numpy().tolist() == [
            ["2024-01-01", "EURUSD", 1],
            ["2024-01-02", "EURUSD", 1],
            ["2024-01-03", "EURUSD", 1],
            ["2024-01-03", "GBPUSD", 2],
            ["2024-01-04", "EURUSD", 1],
            ["2024-01-05", "EURUSD", 1],
            ["2024-01-06", "EURUSD", 1],
        ]
        # Position 101 realizes 10 on Jan 2 and 30 on Jan 3, not 40 on Jan 3, and
        # position 105 shows its partial-close profit while still open.
        assert daily["net_profit"].tolist() == _approx([
            95.0,
            9.0,
            27.5,
            -51.0,
            0.0,
            0.0,
            5.0,
        ])
        assert daily["event_count"].tolist() == [2, 2, 1, 2, 3, 1, 2]

    def test_open_leg_events_do_not_wait_for_the_final_close(
        self, tmp_path: Path
    ) -> None:
        """A partial close is realized when it happens, before the leg completes."""
        rows: list[tuple[object, ...]] = [
            (
                1,
                9,
                "EURUSD",
                "2024-02-01 09:00:00",
                0,
                0,
                2.0,
                1.1,
                0.0,
                -1.0,
                0.0,
                0.0,
                3,
            ),
            (
                2,
                9,
                "EURUSD",
                "2024-02-01 10:00:00",
                1,
                1,
                1.0,
                1.2,
                5.0,
                0.0,
                0.0,
                0.0,
                3,
            ),
        ]
        path = _make_db(tmp_path / "open.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        assert _query(path, "SELECT * FROM analytics_trades").empty
        daily = _query(path, "SELECT * FROM analytics_daily_pnl")
        assert daily["date"].tolist() == ["2024-02-01"]
        assert daily["magic"].tolist() == [3]
        assert daily["net_profit"].tolist() == _approx([4.0])

    def test_events_reconcile_with_trade_legs(self, db: Path) -> None:
        """Realized events of completed legs sum to each leg's net profit."""
        diff = _query(
            db,
            "SELECT t.position_id, t.net_profit - SUM(e.net_profit) AS diff"
            " FROM analytics_trades t JOIN analytics_realized_events e"
            " ON e.position_id = t.position_id AND e.leg_index = t.leg_index"
            " GROUP BY t.position_id, t.leg_index",
        )
        assert len(diff) == 4
        assert diff["diff"].tolist() == _approx([0.0] * 4)

    def test_strategy_stats_metrics(self, db: Path) -> None:
        """Strategy rows expose win/loss counts, rates, and profit factor."""
        stats = (
            _query(db, "SELECT * FROM analytics_strategy_stats")
            .set_index("symbol")
            .to_dict("index")
        )
        eur = stats["EURUSD"]
        assert (eur["trade_count"], eur["wins"], eur["losses"]) == (3, 2, 0)
        assert eur["win_rate"] == _approx(2 / 3)
        assert eur["net_profit"] == _approx(131.5)
        assert eur["avg_trade"] == _approx(131.5 / 3)
        assert eur["gross_profit"] == _approx(131.5)
        assert eur["profit_factor"] is None or pd.isna(eur["profit_factor"])
        gbp = stats["GBPUSD"]
        assert (gbp["wins"], gbp["losses"], gbp["magic"]) == (0, 1, 2)
        assert gbp["gross_loss"] == _approx(-51.0)
        assert gbp["profit_factor"] == 0
        assert eur["first_open_time"] == "2024-01-01 10:00:00"

    def test_equity_is_cumulative_in_event_order(self, db: Path) -> None:
        """Cumulative net profit accumulates by deal timestamp."""
        equity = _query(db, "SELECT * FROM analytics_equity ORDER BY time, ticket")
        assert equity["cumulative_net_profit"].tolist() == _approx([
            *[-2.0, 95.0, 94.0, 104.0, 131.5, 131.0],
            *[80.5] * 6,
            85.5,
        ])


class TestReversalLegs:
    """Tests for position reversals (DEAL_ENTRY_INOUT) split into trade legs."""

    @staticmethod
    def _rows(*deals: tuple[object, ...]) -> list[tuple[object, ...]]:
        return [
            (
                i,
                200,
                "EURUSD",
                time,
                kind,
                entry,
                volume,
                price,
                profit,
                comm,
                swap,
                0.0,
                1,
            )
            for i, (time, kind, entry, volume, price, profit, comm, swap) in enumerate(
                deals, start=1
            )
        ]

    def _legs(self, tmp_path: Path, rows: list[tuple[object, ...]]) -> pd.DataFrame:
        path = _make_db(tmp_path / "rev.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        return _query(path, "SELECT * FROM analytics_trades ORDER BY leg_index")

    def test_reversal_equity_realizes_closed_leg_before_new_leg(
        self, tmp_path: Path
    ) -> None:
        """The reversal deal's exit portion accumulates before its new-leg entry."""
        path = _make_db(
            tmp_path / "equity.db",
            rows=self._rows(
                ("2024-01-01 10:00:00", 0, 0, 1.0, 1.10, 0.0, -1.0, 0.0),
                ("2024-01-02 10:00:00", 1, 2, 3.0, 1.20, 10.0, -3.0, -1.0),
                ("2024-01-03 10:00:00", 0, 1, 2.0, 1.25, 0.0, -2.0, 0.0),
            ),
        )
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        equity = _query(
            path,
            "SELECT role, leg_index, cumulative_net_profit FROM analytics_equity"
            " ORDER BY cumulative_net_profit IS NULL, time, ticket, leg_index, role",
        )
        assert equity["role"].tolist() == ["entry", "exit", "entry", "exit"]
        assert equity["cumulative_net_profit"].tolist() == _approx([
            -1.0,
            7.0,
            5.0,
            3.0,
        ])

    def test_reversal_then_close_splits_two_legs(self, tmp_path: Path) -> None:
        """A long reversed into a short and later closed yields two legs."""
        legs = self._legs(
            tmp_path,
            self._rows(
                ("2024-01-01 10:00:00", 0, 0, 1.0, 1.10, 0.0, -1.0, 0.0),
                ("2024-01-02 10:00:00", 1, 2, 2.0, 1.20, 10.0, -2.0, -0.3),
                ("2024-01-03 10:00:00", 0, 1, 1.0, 1.25, -4.0, -0.5, -0.2),
            ),
        )
        assert legs["leg_index"].tolist() == [0, 1]
        assert legs["side"].tolist() == ["buy", "sell"]
        assert legs["volume"].tolist() == _approx([1.0, 1.0])
        assert legs["close_date"].tolist() == ["2024-01-02", "2024-01-03"]
        assert legs["profit"].tolist() == _approx([10.0, -4.0])
        # Commission is split pro rata; the reversal's swap stays on the closed leg.
        assert legs["commission"].tolist() == _approx([-2.0, -1.5])
        assert legs["swap"].tolist() == _approx([-0.3, -0.2])
        assert legs["net_profit"].tolist() == _approx([7.7, -5.7])
        assert legs["reversal_count"].tolist() == [1, 1]
        assert legs["deals_count"].tolist() == [2, 2]

    def test_open_leg_after_reversal_is_excluded(self, tmp_path: Path) -> None:
        """The reopened leg is not a trade until it closes."""
        legs = self._legs(
            tmp_path,
            self._rows(
                ("2024-01-01 10:00:00", 0, 0, 1.0, 1.10, 0.0, -1.0, 0.0),
                ("2024-01-02 10:00:00", 1, 2, 2.0, 1.20, 10.0, -2.0, -0.3),
            ),
        )
        assert legs["leg_index"].tolist() == [0]
        assert legs["net_profit"].tolist() == _approx([10.0 - 2.0 / 2 - 1.0 - 0.3])

    def test_reversal_without_visible_prior_volume_keeps_its_swap(
        self, tmp_path: Path
    ) -> None:
        """A reversal with nothing to close in history does not lose its swap."""
        path = _make_db(
            tmp_path / "trunc.db",
            rows=self._rows(("2024-01-02 10:00:00", 1, 2, 2.0, 1.2, 10.0, -2.0, -0.6)),
        )
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        events = _query(path, "SELECT swap, commission FROM analytics_realized_events")
        assert events["swap"].sum() == _approx(-0.6)
        assert events["commission"].sum() == _approx(-2.0)

    def test_double_reversal_yields_three_legs(self, tmp_path: Path) -> None:
        """Each INOUT deal starts a new leg."""
        legs = self._legs(
            tmp_path,
            self._rows(
                ("2024-01-01 10:00:00", 0, 0, 1.0, 1.0, 0.0, 0.0, 0.0),
                ("2024-01-02 10:00:00", 1, 2, 2.0, 1.1, 5.0, 0.0, 0.0),
                ("2024-01-03 10:00:00", 0, 2, 2.0, 1.0, 7.0, 0.0, 0.0),
                ("2024-01-04 10:00:00", 1, 1, 1.0, 1.2, 9.0, 0.0, 0.0),
            ),
        )
        assert legs["side"].tolist() == ["buy", "sell", "buy"]
        assert legs["profit"].tolist() == _approx([5.0, 7.0, 9.0])

    def test_matches_positions_reconstructed(self, db: Path) -> None:
        """Leg 0 keeps the positions_reconstructed semantics of the position view."""
        with sqlite3.connect(db) as conn:
            columns = get_table_columns(conn, "history_deals")
            assert create_positions_reconstructed_view(conn, columns)
        compared = _query(
            db,
            "SELECT t.position_id, t.reversal_count,"
            " t.open_time = p.open_time AS open_ok,"
            " ABS(t.volume - p.volume_open) < 1e-9 AS volume_ok,"
            " ABS(t.entry_price - p.open_price) < 1e-9 AS entry_ok,"
            " t.close_time = p.close_time AS close_ok,"
            " ABS(t.exit_price - p.close_price) < 1e-9 AS exit_ok,"
            " ABS(t.profit - p.total_profit) < 1e-9 AS profit_ok"
            " FROM analytics_trades t JOIN positions_reconstructed p"
            " ON p.position_id = t.position_id"
            " WHERE t.leg_index = 0 ORDER BY t.position_id",
        )
        assert compared["position_id"].tolist() == [100, 101, 102, 103]
        # Without reversals every field matches; the reversal position (103)
        # keeps the same opening side and profit, while its closing fields use the
        # split INOUT portion instead of the whole deal.
        plain = compared[compared["reversal_count"] == 0]
        assert plain.iloc[:, 2:].to_numpy().tolist() == [[1] * 6] * 3
        reversed_ = compared[compared["reversal_count"] == 1].iloc[0]
        assert (reversed_["open_ok"], reversed_["volume_ok"]) == (1, 1)
        assert (reversed_["entry_ok"], reversed_["profit_ok"]) == (1, 1)


class TestIncompleteHistoryAndMixedMagic:
    """Tests for legs without a visible opening and legs mixing magics."""

    @pytest.mark.parametrize(
        ("rows", "expected_daily_net"),
        [
            pytest.param(
                [
                    (
                        1,
                        50,
                        "EURUSD",
                        "2024-03-01 10:00:00",
                        1,
                        1,
                        1.0,
                        1.2,
                        30.0,
                        -1.0,
                        0.0,
                        0.0,
                        7,
                    )
                ],
                29.0,
                id="close-only",
            ),
            pytest.param(
                [
                    (
                        1,
                        51,
                        "EURUSD",
                        "2024-03-01 10:00:00",
                        1,
                        2,
                        2.0,
                        1.2,
                        10.0,
                        -2.0,
                        -0.6,
                        0.0,
                        7,
                    )
                ],
                7.4,
                id="reversal-without-visible-opening",
            ),
        ],
    )
    def test_leg_without_visible_opening_is_not_a_trade(
        self, tmp_path: Path, rows: list[tuple[object, ...]], expected_daily_net: float
    ) -> None:
        """Cash flows stay in events and daily P/L but no trade is invented."""
        path = _make_db(tmp_path / "close_only.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        assert _query(path, "SELECT * FROM analytics_trades").empty
        assert _query(path, "SELECT * FROM analytics_strategy_stats").empty
        daily = _query(path, "SELECT * FROM analytics_daily_pnl")
        assert daily["magic"].tolist() == [7]
        assert daily["net_profit"].tolist() == _approx([expected_daily_net])

    @pytest.mark.parametrize(
        "kinds",
        [
            # (type, entry, volume): capture starts with a 2-lot long already open
            pytest.param([(1, 1, 0.5), (1, 2, 2.0), (0, 1, 0.5)], id="partial-close"),
            # 1-lot long already open: the visible balance would fabricate a trade
            pytest.param([(1, 1, 0.7), (1, 2, 1.0), (0, 1, 0.7)], id="fabricated"),
            # first visible deal is an out-by, then a later entry
            pytest.param([(0, 3, 0.5), (0, 0, 1.0), (1, 1, 1.0)], id="out-by-first"),
        ],
    )
    def test_position_opened_before_capture_is_not_reconstructed(
        self, tmp_path: Path, kinds: list[tuple[int, int, float]]
    ) -> None:
        """Unknown pre-capture exposure keeps cash flows but yields no trade legs."""
        rows: list[tuple[object, ...]] = [
            (
                ticket,
                70,
                "EURUSD",
                f"2024-04-01 1{ticket}:00:00",
                kind,
                entry,
                volume,
                1.2,
                10.0 * ticket,
                -0.5 * ticket,
                -0.1 * ticket,
                0.0,
                7,
            )
            for ticket, (kind, entry, volume) in enumerate(kinds, start=1)
        ]
        raw_net = sum(10.0 * t - 0.5 * t - 0.1 * t for t in range(1, len(kinds) + 1))
        path = _make_db(tmp_path / "unseen.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        assert _query(path, "SELECT * FROM analytics_trades").empty
        assert _query(path, "SELECT * FROM analytics_strategy_stats").empty
        events = _query(path, "SELECT net_profit FROM analytics_realized_events")
        assert events["net_profit"].sum() == _approx(raw_net)
        daily = _query(path, "SELECT net_profit FROM analytics_daily_pnl")
        assert daily["net_profit"].sum() == _approx(raw_net)
        equity = _query(
            path,
            "SELECT cumulative_net_profit FROM analytics_equity ORDER BY time, ticket",
        )
        assert equity["cumulative_net_profit"].iloc[-1] == _approx(raw_net)

    def test_known_start_partial_close_then_reversal_splits_correctly(
        self, tmp_path: Path
    ) -> None:
        """With the opening visible, the same sequence reconstructs two legs."""
        kinds = [(0, 0, 2.0), (1, 1, 0.5), (1, 2, 2.0), (0, 1, 0.5)]
        rows: list[tuple[object, ...]] = [
            (
                ticket,
                71,
                "EURUSD",
                f"2024-04-01 1{ticket}:00:00",
                kind,
                entry,
                volume,
                1.2,
                0.0,
                0.0,
                0.0,
                0.0,
                7,
            )
            for ticket, (kind, entry, volume) in enumerate(kinds, start=1)
        ]
        path = _make_db(tmp_path / "known.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        legs = _query(path, "SELECT * FROM analytics_trades ORDER BY leg_index")
        assert legs["side"].tolist() == ["buy", "sell"]
        assert legs["volume"].tolist() == _approx([2.0, 0.5])

    def test_position_start_known_flag(self, tmp_path: Path) -> None:
        """deal_portions flags positions whose first visible deal is an entry-in."""
        rows: list[tuple[object, ...]] = [
            (
                1,
                80,
                "EURUSD",
                "2024-05-01 10:00:00",
                0,
                0,
                1.0,
                1.1,
                0.0,
                0.0,
                0.0,
                0.0,
                1,
            ),
            (
                2,
                80,
                "EURUSD",
                "2024-05-01 11:00:00",
                1,
                1,
                1.0,
                1.2,
                1.0,
                0.0,
                0.0,
                0.0,
                1,
            ),
            # same position_id on another symbol starts with a reversal
            (
                3,
                80,
                "GBPUSD",
                "2024-05-01 10:00:00",
                1,
                2,
                1.0,
                1.2,
                1.0,
                0.0,
                0.0,
                0.0,
                1,
            ),
            (
                4,
                81,
                "EURUSD",
                "2024-05-01 12:00:00",
                1,
                1,
                1.0,
                1.2,
                1.0,
                0.0,
                0.0,
                0.0,
                1,
            ),
        ]
        path = _make_db(tmp_path / "flag.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        flags = _query(
            path,
            "SELECT DISTINCT position_id, symbol, position_start_known"
            " FROM deal_portions ORDER BY position_id, symbol",
        )
        assert flags.to_numpy().tolist() == [
            [80, "EURUSD", 1],
            [80, "GBPUSD", 0],
            [81, "EURUSD", 0],
        ]
        trades = _query(path, "SELECT position_id, symbol FROM analytics_trades")
        assert trades.to_numpy().tolist() == [[80, "EURUSD"]]

    def test_mixed_magic_scale_in(self, tmp_path: Path) -> None:
        """Events keep each deal's magic; the trade leg is marked mixed (NULL)."""
        rows: list[tuple[object, ...]] = [
            (
                1,
                60,
                "EURUSD",
                "2024-03-01 10:00:00",
                0,
                0,
                1.0,
                1.1,
                0.0,
                -1.0,
                0.0,
                0.0,
                100,
            ),
            (
                2,
                60,
                "EURUSD",
                "2024-03-01 11:00:00",
                0,
                0,
                1.0,
                1.1,
                0.0,
                -1.0,
                0.0,
                0.0,
                200,
            ),
            (
                3,
                60,
                "EURUSD",
                "2024-03-02 10:00:00",
                1,
                1,
                2.0,
                1.2,
                40.0,
                -2.0,
                0.0,
                0.0,
                100,
            ),
        ]
        path = _make_db(tmp_path / "mixed.db", rows=rows)
        with sqlite3.connect(path) as conn:
            assert create_analytics_views(conn)
        events = _query(path, "SELECT * FROM analytics_realized_events ORDER BY ticket")
        assert events["magic"].tolist() == [100, 200, 100]
        daily = _query(path, "SELECT * FROM analytics_daily_pnl ORDER BY date, magic")
        assert daily[["date", "magic"]].to_numpy().tolist() == [
            ["2024-03-01", 100],
            ["2024-03-01", 200],
            ["2024-03-02", 100],
        ]
        assert daily["net_profit"].tolist() == _approx([-1.0, -1.0, 38.0])
        trade = _query(path, "SELECT * FROM analytics_trades").iloc[0]
        assert pd.isna(trade["magic"])
        assert trade["magic_count"] == 2
        assert trade["net_profit"] == _approx(36.0)
        stats = _query(path, "SELECT * FROM analytics_strategy_stats")
        assert stats["trade_count"].tolist() == [1]
        assert pd.isna(stats["magic"].iloc[0])

    def test_single_magic_leg_keeps_its_magic(self, db: Path) -> None:
        """A leg whose entries share one magic is labeled with it."""
        trades = _query(
            db, "SELECT position_id, magic, magic_count FROM analytics_trades"
        )
        assert trades["magic_count"].tolist() == [1, 1, 1, 1]
        assert trades["magic"].tolist() == [1, 1, 2, 1]


class TestTemporaryViews:
    """Tests for read-only database support."""

    def test_temporary_views_leave_database_unchanged(self, tmp_path: Path) -> None:
        """TEMP views work on a read-only connection."""
        path = _make_db(tmp_path / "ro.db")
        with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as conn:
            assert create_analytics_views(conn, temporary=True)
            assert conn.execute("SELECT COUNT(*) FROM analytics_trades").fetchone() == (
                4,
            )
        assert not {
            r[0]
            for r in sqlite3.connect(path).execute("SELECT name FROM sqlite_master")
        } & {"analytics_trades", "positions_reconstructed"}


class TestPublishDashboard:
    """Tests for publish_dashboard."""

    def test_publishes_parquet_and_manifest(self, tmp_path: Path) -> None:
        """Datasets round-trip through Parquet and are listed in the manifest."""
        path = _make_db(tmp_path / "history.db")
        with sqlite3.connect(path) as conn:
            create_snapshot_tables(conn)
            run_id = start_snapshot_run(conn, 1_700_000_000)
            conn.execute(
                "INSERT INTO account_snapshots (run_id, login, balance, equity)"
                " VALUES (?, 1, 1000.0, 1010.0)",
                (run_id,),
            )
            conn.execute("UPDATE snapshot_runs SET status = 'ok'")
        out = tmp_path / "dist" / "data"
        manifest = publish_dashboard(path, out)
        names = [d["name"] for d in manifest["datasets"]]
        assert names == [
            "trades",
            "daily_pnl",
            "strategy_stats",
            "equity",
            "account_snapshots",
        ]
        trades = _dataset(out, manifest, "trades")
        assert sorted(trades["position_id"]) == [100, 101, 102, 103]
        assert _dataset(out, manifest, "account_snapshots")["equity"].tolist() == [
            1010.0
        ]
        written = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert written == manifest
        assert written["schema_version"] == 1
        assert written["generated_at"]
        trades_entry = written["datasets"][0]
        match = _GENERATION_FILE.match(trades_entry["file"])
        assert match is not None
        assert match["name"] == "trades"
        assert trades_entry["rows"] == 4
        assert "net_profit" in trades_entry["columns"]
        generations = {d["file"].split(".")[1] for d in written["datasets"]}
        assert len(generations) == 1
        assert sorted(p.name for p in out.iterdir()) == sorted([
            *_manifest_files(written),
            ".mt5cli-publish-dashboard.lock",
            "manifest.json",
        ])
        assert "analytics_trades" not in {
            r[0]
            for r in sqlite3.connect(path).execute("SELECT name FROM sqlite_master")
        }

    @pytest.mark.parametrize(
        "rows",
        [
            pytest.param([], id="empty-table"),
            pytest.param(
                [
                    (
                        1,
                        1,
                        "EURUSD",
                        "2024-01-01 10:00:00",
                        0,
                        0,
                        1.0,
                        1.1,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        None,
                    ),
                    (
                        2,
                        1,
                        "EURUSD",
                        "2024-01-01 11:00:00",
                        1,
                        1,
                        1.0,
                        1.2,
                        5.0,
                        0.0,
                        0.0,
                        0.0,
                        None,
                    ),
                ],
                id="null-magic",
            ),
        ],
    )
    def test_parquet_schema_is_stable(
        self, tmp_path: Path, rows: list[tuple[object, ...]]
    ) -> None:
        """Typed Parquet columns do not depend on whether rows or NULLs exist."""
        path = _make_db(tmp_path / "history.db", rows=rows)
        out = tmp_path / "out"
        manifest = publish_dashboard(path, out)
        trades = _dataset(out, manifest, "trades")
        stats = _dataset(out, manifest, "strategy_stats")
        assert str(trades["position_id"].dtype) == "Int64"
        assert str(trades["magic"].dtype) == "Int64"
        assert str(trades["net_profit"].dtype) == "float64"
        assert str(trades["symbol"].dtype) in {"string", "str"}
        assert str(stats["trade_count"].dtype) == "Int64"
        assert str(stats["profit_factor"].dtype) == "float64"

    def test_rejects_manifest_dataset_collision(self, tmp_path: Path) -> None:
        """Manifest file names cannot overwrite generated Parquet datasets."""
        path = _make_db(tmp_path / "history.db")
        out = tmp_path / "out"
        with pytest.raises(ValueError, match="collides"):
            publish_dashboard(path, out, manifest_name="trades.parquet")
        assert not out.exists()

    @pytest.mark.parametrize(
        "manifest_name",
        [
            "../manifest.json",
            "sub/manifest.json",
            "",
            ".",
            "..",
            "manifest.json/",
            "a\\b.json",
            "C:evil.json",
            "ABSOLUTE",
        ],
    )
    def test_rejects_non_basename_manifest_name(
        self, tmp_path: Path, manifest_name: str
    ) -> None:
        """Manifest names with path components are rejected before any I/O."""
        path = _make_db(tmp_path / "history.db")
        out = tmp_path / "out"
        if manifest_name == "ABSOLUTE":
            manifest_name = str(tmp_path / "evil.json")
        with pytest.raises(ValueError, match="file name without path components"):
            publish_dashboard(path, out, manifest_name=manifest_name)
        assert not out.exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["history.db"]

    def test_skips_missing_sources(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Datasets without source tables are skipped with warnings."""
        path = _make_db(tmp_path / "history.db")
        manifest = publish_dashboard(path, tmp_path / "out", manifest_name="m.json")
        assert [d["name"] for d in manifest["datasets"]] == [
            "trades",
            "daily_pnl",
            "strategy_stats",
            "equity",
        ]
        assert (tmp_path / "out" / "m.json").exists()
        assert "Skipping account_snapshots" in caplog.text

    def test_snapshot_only_database(self, tmp_path: Path) -> None:
        """Trade datasets are skipped when history_deals is absent."""
        path = tmp_path / "snap.db"
        with sqlite3.connect(path) as conn:
            create_snapshot_tables(conn)
        manifest = publish_dashboard(path, tmp_path / "out")
        assert [d["name"] for d in manifest["datasets"]] == ["account_snapshots"]
        assert manifest["datasets"][0]["rows"] == 0

    def test_raises_when_nothing_to_publish(self, tmp_path: Path) -> None:
        """An empty database raises instead of writing an empty manifest."""
        path = tmp_path / "empty.db"
        sqlite3.connect(path).close()
        with pytest.raises(ValueError, match="No analytics datasets"):
            publish_dashboard(path, tmp_path / "out")
        assert not (tmp_path / "out").exists()

    def test_missing_source_raises(self, tmp_path: Path) -> None:
        """A missing database is rejected without creating it."""
        with pytest.raises(ValueError, match="not found"):
            publish_dashboard(tmp_path / "nope.db", tmp_path / "out")
        assert not (tmp_path / "nope.db").exists()

    @pytest.mark.parametrize(
        "manifest_name",
        [
            "trades.20240101T000000Z-0123abcd.parquet",
            "account_snapshots.parquet",
            ".mt5cli-publish-dashboard.lock",
            ".mt5cli-pending-retirements.json",
        ],
    )
    def test_rejects_generation_and_absent_dataset_names(
        self, tmp_path: Path, manifest_name: str
    ) -> None:
        """Any dataset-like or lock file name is rejected as a manifest name."""
        path = _make_db(tmp_path / "history.db")
        with pytest.raises(ValueError, match="collides"):
            publish_dashboard(path, tmp_path / "out", manifest_name=manifest_name)


class TestPublishDashboardSourceSafety:
    """The source database is never replaced by dashboard output (#246)."""

    @staticmethod
    def _source(tmp_path: Path) -> tuple[Path, bytes]:
        path = _make_db(tmp_path / "history.db")
        return path, path.read_bytes()

    def test_rejects_manifest_named_like_source(self, tmp_path: Path) -> None:
        """A manifest written over the source database is rejected."""
        path, original = self._source(tmp_path)
        with pytest.raises(ValueError, match="overwrite the source"):
            publish_dashboard(path, tmp_path, manifest_name="history.db")
        assert path.read_bytes() == original

    def test_rejects_relative_alias_of_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Relative paths that resolve to the source are rejected."""
        path, original = self._source(tmp_path)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="overwrite the source"):
            publish_dashboard(
                "history.db", Path("sub") / "..", manifest_name="history.db"
            )
        assert path.read_bytes() == original

    def test_rejects_symlinked_output_dir(self, tmp_path: Path) -> None:
        """An output directory symlinked to the source directory is rejected."""
        path, original = self._source(tmp_path)
        link = tmp_path / "link"
        link.symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(ValueError, match="overwrite the source"):
            publish_dashboard(path, link, manifest_name="history.db")
        assert path.read_bytes() == original

    def test_rejects_hard_link_to_source(self, tmp_path: Path) -> None:
        """A destination hard-linked to the source is rejected."""
        path, original = self._source(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        (out / "m.json").hardlink_to(path)
        with pytest.raises(ValueError, match="overwrite the source"):
            publish_dashboard(path, out, manifest_name="m.json")
        assert path.read_bytes() == original

    def test_rejects_dataset_destination_aliasing_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A generated dataset path that resolves to the source is rejected."""
        out = tmp_path / "out"
        out.mkdir()
        path = _make_db(out / "trades.20240101T000000Z-0123abcd.parquet")
        original = path.read_bytes()

        def fixed_token(_nbytes: int) -> str:
            return "0123abcd"

        class _FrozenDatetime:
            @staticmethod
            def now(_tz: object) -> datetime:
                return datetime(2024, 1, 1, tzinfo=UTC)

        monkeypatch.setattr(analytics_module.secrets, "token_hex", fixed_token)

        monkeypatch.setattr(analytics_module, "datetime", _FrozenDatetime)
        with pytest.raises(ValueError, match="overwrite the source"):
            publish_dashboard(path, out)
        assert path.read_bytes() == original
        assert sorted(p.name for p in out.iterdir()) == [path.name]

    def test_never_prunes_source_named_like_generation(self, tmp_path: Path) -> None:
        """A source database named like a generation file survives pruning."""
        out = tmp_path / "out"
        out.mkdir()
        path = _make_db(out / "trades.20240101T000000Z-0123abcd.parquet")
        original = path.read_bytes()
        publish_dashboard(path, out)
        publish_dashboard(path, out)
        assert path.read_bytes() == original


class TestPublishDashboardConsistency:
    """Publication reads one snapshot and switches generations atomically."""

    def test_large_magic_survives_null_magic_rows(self, tmp_path: Path) -> None:
        """Integers above 2**53 stay exact when the column has NULLs (#248)."""
        large = 9_007_199_254_740_993
        path = _make_db(
            tmp_path / "history.db",
            rows=[
                (
                    1,
                    1,
                    "EURUSD",
                    "2024-01-01 10:00:00",
                    0,
                    0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    large,
                ),
                (
                    2,
                    1,
                    "EURUSD",
                    "2024-01-01 11:00:00",
                    1,
                    1,
                    1.0,
                    1.1,
                    5.0,
                    0.0,
                    0.0,
                    0.0,
                    large,
                ),
                (
                    3,
                    2,
                    "EURUSD",
                    "2024-01-02 10:00:00",
                    0,
                    0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    7,
                ),
                (
                    4,
                    2,
                    "EURUSD",
                    "2024-01-02 10:30:00",
                    0,
                    0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    8,
                ),
                (
                    5,
                    2,
                    "EURUSD",
                    "2024-01-02 11:00:00",
                    1,
                    1,
                    2.0,
                    1.1,
                    5.0,
                    0.0,
                    0.0,
                    0.0,
                    7,
                ),
            ],
        )
        out = tmp_path / "out"
        manifest = publish_dashboard(path, out)
        trades = _dataset(out, manifest, "trades").sort_values("position_id")
        magics = trades["magic"].tolist()
        assert magics[0] == large
        assert magics[1] is pd.NA
        stats = _dataset(out, manifest, "strategy_stats")
        assert large in stats["magic"].dropna().tolist()

    def test_datasets_come_from_one_snapshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A commit between dataset reads does not split the publication (#250)."""
        path = tmp_path / "history.db"
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
        _make_db(
            path,
            rows=[
                (
                    1,
                    1,
                    "EURUSD",
                    "2024-01-01 10:00:00",
                    0,
                    0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1,
                ),
                (
                    2,
                    1,
                    "EURUSD",
                    "2024-01-01 11:00:00",
                    1,
                    1,
                    1.0,
                    1.1,
                    10.0,
                    0.0,
                    0.0,
                    0.0,
                    1,
                ),
            ],
        )
        original: Callable[[sqlite3.Connection, str], pd.DataFrame] = (
            analytics_module._read_sql_frame  # pyright: ignore[reportPrivateUsage]
        )
        writes: list[bool] = []

        def read_then_write(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
            frame = original(conn, sql)
            if not writes:
                assert conn.in_transaction
                with closing(sqlite3.connect(path)) as writer, writer:
                    writer.execute(
                        "UPDATE history_deals SET profit = 25 WHERE ticket = 2"
                    )
                writes.append(True)
            return frame

        monkeypatch.setattr(analytics_module, "_read_sql_frame", read_then_write)
        out = tmp_path / "out"
        manifest = publish_dashboard(path, out)
        assert writes == [True]
        totals = {
            name: float(_dataset(out, manifest, name)["net_profit"].sum())
            for name in ("trades", "daily_pnl", "strategy_stats")
        }
        assert totals == {"trades": 10.0, "daily_pnl": 10.0, "strategy_stats": 10.0}
        with closing(sqlite3.connect(path)) as conn:
            assert conn.execute(
                "SELECT profit FROM history_deals WHERE ticket = 2"
            ).fetchone() == (25.0,)

    @staticmethod
    def _two_trade_db(tmp_path: Path) -> Path:
        return _make_db(
            tmp_path / "history.db",
            rows=[
                (
                    1,
                    1,
                    "EURUSD",
                    "2024-01-01 10:00:00",
                    0,
                    0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1,
                ),
                (
                    2,
                    1,
                    "EURUSD",
                    "2024-01-01 11:00:00",
                    1,
                    1,
                    1.0,
                    1.1,
                    25.0,
                    0.0,
                    0.0,
                    0.0,
                    1,
                ),
            ],
        )

    def test_failed_refresh_keeps_previous_publication(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failure after one file moved in keeps the old manifest whole (#251)."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        first = publish_dashboard(path, out)
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.executemany(
                f"INSERT INTO history_deals VALUES ({', '.join('?' * 13)})",  # ruff: ignore[hardcoded-sql-expression]
                [
                    (
                        3,
                        2,
                        "EURUSD",
                        "2024-01-02 10:00:00",
                        0,
                        0,
                        1.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        4,
                        2,
                        "EURUSD",
                        "2024-01-02 11:00:00",
                        1,
                        1,
                        1.0,
                        1.1,
                        10.0,
                        0.0,
                        0.0,
                        0.0,
                        1,
                    ),
                ],
            )
        real_replace = Path.replace

        def failing_replace(self: Path, target: str | Path) -> Path:
            if Path(target).name.startswith("daily_pnl."):
                raise PermissionError(target)
            return real_replace(self, target)

        monkeypatch.setattr(Path, "replace", failing_replace)
        with pytest.raises(PermissionError):
            publish_dashboard(path, out)
        monkeypatch.undo()

        assert {p.name: p.read_bytes() for p in out.iterdir()} == before
        assert len(_dataset(out, first, "trades")) == 1
        assert _dataset(out, first, "daily_pnl")["net_profit"].sum() == _approx(25.0)

    def test_keeps_previous_generation_and_prunes_older(self, tmp_path: Path) -> None:
        """Readers of the previous manifest keep their files; older ones go."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        (out / "notes").mkdir(parents=True)
        (out / "equity.20000101T000000Z-ffffffff.parquet").mkdir()
        first = publish_dashboard(path, out)
        second = publish_dashboard(path, out)
        assert _manifest_files(first) <= {p.name for p in out.iterdir()}
        third = publish_dashboard(path, out)
        names = {p.name for p in out.iterdir()}
        assert not _manifest_files(first) & names
        assert _manifest_files(second) | _manifest_files(third) <= names
        assert {"notes", "manifest.json"} <= names
        assert (out / "equity.20000101T000000Z-ffffffff.parquet").is_dir()

    def test_legacy_fixed_name_files_retire_after_switch(self, tmp_path: Path) -> None:
        """Fixed-name files an older manifest listed go once it is replaced."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        legacy = ["trades.parquet", "daily_pnl.parquet"]
        for name in legacy:
            (out / name).write_bytes(b"legacy")
        (out / "manifest.json").write_text(
            json.dumps({
                "schema_version": 1,
                "datasets": [
                    {"name": name.split(".")[0], "file": name} for name in legacy
                ],
            }),
            encoding="utf-8",
        )
        (out / "equity.parquet").write_bytes(b"unlisted")
        manifest = publish_dashboard(path, out)
        names = {p.name for p in out.iterdir()}
        assert not set(legacy) & names
        assert (out / "equity.parquet").read_bytes() == b"unlisted"
        assert _manifest_files(manifest) <= names

    def _legacy_manifest_dir(self, tmp_path: Path) -> tuple[Path, Path]:
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        (out / "trades.parquet").write_bytes(b"legacy")
        (out / "manifest.json").write_text(
            json.dumps({
                "schema_version": 1,
                "datasets": [{"name": "trades", "file": "trades.parquet"}],
            }),
            encoding="utf-8",
        )
        (out / "equity.parquet").write_bytes(b"unlisted")
        return path, out

    def test_failed_legacy_retirement_is_retried_on_next_publication(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed legacy unlink is retried until the file is gone."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        publish_dashboard(path, out)
        assert stale.exists()
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_replaced_legacy_file_is_not_retired(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A replacement export at a pending retirement name is kept."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        publish_dashboard(path, out)
        monkeypatch.undo()
        stale.write_bytes(b"replacement export with different contents")

        publish_dashboard(path, out)
        assert stale.read_bytes() == b"replacement export with different contents"
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_pending_retirement_for_missing_file_is_dropped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pending record whose file vanished is cleared, not retried."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        publish_dashboard(path, out)
        monkeypatch.undo()
        stale.unlink()

        publish_dashboard(path, out)
        assert not (out / ".mt5cli-pending-retirements.json").exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_pending_retirement_retried_when_manifest_unreadable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pending retirements retry even without a readable previous manifest."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        publish_dashboard(path, out)
        monkeypatch.undo()
        (out / "manifest.json").write_text("not json", encoding="utf-8")

        publish_dashboard(path, out)
        assert not stale.exists()

    @pytest.mark.parametrize(
        "record",
        [
            "not json",
            json.dumps({
                "files": [
                    {
                        "name": "evil.parquet",
                        "device": 0,
                        "inode": 0,
                        "size": 0,
                        "mtime_ns": 0,
                    }
                ]
            }),
        ],
        ids=["invalid-json", "unexpected-name"],
    )
    def test_unreadable_pending_retirements_are_ignored(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        record: str,
    ) -> None:
        """A corrupt pending record never blocks retiring listed legacy files."""
        path, out = self._legacy_manifest_dir(tmp_path)
        (out / ".mt5cli-pending-retirements.json").write_text(record, encoding="utf-8")
        (out / "manifest.json").write_text(
            json.dumps({
                "schema_version": 1,
                "datasets": [
                    {"name": "trades", "file": "trades.parquet"},
                    {"name": "daily_pnl", "file": "daily_pnl.parquet"},
                ],
            }),
            encoding="utf-8",
        )
        publish_dashboard(path, out)
        assert not (out / "trades.parquet").exists()
        assert "Ignoring unreadable pending" in caplog.text

    def test_unwritable_pending_retirements_fail_before_manifest_switch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A record that cannot be stored fails before the manifest changes."""
        path, out = self._legacy_manifest_dir(tmp_path)
        staged = out / ".mt5cli-pending-retirements.json.tmp"
        staged.mkdir()
        stale = out / "trades.parquet"
        manifest_before = (out / "manifest.json").read_bytes()
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        with pytest.raises(OSError, match="pending-retirements"):
            publish_dashboard(path, out)
        assert stale.exists()
        assert (out / "manifest.json").read_bytes() == manifest_before
        assert "Could not record pending" in caplog.text
        assert staged.is_dir()
        monkeypatch.undo()
        staged.rmdir()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def _record_failed_retirement(
        self,
        path: Path,
        out: Path,
        stale: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> Path:
        """Publish once with the stale unlink failing; return the record path."""
        record = out / ".mt5cli-pending-retirements.json"
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        publish_dashboard(path, out)
        monkeypatch.undo()
        assert stale.exists()
        assert record.exists()
        return record

    def test_pending_retirement_survives_transient_record_read_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A one-off read error on the record is retried and still retires."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = self._record_failed_retirement(path, out, stale, monkeypatch)
        real_read_text = Path.read_text
        failures = [1]

        def failing_read_text(
            self: Path, *args: str | None, **kwargs: str | None
        ) -> str:
            if self.name == record.name and failures[0] > 0:
                failures[0] -= 1
                raise PermissionError(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", failing_read_text)
        publish_dashboard(path, out)
        assert not stale.exists()
        assert not record.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_pending_retirement_preserved_when_record_stays_unreadable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A record unreadable all refresh long fails before the switch."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = self._record_failed_retirement(path, out, stale, monkeypatch)
        recorded = record.read_bytes()
        manifest_before = (out / "manifest.json").read_bytes()
        real_read_text = Path.read_text

        def failing_read_text(
            self: Path, *args: str | None, **kwargs: str | None
        ) -> str:
            if self.name == record.name:
                raise PermissionError(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", failing_read_text)
        with pytest.raises(OSError, match="pending dashboard retirements"):
            publish_dashboard(path, out)
        assert stale.exists()
        assert record.read_bytes() == recorded
        assert (out / "manifest.json").read_bytes() == manifest_before
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_pending_retirement_survives_transient_stat_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stat error on the stale file keeps its recorded retirement."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = self._record_failed_retirement(path, out, stale, monkeypatch)
        real_stat = Path.stat

        def failing_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if self == stale:
                raise PermissionError(self)
            return real_stat(self, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(Path, "stat", failing_stat)
        publish_dashboard(path, out)
        monkeypatch.undo()
        assert stale.exists()
        assert record.exists()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert not record.exists()

    def test_manifest_read_error_fails_before_manifest_switch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A persistent manifest read error stops before replacing it."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = self._record_failed_retirement(path, out, stale, monkeypatch)
        manifest_before = (out / "manifest.json").read_bytes()
        real_read_text = Path.read_text

        def failing_read_text(
            self: Path, *args: str | None, **kwargs: str | None
        ) -> str:
            if self.name == "manifest.json":
                raise PermissionError(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", failing_read_text)
        with pytest.raises(OSError, match="previous dashboard manifest"):
            publish_dashboard(path, out)
        assert stale.exists()
        assert record.exists()
        assert (out / "manifest.json").read_bytes() == manifest_before
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_transient_manifest_read_failure_on_first_upgrade_retires_legacy(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed first manifest read strands no legacy file after recovery.

        Regression: with a legacy manifest and no pending record yet, a
        transient manifest read error used to replace the only record
        linking ``trades.parquet`` to the dashboard, so no later refresh
        could retire it.
        """
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        assert not (out / ".mt5cli-pending-retirements.json").exists()
        manifest_before = (out / "manifest.json").read_bytes()
        real_read_text = Path.read_text

        def failing_read_text(
            self: Path, *args: str | None, **kwargs: str | None
        ) -> str:
            if self.name == "manifest.json":
                raise PermissionError(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", failing_read_text)
        with pytest.raises(OSError, match="previous dashboard manifest"):
            publish_dashboard(path, out)
        assert stale.exists()
        assert (out / "manifest.json").read_bytes() == manifest_before
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_transient_manifest_read_error_is_retried(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A one-off manifest read error recovers on the in-lock retry."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        real_read_text = Path.read_text
        failures = [1]

        def failing_read_text(
            self: Path, *args: str | None, **kwargs: str | None
        ) -> str:
            if self.name == "manifest.json" and failures[0] > 0:
                failures[0] -= 1
                raise PermissionError(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", failing_read_text)
        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_legacy_retirement_recorded_after_transient_stat_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A legacy file unstatable once is retried and retired the same round."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = out / ".mt5cli-pending-retirements.json"
        real_stat = Path.stat
        failures = [1]

        def failing_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if self == stale and failures[0] > 0:
                failures[0] -= 1
                raise PermissionError(self)
            return real_stat(self, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(Path, "stat", failing_stat)
        publish_dashboard(path, out)
        assert not stale.exists()
        assert not record.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_legacy_retirement_stat_failure_fails_before_manifest_switch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A legacy file that stays unstatable fails with the manifest intact."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        manifest_before = (out / "manifest.json").read_bytes()
        real_stat = Path.stat

        def failing_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if self == stale:
                raise PermissionError(self)
            return real_stat(self, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(Path, "stat", failing_stat)
        with pytest.raises(OSError, match="Could not stat legacy"):
            publish_dashboard(path, out)
        assert stale.read_bytes() == b"legacy"
        assert (out / "manifest.json").read_bytes() == manifest_before
        assert not (out / ".mt5cli-pending-retirements.json").exists()
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_pending_retirement_dropped_when_file_replaced_after_prune(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A file replaced after its failed unlink is not recorded as pending."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = out / ".mt5cli-pending-retirements.json"
        real_unlink = Path.unlink

        def replacing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                self.write_bytes(b"replacement with different size")
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", replacing_unlink)
        publish_dashboard(path, out)
        assert stale.read_bytes() == b"replacement with different size"
        assert not record.exists()
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert stale.read_bytes() == b"replacement with different size"

    def test_legacy_source_with_transient_stat_failure_is_preserved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A listed source file unstatable once is still never recorded or removed."""
        db = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        source = out / "trades.parquet"
        source.write_bytes(db.read_bytes())
        (out / "manifest.json").write_text(
            json.dumps({
                "schema_version": 1,
                "datasets": [{"name": "trades", "file": "trades.parquet"}],
            }),
            encoding="utf-8",
        )
        real_stat = Path.stat
        failures = [1]

        def failing_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
            if self == source and failures[0] > 0:
                failures[0] -= 1
                raise PermissionError(self)
            return real_stat(self, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(Path, "stat", failing_stat)
        publish_dashboard(source, out)
        assert source.read_bytes() == db.read_bytes()
        assert not (out / ".mt5cli-pending-retirements.json").exists()

    def test_legacy_file_that_is_the_source_is_preserved(self, tmp_path: Path) -> None:
        """A listed fixed-name file that is the source database is kept."""
        db = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        source = out / "trades.parquet"
        source.write_bytes(db.read_bytes())
        (out / "manifest.json").write_text(
            json.dumps({
                "schema_version": 1,
                "datasets": [{"name": "trades", "file": "trades.parquet"}],
            }),
            encoding="utf-8",
        )
        publish_dashboard(source, out)
        assert source.read_bytes() == db.read_bytes()
        assert not (out / ".mt5cli-pending-retirements.json").exists()

    def test_first_publication_keeps_unlisted_fixed_name_files(
        self, tmp_path: Path
    ) -> None:
        """Without a manifest, independently exported fixed names are kept."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        export = out / "account_snapshots.parquet"
        export.write_bytes(b"independent export")
        manifest = publish_dashboard(path, out)
        publish_dashboard(path, out)
        assert "account_snapshots" not in {d["name"] for d in manifest["datasets"]}
        assert export.read_bytes() == b"independent export"

    def test_overlapping_publications_keep_the_newest_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A publication paused after its switch cannot prune a newer one."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        publish_dashboard(path, out)
        real_prune = analytics_module._prune_generations  # pyright: ignore[reportPrivateUsage]
        newer: list[dict[str, Any]] = []
        newer_done = threading.Event()
        paused = threading.Event()

        threads: list[threading.Thread] = []

        def publish_newer() -> None:
            newer.append(publish_dashboard(path, out))
            newer_done.set()

        def pausing_prune(
            out_dir: Path, keep: set[str], retire: set[str], source: Path
        ) -> None:
            if not paused.is_set():
                paused.set()
                thread = threading.Thread(target=publish_newer)
                threads.append(thread)
                thread.start()
                newer_done.wait(timeout=0.5)
            real_prune(out_dir, keep, retire, source)

        monkeypatch.setattr(analytics_module, "_prune_generations", pausing_prune)
        publish_dashboard(path, out)
        for thread in threads:
            thread.join(timeout=10.0)
        assert newer_done.is_set()
        current = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert current == newer[0]
        assert _manifest_files(current) <= {p.name for p in out.iterdir()}

    @pytest.mark.parametrize(
        "previous",
        ["not json", json.dumps({"schema_version": 1})],
        ids=["invalid-json", "missing-datasets"],
    )
    def test_unreadable_previous_manifest_disables_pruning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, previous: str
    ) -> None:
        """Without a readable previous manifest no old file is removed."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        stale = out / "trades.20000101T000000Z-ffffffff.parquet"
        stale.write_bytes(b"old")
        (out / "manifest.json").write_text(previous, encoding="utf-8")
        publish_dashboard(path, out)
        assert stale.exists()
        assert "Not pruning" in caplog.text

    def test_malformed_manifest_entries_are_ignored(self, tmp_path: Path) -> None:
        """Entries without a file name do not keep stale generation files."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        stale = out / "trades.20000101T000000Z-ffffffff.parquet"
        stale.write_bytes(b"old")
        (out / "manifest.json").write_text(
            json.dumps({"datasets": [{"name": "trades"}, "junk"]}),
            encoding="utf-8",
        )
        publish_dashboard(path, out)
        assert not stale.exists()

    def test_prune_failure_is_logged(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A stale file that cannot be removed does not fail publication."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        stale = out / "trades.20000101T000000Z-ffffffff.parquet"
        stale.write_bytes(b"old")
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == stale:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        manifest = publish_dashboard(path, out)
        assert stale.exists()
        assert "Could not remove stale dashboard file" in caplog.text
        assert _manifest_files(manifest) <= {p.name for p in out.iterdir()}

    def test_unlistable_directory_keeps_pending_retirement(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A listing failure prunes nothing but strands no legacy file."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = out / ".mt5cli-pending-retirements.json"
        real_iterdir = Path.iterdir

        def failing_iterdir(self: Path) -> Iterator[Path]:
            if self == out:
                raise PermissionError(self)
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", failing_iterdir)
        publish_dashboard(path, out)
        assert stale.exists()
        assert record.exists()
        assert "Could not list dashboard directory" in caplog.text
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert not record.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_manifest_vanishing_on_retry_is_treated_as_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A manifest gone on the retry is a missing manifest, not an error."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        real_read_text = Path.read_text
        calls = [0]

        def flaky_read_text(self: Path, *args: str | None, **kwargs: str | None) -> str:
            if self.name == "manifest.json":
                calls[0] += 1
                if calls[0] == 1:
                    raise PermissionError(self)
                raise FileNotFoundError(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", flaky_read_text)
        publish_dashboard(path, out)
        assert stale.exists()

    def test_pending_record_vanishing_on_retry_is_treated_as_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pending record gone on the retry is an absent record."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = self._record_failed_retirement(path, out, stale, monkeypatch)
        real_read_text = Path.read_text
        calls = [0]

        def flaky_read_text(self: Path, *args: str | None, **kwargs: str | None) -> str:
            if self.name == record.name:
                calls[0] += 1
                if calls[0] == 1:
                    raise PermissionError(self)
                raise FileNotFoundError(self)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", flaky_read_text)
        publish_dashboard(path, out)
        assert stale.exists()

    def test_pending_record_clear_failure_is_logged(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An empty record that cannot be cleared does not fail publication."""
        path, out = self._legacy_manifest_dir(tmp_path)
        (out / "trades.parquet").unlink()
        record = out / ".mt5cli-pending-retirements.json"
        real_unlink = Path.unlink

        def failing_unlink(self: Path, *, missing_ok: bool = False) -> None:
            if self == record:
                raise PermissionError(self)
            real_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", failing_unlink)
        publish_dashboard(path, out)
        assert "Could not clear pending" in caplog.text
        assert (out / "manifest.json").exists()

    def test_pending_retirement_for_source_file_is_skipped(
        self, tmp_path: Path
    ) -> None:
        """A pending retirement naming the source database is never applied."""
        db = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        source = out / "trades.parquet"
        source.write_bytes(db.read_bytes())
        (out / "manifest.json").write_text(
            json.dumps({
                "schema_version": 1,
                "datasets": [{"name": "trades", "file": "trades.parquet"}],
            }),
            encoding="utf-8",
        )
        stat = source.stat()
        (out / ".mt5cli-pending-retirements.json").write_text(
            json.dumps({
                "files": [
                    {
                        "name": "trades.parquet",
                        "device": stat.st_dev,
                        "inode": stat.st_ino,
                        "size": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                    }
                ]
            }),
            encoding="utf-8",
        )
        publish_dashboard(source, out)
        assert source.read_bytes() == db.read_bytes()

    def test_pending_retirement_kept_when_source_check_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An untellable source check keeps a pending retirement, unapplied."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = self._record_failed_retirement(path, out, stale, monkeypatch)
        real_samefile = Path.samefile

        def failing_samefile(self: Path, other: Path, /) -> bool:
            if stale in {self, other}:
                raise PermissionError(self)
            return real_samefile(self, other)

        monkeypatch.setattr(Path, "samefile", failing_samefile)
        publish_dashboard(path, out)
        assert stale.exists()
        assert record.exists()
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()

    def test_legacy_file_stat_seen_at_record_time_is_recorded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A legacy file statable only at record time still gets recorded."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = out / ".mt5cli-pending-retirements.json"
        real_stat_identity = analytics_module._stat_identity_with_retry  # pyright: ignore[reportPrivateUsage]
        calls = [0]

        def missing_then_real(
            path: Path,
        ) -> tuple[tuple[int, int, int, int] | None, bool]:
            if path == stale:
                calls[0] += 1
                if calls[0] == 1:
                    return None, False
            return real_stat_identity(path)

        monkeypatch.setattr(
            analytics_module, "_stat_identity_with_retry", missing_then_real
        )
        publish_dashboard(path, out)
        assert stale.exists()
        assert record.exists()
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not stale.exists()
        assert (out / "equity.parquet").read_bytes() == b"unlisted"

    def test_legacy_file_unstatable_after_source_check_fails_publication(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stat failure after a definite source check fails pre-switch."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        manifest_before = (out / "manifest.json").read_bytes()
        real_stat_identity = analytics_module._stat_identity_with_retry  # pyright: ignore[reportPrivateUsage]

        def unknown_for_stale(
            path: Path,
        ) -> tuple[tuple[int, int, int, int] | None, bool]:
            if path == stale:
                return None, True
            return real_stat_identity(path)

        monkeypatch.setattr(
            analytics_module, "_stat_identity_with_retry", unknown_for_stale
        )
        with pytest.raises(OSError, match="Could not stat legacy"):
            publish_dashboard(path, out)
        assert stale.exists()
        assert (out / "manifest.json").read_bytes() == manifest_before

    def test_legacy_file_unstatable_at_record_time_is_logged(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A legacy file vanishing from stat at record time logs the gap."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        real_stat_identity = analytics_module._stat_identity_with_retry  # pyright: ignore[reportPrivateUsage]
        calls = [0]

        def missing_then_unknown(
            path: Path,
        ) -> tuple[tuple[int, int, int, int] | None, bool]:
            if path == stale:
                calls[0] += 1
                if calls[0] == 1:
                    return None, False
                if calls[0] == 2:
                    return None, True
            return real_stat_identity(path)

        monkeypatch.setattr(
            analytics_module, "_stat_identity_with_retry", missing_then_unknown
        )
        publish_dashboard(path, out)
        assert stale.exists()
        assert "re-derived next publication" in caplog.text

    def test_post_switch_record_failure_keeps_pre_switch_record(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A failed post-prune record store keeps the pre-switch record."""
        path, out = self._legacy_manifest_dir(tmp_path)
        stale = out / "trades.parquet"
        record = out / ".mt5cli-pending-retirements.json"
        real_write = analytics_module._write_pending_retirements  # pyright: ignore[reportPrivateUsage]
        calls = [0]

        def fail_second_write(
            out_dir: Path, pending: dict[str, tuple[int, int, int, int]]
        ) -> None:
            calls[0] += 1
            if calls[0] == 2:
                raise PermissionError(record)
            real_write(out_dir, pending)

        monkeypatch.setattr(
            analytics_module, "_write_pending_retirements", fail_second_write
        )
        publish_dashboard(path, out)
        assert not stale.exists()
        assert record.exists()
        assert "recorded before the manifest switch" in caplog.text
        monkeypatch.undo()

        publish_dashboard(path, out)
        assert not record.exists()

    def test_unlistable_directory_with_malformed_manifest_is_logged(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A listing failure with a malformed manifest prunes nothing."""
        path = self._two_trade_db(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        stale = out / "trades.20000101T000000Z-ffffffff.parquet"
        stale.write_bytes(b"old")
        (out / "manifest.json").write_text("not json", encoding="utf-8")
        real_iterdir = Path.iterdir

        def failing_iterdir(self: Path) -> Iterator[Path]:
            if self == out:
                raise PermissionError(self)
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", failing_iterdir)
        publish_dashboard(path, out)
        assert stale.exists()
        assert "Could not list dashboard directory" in caplog.text
        assert "Not pruning" in caplog.text
