"""Canonical trading analytics views and static-dashboard Parquet publication."""

from __future__ import annotations

import json
import logging
import re
import secrets
import sys
import tempfile
import time
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from .history import (
    VOLUME_EPSILON,
    create_deal_portions_view,
    get_table_columns,
    open_existing_sqlite_database,
    quote_sqlite_identifier,
)
from .utils import export_dataframe

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Generator
    from typing import BinaryIO

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"

# Fixed-type columns are cast so Parquet types do not depend on the data. Time
# columns stay as stored because they are epoch numbers or naive text.
_INT_COLUMNS = frozenset({
    "position_id",
    "ticket",
    "leg_index",
    "magic_count",
    "event_count",
    "magic",
    "reversal_count",
    "deals_count",
    "holding_seconds",
    "trade_count",
    "wins",
    "losses",
    "run_id",
    "login",
    "leverage",
})
_FLOAT_COLUMNS = frozenset({
    "volume",
    "entry_price",
    "exit_price",
    "profit",
    "commission",
    "swap",
    "fee",
    "net_profit",
    "win_rate",
    "avg_trade",
    "gross_profit",
    "gross_loss",
    "profit_factor",
    "cumulative_net_profit",
    "avg_holding_seconds",
    "balance",
    "equity",
    "margin",
    "margin_free",
    "margin_level",
})
_STRING_COLUMNS = frozenset({
    "symbol",
    "side",
    "role",
    "date",
    "close_date",
    "currency",
})
_VIEW_DATASETS: tuple[tuple[str, str], ...] = (
    ("trades", "analytics_trades"),
    ("daily_pnl", "analytics_daily_pnl"),
    ("strategy_stats", "analytics_strategy_stats"),
    ("equity", "analytics_equity"),
)
_DATASET_NAMES: tuple[str, ...] = (
    *(dataset for dataset, _ in _VIEW_DATASETS),
    "account_snapshots",
)
# Each publication writes its datasets under a fresh generation id and switches
# the manifest last, so a manifest never points at files of another publication.
_GENERATION_FILE_RE = re.compile(
    rf"^(?:{'|'.join(_DATASET_NAMES)})\.\d{{8}}T\d{{6}}Z-[0-9a-f]{{8}}\.parquet$",
)
# Fixed dataset file names written by releases before generation-specific files.
_LEGACY_FILE_NAMES = frozenset(f"{dataset}.parquet" for dataset in _DATASET_NAMES)
# Lock file serializing publications into one output directory.
_PUBLISH_LOCK_NAME = ".mt5cli-publish-dashboard.lock"
# Fixed-name files whose removal failed are recorded here and retried on the
# next publication, so one failed deletion cannot strand stale data forever.
_PENDING_RETIREMENTS_NAME = ".mt5cli-pending-retirements.json"
# Device, inode, size and modification time identifying one exact file.
_FileIdentity = tuple[int, int, int, int]
# Internal files that a manifest name or dataset output may never replace.
_INTERNAL_FILE_NAMES = frozenset({_PUBLISH_LOCK_NAME, _PENDING_RETIREMENTS_NAME})
_LOCK_RETRY_SECONDS = 0.05
_ACCOUNT_SNAPSHOTS_SQL = (
    'SELECT r."observed_at" AS "time", s.*'
    ' FROM "account_snapshots" s JOIN "snapshot_runs" r ON s."run_id" = r."run_id"'
    ' WHERE r."status" = \'ok\' ORDER BY r."observed_at"'
)


def _create_view(
    conn: sqlite3.Connection,
    name: str,
    select_sql: str,
    *,
    temporary: bool,
) -> None:
    name = quote_sqlite_identifier(name)
    # SQLite cannot bind identifiers or view bodies. The SELECT is built only
    # from module-owned SQL templates; the view name is escaped above.
    # nosemgrep: formatted-sql-query, sqlalchemy-execute-raw-query
    conn.execute(f"DROP VIEW IF EXISTS {'temp.' if temporary else ''}{name}")
    # nosemgrep: formatted-sql-query, sqlalchemy-execute-raw-query
    conn.execute(f"CREATE {'TEMP ' if temporary else ''}VIEW {name} AS {select_sql}")


_CLOSE_DATE_SQL = (
    "CASE WHEN typeof({col}) IN ('integer', 'real')"
    " THEN date({col}, 'unixepoch') ELSE date({col}) END"
)
_TRADES_SQL = (
    "SELECT position_id, symbol, leg_index, magic, magic_count, side, open_time,"  # ruff: ignore[hardcoded-sql-expression]
    " close_time,"
    f" {_CLOSE_DATE_SQL.format(col='close_time')} AS close_date,"
    " CASE"
    " WHEN typeof(open_time) IN ('integer', 'real')"
    " AND typeof(close_time) IN ('integer', 'real')"
    " THEN close_time - open_time"
    " WHEN typeof(open_time) = 'text' AND typeof(close_time) = 'text'"
    " THEN CAST(ROUND((julianday(close_time) - julianday(open_time))"
    " * 86400) AS INTEGER)"
    " END AS holding_seconds,"
    " volume, entry_price, exit_price, reversal_count, deals_count,"
    " profit, commission, swap, fee,"
    " profit + commission + swap + fee AS net_profit"
    " FROM (SELECT position_id, symbol, leg AS leg_index,"
    # A leg has a magic only when all its entry deals share one; mixed legs are NULL.
    " CASE WHEN MIN(CASE WHEN role = 'entry' THEN magic END)"
    " IS MAX(CASE WHEN role = 'entry' THEN magic END)"
    " THEN MIN(CASE WHEN role = 'entry' THEN magic END) END AS magic,"
    " COUNT(DISTINCT CASE WHEN role = 'entry' THEN magic END) AS magic_count,"
    " CASE MIN(CASE WHEN role = 'entry' THEN type END)"
    " WHEN 0 THEN 'buy' WHEN 1 THEN 'sell' END AS side,"
    " MIN(CASE WHEN role = 'entry' THEN time END) AS open_time,"
    " MAX(CASE WHEN role = 'exit' THEN time END) AS close_time,"
    " SUM(CASE WHEN role = 'entry' THEN volume ELSE 0 END) AS volume,"
    " SUM(CASE WHEN role = 'entry' THEN price * volume END)"
    " / NULLIF(SUM(CASE WHEN role = 'entry' THEN volume ELSE 0 END), 0)"
    " AS entry_price,"
    " SUM(CASE WHEN role = 'exit' THEN price * volume END)"
    " / NULLIF(SUM(CASE WHEN role = 'exit' THEN volume ELSE 0 END), 0)"
    " AS exit_price,"
    " SUM(entry = 2) AS reversal_count, COUNT(DISTINCT ticket) AS deals_count,"
    " SUM(profit) AS profit, SUM(commission) AS commission,"
    " SUM(swap) AS swap, SUM(fee) AS fee"
    # Positions whose first visible deal is not an entry-in opened before the
    # captured history, so their reversal split and legs are not reconstructable.
    " FROM deal_portions WHERE position_start_known = 1"
    " GROUP BY position_id, symbol, leg"
    # A trade needs a visible opening volume and a closing volume covering it.
    " HAVING SUM(CASE WHEN role = 'entry' THEN volume ELSE 0 END)"
    f" > {VOLUME_EPSILON}"
    " AND SUM(CASE WHEN role = 'exit' THEN volume ELSE 0 END)"
    f" >= SUM(CASE WHEN role = 'entry' THEN volume ELSE 0 END) - {VOLUME_EPSILON})"
)
# Cash basis: every deal portion lands at its own timestamp with its own deal's
# magic, including portions of legs that are still open or whose opening is not in
# the captured history (trades/strategy stats keep completed legs only).
_REALIZED_EVENTS_SQL = (
    "SELECT time,"  # ruff: ignore[hardcoded-sql-expression]
    f" {_CLOSE_DATE_SQL.format(col='time')} AS date,"
    " ticket, position_id, symbol, magic, leg AS leg_index, role,"
    " profit, commission, swap, fee,"
    " profit + commission + swap + fee AS net_profit"
    " FROM deal_portions"
)

_METRICS_SQL = (
    "COUNT(*) AS trade_count,"
    " SUM(CASE WHEN net_profit > 0 THEN 1 ELSE 0 END) AS wins,"
    " SUM(CASE WHEN net_profit < 0 THEN 1 ELSE 0 END) AS losses,"
    " SUM(CASE WHEN net_profit > 0 THEN 1.0 ELSE 0.0 END) / COUNT(*) AS win_rate,"
    " SUM(profit) AS profit, SUM(commission) AS commission,"
    " SUM(swap) AS swap, SUM(fee) AS fee,"
    " SUM(net_profit) AS net_profit, AVG(net_profit) AS avg_trade,"
    " SUM(CASE WHEN net_profit > 0 THEN net_profit ELSE 0 END) AS gross_profit,"
    " SUM(CASE WHEN net_profit < 0 THEN net_profit ELSE 0 END) AS gross_loss,"
    " SUM(CASE WHEN net_profit > 0 THEN net_profit ELSE 0 END)"
    " / NULLIF(ABS(SUM(CASE WHEN net_profit < 0 THEN net_profit ELSE 0 END)), 0)"
    " AS profit_factor"
)

_DAILY_PNL_SQL = (
    "SELECT date, symbol, magic, COUNT(*) AS event_count,"
    " SUM(profit) AS profit, SUM(commission) AS commission,"
    " SUM(swap) AS swap, SUM(fee) AS fee, SUM(net_profit) AS net_profit"
    " FROM analytics_realized_events WHERE date IS NOT NULL"
    " GROUP BY date, symbol, magic"
)
_STRATEGY_STATS_SQL = (
    f"SELECT symbol, magic, {_METRICS_SQL},"  # ruff: ignore[hardcoded-sql-expression]
    " AVG(holding_seconds) AS avg_holding_seconds,"
    " MIN(open_time) AS first_open_time, MAX(close_time) AS last_close_time"
    " FROM analytics_trades GROUP BY symbol, magic"
)
_EQUITY_SQL = (
    "SELECT time, date, ticket, position_id, symbol, magic, leg_index, role,"
    " net_profit,"
    " SUM(net_profit) OVER (ORDER BY time, ticket, leg_index, role)"
    " AS cumulative_net_profit"
    " FROM analytics_realized_events"
)


def create_analytics_views(
    conn: sqlite3.Connection,
    *,
    temporary: bool = False,
) -> bool:
    """Create the canonical ``analytics_*`` views idempotently.

    ``analytics_trades`` has one row per completed trade leg. A leg is the
    stretch of a ``position_id`` between reversals: a ``DEAL_ENTRY_INOUT`` deal
    closes the current leg and opens the next (``leg_index``); its volume,
    commission and fee are split pro rata and its swap goes to the closing leg.
    A leg is complete once its closing volume covers
    its opening volume, so partially closed legs are excluded. For positions
    without reversals, leg 0 matches ``positions_reconstructed``. ``net_profit``
    is ``profit + commission + swap + fee`` with NULL treated as zero, and
    ``magic``/``commission``/``swap``/``fee`` come from ``history_deals``.
    A leg needs a visible opening volume, and its position must start inside the
    captured history (its first visible deal is an entry-in), to count as a
    trade. A leg's ``magic`` is the entry magic, or NULL when its entry deals mix
    magics (see ``magic_count``). ``analytics_realized_events`` lists every deal
    portion, including portions of partially closed, still-open and not fully
    captured legs, at its own timestamp with its own deal's ``magic`` (cash
    basis) and feeds
    ``analytics_daily_pnl`` and ``analytics_equity``; events of a completed leg
    sum to its ``net_profit``. ``analytics_strategy_stats`` aggregates the legs by
    ``symbol`` and ``magic``. Stored trade-server wall-clock timestamps are
    preserved without implicit UTC conversion. A trade is a win when
    ``net_profit > 0`` and a loss when ``net_profit < 0``; break-even trades
    count as neither.

    Args:
        conn: SQLite connection holding ``history_deals``.
        temporary: Create connection-local TEMP views so a read-only database
            is never modified.

    Returns:
        True if the views were created, False if ``history_deals`` lacks the
        columns required for position reconstruction.
    """
    deal_columns = get_table_columns(conn, "history_deals")
    if not create_deal_portions_view(conn, deal_columns, temporary=temporary):
        return False
    for name, sql in (
        ("analytics_trades", _TRADES_SQL),
        ("analytics_realized_events", _REALIZED_EVENTS_SQL),
        ("analytics_daily_pnl", _DAILY_PNL_SQL),
        ("analytics_strategy_stats", _STRATEGY_STATS_SQL),
        ("analytics_equity", _EQUITY_SQL),
    ):
        _create_view(conn, name, sql, temporary=temporary)
    return True


def _account_snapshots_available(conn: sqlite3.Connection) -> bool:
    return {"run_id", "observed_at", "status"}.issubset(
        get_table_columns(conn, "snapshot_runs"),
    ) and "run_id" in get_table_columns(conn, "account_snapshots")


def _apply_schema(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast fixed-type columns so empty or NULL-containing frames keep types.

    Returns:
        The frame with nullable ``Int64``, ``float64`` and ``string`` columns.
    """
    dtypes: dict[str, str] = {}
    for column in frame.columns:
        if column in _INT_COLUMNS:
            dtypes[column] = "Int64"
        elif column in _FLOAT_COLUMNS:
            dtypes[column] = "float64"
        elif column in _STRING_COLUMNS:
            dtypes[column] = "string"
    return frame.astype(dtypes)


def _read_sql_frame(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    """Read a query, keeping integer columns exact next to NULLs.

    Returns:
        The rows as a frame; fixed integer columns are nullable ``Int64`` built
        from the SQLite values, never through ``float64``.
    """
    # nosemgrep: formatted-sql-query, sqlalchemy-execute-raw-query
    cursor = conn.execute(sql)
    columns = [str(description[0]) for description in cursor.description]
    rows = cursor.fetchall()
    frame = pd.DataFrame.from_records(rows, columns=columns, coerce_float=True)
    for position, column in enumerate(columns):
        if column in _INT_COLUMNS:
            frame[column] = pd.array([row[position] for row in rows], dtype="Int64")
    return frame


def _collect_dataset_frames(conn: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    """Read every dataset from one SQLite read snapshot.

    Returns:
        Frames keyed by dataset name, all read inside one read transaction so
        a concurrent writer cannot make datasets disagree.
    """
    conn.execute("BEGIN")
    try:
        # Touch the main database so the snapshot is fixed before schema checks.
        conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
        frames: dict[str, pd.DataFrame] = {}
        if create_analytics_views(conn, temporary=True):
            for dataset, view in _VIEW_DATASETS:
                frames[dataset] = _apply_schema(
                    _read_sql_frame(
                        conn,
                        f'SELECT * FROM "{view}"',  # ruff: ignore[hardcoded-sql-expression]
                    ),
                )
        else:
            logger.warning(
                "Skipping trade analytics: history_deals is missing or invalid"
            )
        if _account_snapshots_available(conn):
            frames["account_snapshots"] = _apply_schema(
                _read_sql_frame(conn, _ACCOUNT_SNAPSHOTS_SQL),
            )
        else:
            logger.warning("Skipping account_snapshots: snapshot tables are missing")
    finally:
        conn.rollback()
    return frames


def _mt5cli_version() -> str | None:
    try:
        return version("mt5cli")
    except PackageNotFoundError:  # pragma: no cover
        return None


def _validate_manifest_name(manifest_name: str) -> str:
    """Return ``manifest_name`` if it is a plain file name.

    Returns:
        The unchanged name.

    Raises:
        ValueError: If the name has path components under POSIX or Windows rules.
    """
    if (
        manifest_name in {"", ".", ".."}
        or PurePosixPath(manifest_name).name != manifest_name
        or PureWindowsPath(manifest_name).name != manifest_name
    ):
        msg = (
            "manifest_name must be a file name without path components: "
            f"{manifest_name!r}"
        )
        raise ValueError(msg)
    return manifest_name


if sys.platform == "win32":  # pragma: no cover
    import msvcrt

    def _lock_file(handle: BinaryIO) -> None:
        handle.seek(0)
        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                time.sleep(_LOCK_RETRY_SECONDS)
            else:
                return

    def _unlock_file(handle: BinaryIO) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:  # pragma: no cover
    import fcntl

    def _lock_file(handle: BinaryIO) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)

    def _unlock_file(handle: BinaryIO) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _publication_lock(out_dir: Path) -> Generator[None]:
    """Hold an exclusive lock on ``out_dir`` for one publication.

    Yields:
        None while the lock is held; the operating system releases it if the
        process dies.
    """
    with (out_dir / _PUBLISH_LOCK_NAME).open("a+b") as handle:
        _lock_file(handle)
        try:
            yield
        finally:
            _unlock_file(handle)


def _is_dataset_file_name(name: str) -> bool:
    return name in _LEGACY_FILE_NAMES or bool(_GENERATION_FILE_RE.match(name))


def _same_file_state(path: Path, source: Path) -> bool | None:
    """Return whether ``path`` is ``source``, or None when it cannot be told.

    One transient stat failure is retried; a missing file is a definite no.
    """
    with suppress(OSError, RuntimeError):
        if path.resolve() == source.resolve():
            return True
    for _attempt in range(2):
        try:
            return path.samefile(source)
        except FileNotFoundError:
            return False
        except OSError:
            continue
    return None


def _is_same_file(path: Path, source: Path) -> bool:
    """Return whether ``path`` is ``source``, erring toward yes when unsure.

    A stat failure other than a missing file is treated as "same file", so a
    transient error can refuse an overwrite or skip a removal instead of
    destroying the source database; the next publication can tell again.
    Callers that must not silently skip a file use ``_same_file_state``.
    """
    return _same_file_state(path, source) is not False


def _reject_source_destinations(source: Path, out_dir: Path, names: list[str]) -> None:
    """Refuse to publish over the source database.

    Raises:
        ValueError: If any destination resolves to the source database.
    """
    for name in names:
        if _is_same_file(out_dir / name, source):
            msg = f"Dashboard output {name!r} would overwrite the source {source}"
            raise ValueError(msg)


def _manifest_files(path: Path) -> set[str] | None:
    """Return the dataset files a published manifest references.

    Returns:
        Plain file names listed by the manifest, an empty set when it does not
        exist, or None when it is malformed.

    Raises:
        OSError: If an existing manifest still cannot be read after one
            retry, so the caller stops before replacing the only record of
            the files it lists instead of stranding them.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    except OSError:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return set()
        except OSError as exc:
            msg = f"Could not read previous dashboard manifest {path}: {exc}"
            raise OSError(msg) from exc
    try:
        manifest: Any = json.loads(text)
        entries = cast("list[object]", manifest["datasets"])
    except (ValueError, KeyError, TypeError):
        return None
    files: set[str] = set()
    for entry in entries:
        file_name = (
            cast("dict[str, object]", entry).get("file")
            if isinstance(entry, dict)
            else None
        )
        if isinstance(file_name, str):
            files.add(file_name)
    return files


def _generation_file_names(out_dir: Path) -> set[str]:
    """Return the generation dataset file names present in ``out_dir``."""
    return {
        path.name for path in out_dir.iterdir() if _GENERATION_FILE_RE.match(path.name)
    }


def _prune_generations(
    out_dir: Path,
    keep: set[str],
    retire: set[str],
    source: Path,
) -> None:
    """Remove dataset files that neither the new nor the previous manifest uses.

    Generation files not in ``keep`` are pruned, and so are the fixed
    ``<dataset>.parquet`` names in ``retire`` (those a manifest of an earlier
    release listed). Other files, including fixed-name files no manifest
    listed, and the source database, are never removed. Removal failures are
    logged, not raised. A directory that cannot be listed removes nothing
    this round; fixed-name retirements were already recorded durably before
    the manifest switch and generation files are rediscovered by listing on
    a later publication, so a transient listing failure strands nothing.
    """
    try:
        entries = list(out_dir.iterdir())
    except OSError as exc:
        logger.warning("Could not list dashboard directory %s: %s", out_dir, exc)
        return
    for path in entries:
        if (
            path.name in keep
            or not (_GENERATION_FILE_RE.match(path.name) or path.name in retire)
            or not path.is_file()
            or _is_same_file(path, source)
        ):
            continue
        try:
            path.unlink()
        except OSError as exc:
            logger.warning("Could not remove stale dashboard file %s: %s", path, exc)


def _stat_identity(path: Path) -> tuple[_FileIdentity | None, bool]:
    """Return the identity of ``path`` and whether it is unknown, not absent.

    Returns:
        The identity and False, ``(None, False)`` when the file is missing,
        or ``(None, True)`` when it could not be stat-ed for another reason,
        so a transient error is never mistaken for a missing file.
    """
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None, False
    except OSError:
        return None, True
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns), False


def _stat_identity_with_retry(path: Path) -> tuple[_FileIdentity | None, bool]:
    """Return ``_stat_identity(path)``, retrying one transient stat failure."""
    identity, unknown = _stat_identity(path)
    if unknown:
        identity, unknown = _stat_identity(path)
    return identity, unknown


def _is_recorded_file(path: Path, identity: _FileIdentity) -> bool:
    """Return whether ``path`` still is the recorded file, or cannot be told."""
    current, unknown = _stat_identity(path)
    return unknown or current == identity


def _parse_pending_entry(entry: object) -> tuple[str, _FileIdentity]:
    """Parse one recorded pending retirement.

    Returns:
        The fixed-name file and the identity recorded for it.

    Raises:
        ValueError: If the entry names a file that is not a fixed dataset name.
    """
    record = cast("dict[str, object]", entry)
    name = record["name"]
    if name not in _LEGACY_FILE_NAMES:
        msg = f"Unexpected pending retirement file {name!r}"
        raise ValueError(msg)
    return (
        cast("str", name),
        (
            int(cast("Any", record["device"])),
            int(cast("Any", record["inode"])),
            int(cast("Any", record["size"])),
            int(cast("Any", record["mtime_ns"])),
        ),
    )


def _load_pending_retirements(out_dir: Path) -> dict[str, _FileIdentity] | None:
    """Return retirements recorded by an earlier publication.

    Returns:
        Fixed-name files awaiting removal keyed by name, empty when none are
        recorded or the record is corrupt, or None when the record exists but
        could not be read, so the caller preserves it instead of erasing
        retirements it may hold.
    """
    path = out_dir / _PENDING_RETIREMENTS_NAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError:
            logger.warning(
                "Could not read pending dashboard retirements %s; keeping the record",
                path,
            )
            return None
    try:
        entries = cast("list[object]", json.loads(text)["files"])
        return dict(_parse_pending_entry(entry) for entry in entries)
    except (ValueError, KeyError, TypeError):
        logger.warning("Ignoring unreadable pending dashboard retirements %s", path)
        return {}


def _write_pending_retirements(
    out_dir: Path, pending: dict[str, _FileIdentity]
) -> None:
    """Persist retirements still awaiting removal, or clear the record.

    Raises:
        OSError: If a non-empty record cannot be stored, so the caller can
            stop before the manifest switch strands the retirements it was
            about to record. Clearing an empty record never raises: a record
            left behind is re-evaluated (and dropped) next publication.
    """
    path = out_dir / _PENDING_RETIREMENTS_NAME
    if not pending:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning(
                "Could not clear pending dashboard retirements %s: %s", path, exc
            )
        return
    payload = {
        "files": [
            {
                "name": name,
                "device": device,
                "inode": inode,
                "size": size,
                "mtime_ns": mtime_ns,
            }
            for name, (device, inode, size, mtime_ns) in sorted(pending.items())
        ]
    }
    staged = path.with_name(f"{path.name}.tmp")
    try:
        staged.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    except OSError as exc:
        logger.warning(
            "Could not record pending dashboard retirements %s: %s", path, exc
        )
        with suppress(OSError):
            staged.unlink(missing_ok=True)
        raise


def _write_publication(
    out_dir: Path,
    frames: dict[str, pd.DataFrame],
    files: dict[str, str],
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    """Move staged generation files into place, then switch the manifest.

    On failure, dataset files already moved in are removed again; the previous
    manifest and the files it lists are never touched.
    """
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        staged = Path(tmp)
        for name, frame in frames.items():
            export_dataframe(frame, staged / files[name], "parquet")
        staged_manifest = staged / manifest_path.name
        staged_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        published: list[Path] = []
        try:
            for file_name in files.values():
                target = out_dir / file_name
                (staged / file_name).replace(target)
                published.append(target)
            staged_manifest.replace(manifest_path)
        except BaseException:
            for path in published:
                with suppress(OSError):
                    path.unlink()
            raise


def _retirement_candidates(
    out_dir: Path,
    previous_files: set[str] | None,
    pending_loaded: dict[str, _FileIdentity] | None,
    source_path: Path,
) -> tuple[dict[str, _FileIdentity], dict[str, _FileIdentity], list[str]]:
    """Return fixed-name files to retire now, with their exact identities.

    Pending retirements qualify only while the file at that name still has
    the recorded identity, so a replacement export is never removed; files
    the previous manifest listed qualify with their current identity. A
    pending file that cannot currently be stat-ed is returned separately so
    its retirement is preserved, not dropped, for the next publication. A
    listed legacy file that still cannot be stat-ed after a retry is
    returned by name in the third result: it has no durable record yet, so
    the caller must stop before replacing the manifest that lists it. The
    source database is never a candidate. An unreadable record
    (``pending_loaded`` is None) contributes no candidates.
    """
    pending = pending_loaded if pending_loaded is not None else {}
    legacy_files: set[str] = (
        previous_files & _LEGACY_FILE_NAMES if previous_files is not None else set()
    )
    retirements: dict[str, _FileIdentity] = {}
    unverifiable: dict[str, _FileIdentity] = {}
    unknown_legacy: list[str] = []
    for name, identity in pending.items():
        if _same_file_state(out_dir / name, source_path) is True:
            continue
        current, unknown = _stat_identity_with_retry(out_dir / name)
        if unknown or _same_file_state(out_dir / name, source_path) is None:
            unverifiable[name] = identity
        elif current == identity:
            retirements[name] = identity
    for name in sorted(legacy_files - pending.keys()):
        if _same_file_state(out_dir / name, source_path) is True:
            continue
        if _same_file_state(out_dir / name, source_path) is None:
            unknown_legacy.append(name)
            continue
        identity, unknown = _stat_identity_with_retry(out_dir / name)
        if unknown:
            unknown_legacy.append(name)
        elif identity is not None:
            retirements[name] = identity
    return retirements, unverifiable, unknown_legacy


def _record_pending_retirements(
    out_dir: Path,
    source_path: Path,
    pending_loaded: dict[str, _FileIdentity],
    previous_files: set[str] | None,
    retirements: dict[str, _FileIdentity],
    unverifiable: dict[str, _FileIdentity],
) -> None:
    """Persist the retirements still awaiting removal after pruning.

    A retirement survives while its file still has the recorded identity or
    cannot currently be told apart from it, and never for the source
    database. A listed legacy file that gained no retirement is recorded
    with its current identity when one can now be read. The retirements
    were already recorded durably before the manifest switch, so a failure
    to store this post-prune record is logged only: the earlier record
    still holds them and a later publication re-evaluates their identities.
    """
    pending_after = {
        name: identity
        for name, identity in {**unverifiable, **retirements}.items()
        if _is_recorded_file(out_dir / name, identity)
        and _same_file_state(out_dir / name, source_path) is not True
    }
    legacy_files: set[str] = (
        previous_files & _LEGACY_FILE_NAMES if previous_files is not None else set()
    )
    for name in sorted(legacy_files - retirements.keys() - pending_loaded.keys()):
        if _is_same_file(out_dir / name, source_path):
            continue
        identity, unknown = _stat_identity_with_retry(out_dir / name)
        if identity is not None:
            pending_after[name] = identity
        elif unknown:
            logger.warning(
                "Could not stat legacy dashboard file %s; "
                "its retirement will be re-derived next publication",
                out_dir / name,
            )
    try:
        _write_pending_retirements(out_dir, pending_after)
    except OSError:
        logger.warning(
            "Keeping the pending dashboard retirements recorded before the "
            "manifest switch in %s",
            out_dir / _PENDING_RETIREMENTS_NAME,
        )


def _resolve_retirements(
    out_dir: Path,
    manifest_path: Path,
    source_path: Path,
) -> tuple[
    set[str] | None,
    dict[str, _FileIdentity],
    dict[str, _FileIdentity],
    dict[str, _FileIdentity],
]:
    """Resolve retirements for one publication and record them durably.

    Reads the previous manifest and pending record, stats retirement
    candidates, and stores the pending record, all before the manifest
    switch.

    Returns:
        The previous manifest files (or None when malformed), the loaded
        pending retirements, and the retirements to attempt and to keep.

    Raises:
        OSError: If an existing manifest or the pending record cannot be
            read, a listed legacy file cannot be stat-ed, or the pending
            record cannot be stored.
    """
    previous_files = _manifest_files(manifest_path)
    pending_loaded = _load_pending_retirements(out_dir)
    if pending_loaded is None:
        msg = (
            "Could not read pending dashboard retirements "
            f"{out_dir / _PENDING_RETIREMENTS_NAME}"
        )
        raise OSError(msg)
    retirements, unverifiable, unknown_legacy = _retirement_candidates(
        out_dir, previous_files, pending_loaded, source_path
    )
    if unknown_legacy:
        names = ", ".join(unknown_legacy)
        msg = f"Could not stat legacy dashboard file(s): {names}"
        raise OSError(msg)
    _write_pending_retirements(
        out_dir,
        {
            name: identity
            for name, identity in {**unverifiable, **retirements}.items()
            if _same_file_state(out_dir / name, source_path) is not True
        },
    )
    return previous_files, pending_loaded, retirements, unverifiable


def publish_dashboard(
    source: str | Path,
    output_dir: str | Path,
    *,
    manifest_name: str = MANIFEST_NAME,
) -> dict[str, Any]:
    """Publish Parquet datasets and a manifest for static dashboards.

    Reads an existing SQLite history database from one read snapshot without
    modifying it or connecting to MetaTrader 5, and writes ``trades``,
    ``daily_pnl``, ``strategy_stats``, ``equity`` and ``account_snapshots``
    Parquet files plus a manifest into ``output_dir``. Datasets whose source
    tables are missing are skipped and omitted from the manifest.

    Each publication writes new generation-specific dataset files
    (``<dataset>.<generation>.parquet``) and then atomically replaces the
    manifest, so readers that follow the manifest's ``file`` entries always see
    one complete publication. A failed publication leaves the previous manifest
    and its files untouched. After the switch, generation files referenced by
    neither the new nor the previous manifest are removed, so readers holding
    the previous manifest can still finish. Fixed ``<dataset>.parquet`` files
    listed by a manifest of an earlier release are removed right after the
    switch, so a reader still opening fixed names fails instead of reading
    stale data; fixed-name files that no manifest listed are left alone. A
    retirement whose removal fails is recorded in
    ``.mt5cli-pending-retirements.json`` with the file's identity (device,
    inode, size and modification time) and retried on the next publication,
    so a reader holding the file open once cannot strand stale data forever;
    a replacement file at the same name is kept because its identity differs.
    Retirements are resolved and recorded durably before the manifest
    switch, so a transient failure to read the previous manifest or the
    pending record, to stat a listed legacy file, or to store the pending
    record fails the publication with the previous manifest untouched
    instead of erasing the only record of a stale file. A pending
    retirement whose file cannot currently be stat-ed is kept, because its
    identity is already recorded.
    Publications into the same ``output_dir`` are serialized with a lock file
    (``.mt5cli-publish-dashboard.lock``), so an overlapping publication cannot
    remove the files of a newer one.

    Args:
        source: Path to the SQLite history database.
        output_dir: Directory receiving the Parquet files and manifest. Use one
            manifest per directory.
        manifest_name: File name (no directory components, and not the name of a
            dataset or lock file) of the manifest inside ``output_dir``.

    Returns:
        The manifest as a dictionary.

    Raises:
        ValueError: If the source database is invalid, ``manifest_name`` is not a
            plain file name or collides with a dataset or lock file, an output would
            overwrite the source database, or no dataset can be built.
    """
    manifest_name = _validate_manifest_name(manifest_name)
    if _is_dataset_file_name(manifest_name) or manifest_name in _INTERNAL_FILE_NAMES:
        msg = f"Manifest name collides with a dashboard file: {manifest_name}"
        raise ValueError(msg)
    source_path = Path(source)
    out_dir = Path(output_dir)
    _reject_source_destinations(
        source_path,
        out_dir,
        [manifest_name, *_INTERNAL_FILE_NAMES],
    )
    with closing(open_existing_sqlite_database(source_path)[0]) as conn:
        frames = _collect_dataset_frames(conn)
    if not frames:
        msg = f"No analytics datasets could be built from {source}"
        raise ValueError(msg)
    generated_at = datetime.now(UTC)
    generation = f"{generated_at:%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"
    files = {name: f"{name}.{generation}.parquet" for name in frames}
    _reject_source_destinations(source_path, out_dir, list(files.values()))
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at.isoformat(timespec="seconds"),
        "mt5cli_version": _mt5cli_version(),
        "datasets": [
            {
                "name": name,
                "file": files[name],
                "rows": len(frame),
                "columns": [str(column) for column in frame.columns],
            }
            for name, frame in frames.items()
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / manifest_name
    with _publication_lock(out_dir):
        # Resolve every retirement before replacing the previous manifest:
        # it is the only record linking legacy fixed-name files to this
        # dashboard, and a transient read/stat/store failure must fail here,
        # with that manifest still in place, rather than strand them.
        previous_files, pending_loaded, retirements, unverifiable = (
            _resolve_retirements(out_dir, manifest_path, source_path)
        )
        _write_publication(out_dir, frames, files, manifest, manifest_path)
        if previous_files is None:
            logger.warning(
                "Not pruning old dashboard files: %s was unreadable", manifest_path
            )
            try:
                keep = _generation_file_names(out_dir)
            except OSError as exc:
                logger.warning(
                    "Could not list dashboard directory %s: %s", out_dir, exc
                )
            else:
                _prune_generations(out_dir, keep, set(retirements), source_path)
        else:
            _prune_generations(
                out_dir,
                set(files.values())
                | (previous_files - (previous_files & _LEGACY_FILE_NAMES)),
                set(retirements),
                source_path,
            )
        _record_pending_retirements(
            out_dir,
            source_path,
            pending_loaded,
            previous_files,
            retirements,
            unverifiable,
        )
    logger.info("Published %d dashboard datasets to %s", len(frames), out_dir)
    return manifest
