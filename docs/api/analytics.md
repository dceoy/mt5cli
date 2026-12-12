# Analytics

::: mt5cli.analytics

## Static dashboard workflow

mt5cli keeps SQLite as the canonical local store and publishes browser-facing
Parquet datasets from it, so a static site (for example DuckDB-Wasm) can query
the data without a live API or direct SQLite access. Visualization stays
outside mt5cli.

```bash
mt5cli -o dist/data/manifest.json publish-dashboard --sqlite3 history.db
```

```python
from mt5cli import publish_dashboard

manifest = publish_dashboard("history.db", "dist/data")
```

Publication never connects to MetaTrader 5 and never modifies the source
database (analytics views are created as connection-local TEMP views). All
datasets are read inside one SQLite read transaction, so a concurrent history
writer cannot make them disagree. It requires the `parquet` extra
(`pip install "mt5cli[parquet]"`).

| Dataset (`name`)    | Source view                                   |
| ------------------- | --------------------------------------------- |
| `trades`            | `analytics_trades`                            |
| `daily_pnl`         | `analytics_daily_pnl`                         |
| `strategy_stats`    | `analytics_strategy_stats`                    |
| `equity`            | `analytics_equity`                            |
| `account_snapshots` | `account_snapshots` joined to successful runs |

Each publication writes its datasets as new generation-specific files named
`<name>.<generation>.parquet` (for example
`trades.20261212T081500Z-1a2b3c4d.parquet`) and then atomically replaces the
manifest (`manifest.json` by default). The manifest holds `schema_version`,
`generated_at`, `mt5cli_version`, and per dataset `name`, `file`, `rows`,
`columns`; readers must open the dataset `file` listed in the manifest rather
than a fixed file name. A failed publication leaves the previous manifest and
its files untouched. After a successful switch, generation files referenced
by neither the new nor the previous manifest are removed, so readers holding
the previous manifest can still finish. Fixed-name files (`trades.parquet` and
so on) that a manifest from mt5cli 1.8.0 or earlier listed are removed right
after the switch, so a reader that still opens a fixed name fails instead of
reading stale data. If removing such a file fails (for example because a
reader still holds it open), the retirement is recorded in
`.mt5cli-pending-retirements.json` together with the file's identity (device,
inode, size and modification time) and retried on the next publication, so
stale data cannot persist indefinitely; a replacement file at the same name
has a different identity and is kept. Retirements are resolved and recorded
before the manifest switch, so a transient failure to read the previous
manifest or the pending record, to stat a listed legacy file, or to store
the pending record fails the publication with the previous manifest
untouched instead of erasing the only record of a stale file; a pending
retirement whose file cannot currently be stat-ed is likewise kept, because
its identity is already recorded. Fixed-name files that no manifest
listed, and other files in the directory, are left alone. Publications into the same directory are
serialized with a lock file (`.mt5cli-publish-dashboard.lock`), so an
overlapping publication cannot remove the files of a newer one. Use one
manifest per output directory.

Datasets whose source tables are missing are skipped and omitted from the
manifest. `manifest_name` must be a plain file name (no `/`, `\\`, drive prefix or `..`) that is not the name of a dataset or lock file; otherwise `ValueError` is raised before anything is written (the CLI reports it as a usage error). Publication also raises `ValueError` before writing when the manifest or a dataset file would resolve to the source database (including through relative paths, symlinks or hard links).

## Analytics views

`create_analytics_views(conn)` creates the views idempotently in an existing
history database (`temporary=True` creates TEMP views for read-only databases).

- `analytics_trades`: one row per completed trade leg (built on the history layer's `deal_portions` view, the same source as `positions_reconstructed`). A leg is the stretch of
  a `position_id` between reversals: a `DEAL_ENTRY_INOUT` deal closes the
  current leg and opens the next one (`leg_index`). Its volume, commission and
  fee are split pro rata between the two legs; its swap goes wholly to the
  closing leg (MT5 reports `DEAL_SWAP` for the position being closed), and
  profit is realized on the closed part only. A leg is complete once its closing volume covers its opening
  volume (1e-9 lot tolerance), so partially closed legs and the still-open
  leg after a reversal are excluded. For positions without reversals, leg 0
  matches `positions_reconstructed`. Columns: `position_id`, `symbol`,
  `leg_index`, `magic`, `magic_count`, `side`, `open_time`, `close_time`, `close_date`,
  `holding_seconds`, `volume`, `entry_price`, `exit_price` (volume-weighted),
  `reversal_count`, `deals_count`, `profit`, `commission`, `swap`, `fee`,
  `net_profit`. Numeric timestamps stay numeric epoch values; textual
  timestamps remain timezone-naive MT5 trade-server wall-clock values. No
  implicit UTC conversion is performed.
- `analytics_realized_events`: every deal portion, each at its own timestamp
  (cash basis: an entry's commission lands on the entry date and a partial
  close's profit on the day it is realized), including partially closed and
  still-open legs. Events of a completed leg sum to that leg's `net_profit`,
  so cumulative equity also reflects entry costs and partial-close profit of
  legs that have not completed yet.
  Each event carries its own deal's `magic`. A leg needs a visible opening
  volume to count as a trade, and its position must start inside the captured
  history (its first visible deal is an entry-in, since the reversal split cannot
  be reconstructed otherwise), so positions opened before the captured history
  appear only in the events, daily P/L and equity. This check is best-effort: a
  scale-in cut by the capture window looks like a position start and cannot be told
  apart from one using the deals alone, so collect history from before the oldest
  open position when exact trade legs matter.
- `analytics_daily_pnl`: per `date`, `symbol`, `magic` (the deal-level magic)
  from the realized events: `event_count`, `profit`, `commission`, `swap`, `fee`, `net_profit`.
- `analytics_strategy_stats`: per `symbol`, `magic` from the trade legs (trade
  count, wins, losses, win rate, gross profit/loss, profit factor), plus
  `avg_holding_seconds`, `first_open_time`, `last_close_time`. A leg's `magic` is
  its entry magic; legs whose entry deals mix magics have a NULL `magic` with
  `magic_count > 1`, so for such legs daily P/L by magic and the strategy stats
  by magic can differ.
- `analytics_equity`: one row per realized event in time order with
  `cumulative_net_profit` (realized P&L only).

Net P/L is:

```text
net_profit = COALESCE(profit, 0) + COALESCE(commission, 0)
           + COALESCE(swap, 0) + COALESCE(fee, 0)
```

Missing optional deal columns are treated as zero (or NULL for `magic`). A trade
is a win when `net_profit > 0` and a loss when `net_profit < 0`; break-even
trades count as neither. `gross_profit` and `gross_loss` sum positive and
negative trade `net_profit`, and `profit_factor = gross_profit / ABS(gross_loss)`
is NULL without losses. Metrics needing unavailable state (such as MAE/MFE) are
out of scope.

Parquet columns with a fixed meaning are written with stable types (`Int64`,
`float64`, `string`) even for empty tables; time columns keep the stored
representation.
