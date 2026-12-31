-- core.sqlite: The core process is the only writer.
-- Decimals are TEXT. Times are INTEGER UTC nanoseconds. JSON columns hold canonical contract JSON.

CREATE TABLE schema_version (
    version    INTEGER PRIMARY KEY,
    applied_ns INTEGER NOT NULL
) STRICT;

CREATE TABLE runs (
    run_id           TEXT PRIMARY KEY,
    mode             TEXT NOT NULL CHECK (mode IN ('BACKTEST', 'PAPER_SIM', 'PAPER_SANDBOX')),
    account_id       TEXT NOT NULL,
    code_commit      TEXT NOT NULL,
    config_json      TEXT NOT NULL CHECK (json_valid(config_json)),
    config_sha256    TEXT NOT NULL CHECK (length(config_sha256) = 64),
    contract_version INTEGER NOT NULL,
    root_seed        INTEGER NOT NULL,
    started_ns       INTEGER NOT NULL,
    first_seq        INTEGER NOT NULL,
    ended_ns         INTEGER,
    end_reason       TEXT,
    CHECK ((ended_ns IS NULL) = (end_reason IS NULL))
) STRICT;

CREATE TABLE instruments (
    instrument_id TEXT NOT NULL,
    valid_from_ns INTEGER NOT NULL,
    valid_to_ns   INTEGER,
    asset_class   TEXT NOT NULL CHECK (asset_class IN ('SPOT', 'PERP', 'EQUITY')),
    venue         TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('ACTIVE', 'REDUCE_ONLY', 'HALTED', 'DELISTED')),
    spec_json     TEXT NOT NULL CHECK (json_valid(spec_json)),
    PRIMARY KEY (instrument_id, valid_from_ns),
    CHECK (valid_to_ns IS NULL OR valid_to_ns > valid_from_ns)
) STRICT;

CREATE UNIQUE INDEX instruments_one_current
    ON instruments (instrument_id) WHERE valid_to_ns IS NULL;

CREATE TABLE corporate_actions (
    action_id     TEXT PRIMARY KEY,
    instrument_id TEXT NOT NULL,
    kind          TEXT NOT NULL
        CHECK (kind IN ('SPLIT', 'CASH_DIVIDEND', 'DELISTING', 'SYMBOL_CHANGE')),
    effective_ns  INTEGER NOT NULL,
    available_ns  INTEGER NOT NULL,
    action_json   TEXT NOT NULL CHECK (json_valid(action_json)),
    applied_ns    INTEGER
) STRICT;

-- Every kernel input except market data. Market inputs are in the journal files.
CREATE TABLE kernel_inputs (
    seq        INTEGER PRIMARY KEY,
    run_id     TEXT NOT NULL REFERENCES runs (run_id),
    ts_ns      INTEGER NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('report', 'signal', 'command')),
    input_json TEXT NOT NULL CHECK (json_valid(input_json))
) STRICT;

CREATE TABLE orders (
    client_order_id    TEXT PRIMARY KEY CHECK (length(client_order_id) = 36),
    run_id             TEXT NOT NULL REFERENCES runs (run_id),
    strategy_id        TEXT NOT NULL,
    instrument_id      TEXT NOT NULL,
    side               TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    origin             TEXT NOT NULL CHECK (origin IN ('STRATEGY', 'FLATTEN')),
    state              TEXT NOT NULL CHECK (state IN (
        'CREATED', 'RISK_APPROVED', 'SUBMITTED', 'ACKNOWLEDGED', 'PARTIALLY_FILLED',
        'CANCEL_PENDING', 'UNKNOWN', 'FILLED', 'CANCELLED', 'REJECTED', 'EXPIRED')),
    quantity           TEXT NOT NULL,
    filled_quantity    TEXT NOT NULL,
    average_fill_price TEXT,
    venue_order_id     TEXT,
    intent_json        TEXT NOT NULL CHECK (json_valid(intent_json)),
    reason             TEXT NOT NULL DEFAULT '',
    created_ns         INTEGER NOT NULL,
    updated_ns         INTEGER NOT NULL,
    CHECK (updated_ns >= created_ns)
) STRICT;

CREATE INDEX orders_open ON orders (state)
    WHERE state NOT IN ('FILLED', 'CANCELLED', 'REJECTED', 'EXPIRED');
CREATE INDEX orders_by_instrument ON orders (instrument_id, created_ns);

CREATE TABLE order_events (
    client_order_id TEXT NOT NULL REFERENCES orders (client_order_id),
    event_no        INTEGER NOT NULL CHECK (event_no >= 1),
    cause_seq       INTEGER NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN (
        'RISK_APPROVE', 'RISK_REJECT', 'SUBMIT', 'ACK', 'PARTIAL_FILL', 'FULL_FILL',
        'CANCEL_REQUEST', 'CANCEL_ACK', 'CANCEL_REJECT', 'VENUE_REJECT', 'EXPIRE',
        'LOSE_CONTACT', 'RECONCILE_OPEN', 'RECONCILE_NOT_FOUND')),
    from_state      TEXT NOT NULL,
    to_state        TEXT NOT NULL,
    ts_ns           INTEGER NOT NULL,
    PRIMARY KEY (client_order_id, event_no)
) STRICT, WITHOUT ROWID;

CREATE TABLE risk_decisions (
    client_order_id    TEXT PRIMARY KEY REFERENCES orders (client_order_id),
    approved           INTEGER NOT NULL CHECK (approved IN (0, 1)),
    reasons_json       TEXT NOT NULL CHECK (json_valid(reasons_json)),
    equity_usd         TEXT NOT NULL,
    gross_exposure_usd TEXT NOT NULL,
    decided_ns         INTEGER NOT NULL
) STRICT;

CREATE TABLE fills (
    venue           TEXT NOT NULL,
    fill_id         TEXT NOT NULL,
    client_order_id TEXT NOT NULL REFERENCES orders (client_order_id),
    instrument_id   TEXT NOT NULL,
    side            TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    price           TEXT NOT NULL,
    quantity        TEXT NOT NULL,
    liquidity       TEXT NOT NULL CHECK (liquidity IN ('MAKER', 'TAKER')),
    fee_asset       TEXT NOT NULL,
    fee_amount      TEXT NOT NULL,
    event_ns        INTEGER NOT NULL,
    available_ns    INTEGER NOT NULL,
    PRIMARY KEY (venue, fill_id)
) STRICT;

CREATE INDEX fills_by_time ON fills (event_ns);

CREATE TABLE ledger_txns (
    txn_id        TEXT PRIMARY KEY,
    kind          TEXT NOT NULL CHECK (kind IN (
        'OPENING_BALANCE', 'TRADE', 'FEE', 'FUNDING', 'PERP_SETTLEMENT', 'DIVIDEND', 'SPLIT')),
    instrument_id TEXT,
    reference_id  TEXT NOT NULL,
    event_ns      INTEGER NOT NULL,
    UNIQUE (kind, reference_id)
) STRICT;

CREATE TABLE ledger_lines (
    txn_id  TEXT NOT NULL REFERENCES ledger_txns (txn_id),
    line_no INTEGER NOT NULL CHECK (line_no >= 1),
    account TEXT NOT NULL CHECK (account IN (
        'CASH', 'HOLDINGS', 'TRADE_CLEARING', 'PERP_MARGIN', 'PERP_PNL', 'FEES', 'FUNDING',
        'DIVIDENDS', 'CAPITAL')),
    asset   TEXT NOT NULL,
    amount  TEXT NOT NULL,
    PRIMARY KEY (txn_id, line_no)
) STRICT, WITHOUT ROWID;

CREATE TABLE tax_lots (
    lot_id             TEXT PRIMARY KEY,
    instrument_id      TEXT NOT NULL,
    open_venue         TEXT NOT NULL,
    open_fill_id       TEXT NOT NULL,
    opened_ns          INTEGER NOT NULL,
    quantity           TEXT NOT NULL,
    remaining_quantity TEXT NOT NULL,
    cost_usd           TEXT NOT NULL,
    FOREIGN KEY (open_venue, open_fill_id) REFERENCES fills (venue, fill_id)
) STRICT;

CREATE TABLE lot_closures (
    lot_id        TEXT NOT NULL REFERENCES tax_lots (lot_id),
    close_venue   TEXT NOT NULL,
    close_fill_id TEXT NOT NULL,
    quantity      TEXT NOT NULL,
    proceeds_usd  TEXT NOT NULL,
    cost_usd      TEXT NOT NULL,
    closed_ns     INTEGER NOT NULL,
    PRIMARY KEY (lot_id, close_venue, close_fill_id),
    FOREIGN KEY (close_venue, close_fill_id) REFERENCES fills (venue, fill_id)
) STRICT, WITHOUT ROWID;

CREATE TABLE equity_snapshots (
    ts_ns         INTEGER PRIMARY KEY,
    equity_usd    TEXT NOT NULL,
    cash_usd      TEXT NOT NULL,
    snapshot_json TEXT NOT NULL CHECK (json_valid(snapshot_json))
) STRICT;

CREATE TABLE day_anchors (
    utc_date         TEXT PRIMARY KEY CHECK (length(utc_date) = 10),
    start_equity_usd TEXT NOT NULL,
    recorded_ns      INTEGER NOT NULL
) STRICT;

CREATE TABLE kill_switch_events (
    event_no   INTEGER PRIMARY KEY,
    cause_seq  INTEGER NOT NULL,
    cause      TEXT NOT NULL CHECK (cause IN (
        'PAUSE_SIGNALS', 'CANCEL_ALL', 'FLATTEN_ALL', 'RESUME', 'RESET_HALT', 'DAILY_LOSS',
        'TOTAL_DRAWDOWN', 'LEDGER_MISMATCH', 'FLATTEN_COMPLETE', 'UTC_DAY_ROLLOVER')),
    after_json TEXT NOT NULL CHECK (json_valid(after_json)),
    ts_ns      INTEGER NOT NULL
) STRICT;

CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    cause_seq   INTEGER NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN (
        'STALE_FEED', 'DATA_GAP', 'BAD_TICK', 'CLOCK_DRIFT', 'LEDGER_MISMATCH', 'ORDER_UNKNOWN',
        'KILL_STATE_CHANGE', 'RISK_REJECTION', 'VENUE_MAINTENANCE')),
    severity    TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')),
    detail      TEXT NOT NULL,
    ts_ns       INTEGER NOT NULL
) STRICT;

-- One row. The kernel resumes from here and then replays journal inputs after last_seq.
CREATE TABLE kernel_checkpoint (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    run_id       TEXT NOT NULL REFERENCES runs (run_id),
    last_seq     INTEGER NOT NULL,
    state_json   TEXT NOT NULL CHECK (json_valid(state_json)),
    state_sha256 TEXT NOT NULL CHECK (length(state_sha256) = 64),
    saved_ns     INTEGER NOT NULL
) STRICT;

-- History tables cannot be changed or deleted.
CREATE TRIGGER kernel_inputs_no_update BEFORE UPDATE ON kernel_inputs
BEGIN SELECT RAISE(ABORT, 'kernel_inputs is append-only'); END;
CREATE TRIGGER kernel_inputs_no_delete BEFORE DELETE ON kernel_inputs
BEGIN SELECT RAISE(ABORT, 'kernel_inputs is append-only'); END;
CREATE TRIGGER order_events_no_update BEFORE UPDATE ON order_events
BEGIN SELECT RAISE(ABORT, 'order_events is append-only'); END;
CREATE TRIGGER order_events_no_delete BEFORE DELETE ON order_events
BEGIN SELECT RAISE(ABORT, 'order_events is append-only'); END;
CREATE TRIGGER risk_decisions_no_update BEFORE UPDATE ON risk_decisions
BEGIN SELECT RAISE(ABORT, 'risk_decisions is append-only'); END;
CREATE TRIGGER risk_decisions_no_delete BEFORE DELETE ON risk_decisions
BEGIN SELECT RAISE(ABORT, 'risk_decisions is append-only'); END;
CREATE TRIGGER fills_no_update BEFORE UPDATE ON fills
BEGIN SELECT RAISE(ABORT, 'fills is append-only'); END;
CREATE TRIGGER fills_no_delete BEFORE DELETE ON fills
BEGIN SELECT RAISE(ABORT, 'fills is append-only'); END;
CREATE TRIGGER ledger_txns_no_update BEFORE UPDATE ON ledger_txns
BEGIN SELECT RAISE(ABORT, 'ledger_txns is append-only'); END;
CREATE TRIGGER ledger_txns_no_delete BEFORE DELETE ON ledger_txns
BEGIN SELECT RAISE(ABORT, 'ledger_txns is append-only'); END;
CREATE TRIGGER ledger_lines_no_update BEFORE UPDATE ON ledger_lines
BEGIN SELECT RAISE(ABORT, 'ledger_lines is append-only'); END;
CREATE TRIGGER ledger_lines_no_delete BEFORE DELETE ON ledger_lines
BEGIN SELECT RAISE(ABORT, 'ledger_lines is append-only'); END;
CREATE TRIGGER kill_switch_events_no_update BEFORE UPDATE ON kill_switch_events
BEGIN SELECT RAISE(ABORT, 'kill_switch_events is append-only'); END;
CREATE TRIGGER kill_switch_events_no_delete BEFORE DELETE ON kill_switch_events
BEGIN SELECT RAISE(ABORT, 'kill_switch_events is append-only'); END;
CREATE TRIGGER orders_no_delete BEFORE DELETE ON orders
BEGIN SELECT RAISE(ABORT, 'orders cannot be deleted'); END;
