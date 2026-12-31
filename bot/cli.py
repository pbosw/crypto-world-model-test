"""The sq command. `run` and the history commands work here; the rest use the control socket."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
import re
import signal
import socket
import sqlite3
import sys
import tempfile
import uuid
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

from msgspec.structs import replace

from bot.live.system_clock import SystemClock
from bot.performance import PerformanceReport
from bot.types.base import NS_PER_DAY, NS_PER_SECOND, encode
from bot.types.config import AppConfig, load_config
from bot.types.messages import (
    AnyWireMessage,
    ControlRequest,
    StatusReply,
    StatusRequest,
    pack,
    unpack,
)
from bot.types.mode import BootRefused, ExecutionMode, check_boot
from bot.types.risk import KillCommand

PERP_EVIDENCE = (
    "PERPS: not evidence for going live. Coinbase's data starts in July 2025, so the 4 years that"
    " a test for real money needs do not exist before mid-2029."
)
PAST = "Past results do not show future profit."
ROOT = Path(__file__).resolve().parents[1]
EXIT_NOT_RUNNING, EXIT_REFUSED, EXIT_CONFIG = 3, 4, 78
MODES = (ExecutionMode.BACKTEST, ExecutionMode.PAPER_SIM)
COMMANDS = {
    "pause": KillCommand.PAUSE_SIGNALS,
    "cancel-all": KillCommand.CANCEL_ALL,
    "flatten-all": KillCommand.FLATTEN_ALL,
    "resume": KillCommand.RESUME,
    "reset-halt": KillCommand.RESET_HALT,
}
_REQUEST_NAMESPACE = uuid.UUID("a4f4b0f3-0d0b-5a1e-bb0c-5b9d5f3a1c77")


def read_config(mode: ExecutionMode, path: Path | None) -> AppConfig:
    layer = path or ROOT / "config" / f"{mode.value.lower()}.toml"
    config = load_config([ROOT / "config" / "base.toml", layer, ROOT / "config" / "local.toml"])
    if config.mode is not mode:
        raise ValueError(f"{layer} sets mode {config.mode.value}, not {mode.value}")
    return config


def of_model(config: AppConfig, model: str) -> AppConfig:
    """Each model has its own account and its own folder."""
    from bot.kernel.strategies import MODEL_STRATEGY

    if config.strategy.strategy_id != MODEL_STRATEGY:
        if model:
            raise ValueError("--model needs a configuration with the strategy model")
        return config
    if not re.fullmatch(r"[a-z0-9_]{1,40}", model):
        raise ValueError("choose a model of the lab with --model")
    paths, folder = config.paths, Path(config.paths.state_dir) / model
    return replace(
        config,
        account=replace(config.account, account_id=f"{config.account.account_id}-{model}"),
        paths=replace(paths, state_dir=str(folder), control_socket=str(folder / "control.sock")),
        strategy=replace(config.strategy, model=model),
    )


def operator_name(user: str) -> str:
    return re.sub(r"[^a-z0-9._-]", "-", user.lower()).lstrip("._-")[:64] or "operator"


def money(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01'), ROUND_HALF_EVEN):,.2f}"


def new_request_id() -> str:
    return str(uuid.uuid5(_REQUEST_NAMESPACE, f"{os.getpid()}|{SystemClock().now_ns()}"))


def request(path: Path, message: AnyWireMessage, timeout: float = 10) -> AnyWireMessage:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        client.sendall(pack(message))
        buffer = b""
        while True:
            data = client.recv(65_536)
            if not data:
                raise ConnectionError("the core closed the connection")
            reply, buffer = unpack(buffer + data)
            if reply is not None:
                return reply


def show_status(reply: StatusReply, now_ns: int) -> str:
    account = reply.account
    mode = reply.mode.value
    lines = [
        f"PAPER    {mode}, fake money only",
        f"State    {reply.kill_state.value}",
        f"Equity   {money(account.equity_usd)} USD, cash {money(account.cash_usd)} USD",
        f"Loss     today {account.daily_loss:.2%}, from peak {account.total_drawdown:.2%}",
        f"Orders   {reply.open_order_count} open, {reply.unknown_order_count} unknown",
        f"Input    {max(now_ns - account.ts, 0) / NS_PER_SECOND:.1f} s ago,"
        f" seq {reply.last_input_seq}",
    ]
    for position in account.positions:
        if position.quantity and position.average_entry_price is not None:
            lines.append(
                f"Position {position.instrument_id} {position.quantity:f}"
                f" at {money(position.average_entry_price)} USD"
            )
    return "\n".join(lines)


def talk(args: argparse.Namespace, config: AppConfig) -> int:
    clock = SystemClock()
    request_id = new_request_id()
    message: AnyWireMessage = StatusRequest(request_id=request_id)
    if args.command != "status":
        if args.command == "flatten-all" and sys.stdin.isatty() and not args.yes:
            answer = input("Cancel all orders and close every paper position? Type yes: ")
            if answer.strip().lower() != "yes":
                print("Nothing was sent.")
                return EXIT_REFUSED
        message = ControlRequest(
            request_id=request_id,
            command=COMMANDS[args.command],
            operator=operator_name(getpass.getuser()),
            reason=args.reason,
        )
    try:
        reply = request(Path(config.paths.control_socket), message)
    except OSError as error:
        print(f"The core is not running: {error}", file=sys.stderr)
        return EXIT_NOT_RUNNING
    if not isinstance(reply, StatusReply):
        print("Unexpected reply from the core", file=sys.stderr)
        return EXIT_REFUSED
    if not reply.accepted:
        print(f"PAPER: refused: {reply.detail}", file=sys.stderr)
        return EXIT_REFUSED
    if args.command != "status":
        print(f"PAPER: accepted, state is {reply.kill_state.value}")
    elif args.json:
        print(encode(reply).decode())
    else:
        print(show_status(reply, clock.now_ns()))
    return 0


def alert_check(config: AppConfig) -> int:
    from bot.alerts import ADDRESS, OLD_ADDRESS, check, sender

    address = os.environ.get(ADDRESS) or os.environ.get(OLD_ADDRESS)
    try:
        send = sender(address) if address else None
    except ValueError as error:
        print(f"Start refused: {error}", file=sys.stderr)
        return EXIT_CONFIG

    def tell(message: str) -> None:
        print(message, flush=True)
        if send is None:
            raise ConnectionError(f"{ADDRESS} is not set, so nobody was told")
        send(message)

    try:
        found = request(
            Path(config.paths.control_socket), StatusRequest(request_id=new_request_id())
        )
    except (OSError, ValueError):
        found = None
    reply = found if isinstance(found, StatusReply) else None
    path = Path(config.paths.state_dir) / "alert.json"
    try:
        check(path, config.account.account_id, reply, SystemClock().now_ns(), tell)
    except OSError as error:
        # Only the kind: the text of a network error can hold the private address.
        reason = str(error) if send is None else type(error).__name__
        print(f"The alert was not sent: {reason}", file=sys.stderr)
        return 1
    return 0


def run(config: AppConfig) -> int:
    from bot.wiring import StartRefused, run_app

    async def main() -> None:
        stop = asyncio.Event()
        for number in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(number, stop.set)
        await run_app(config, os.environ, stop)

    try:
        asyncio.run(main())
    except (BootRefused, StartRefused) as refused:
        print(f"Start refused: {refused}", file=sys.stderr)
        return EXIT_CONFIG
    return 0


def history(args: argparse.Namespace, config: AppConfig) -> int:
    from bot.history import check_history, import_history

    root = Path(config.paths.market_data_dir)
    if args.command == "check-history":
        return check_history(root, args.instrument)
    now = SystemClock().now_ns()
    return import_history(root, args.archive, args.csv, args.instrument, now)


def backup(args: argparse.Namespace, config: AppConfig) -> int:
    from bot.storage.backup import RestoreResult, make_backup, prune, restore_check, utc_date
    from bot.storage.journal import read_inputs
    from bot.storage.market_store import MarketStore
    from bot.wiring import code_commit

    state_dir = Path(config.paths.state_dir)
    if args.command == "restore-check":
        with tempfile.TemporaryDirectory(prefix="sq-restore-") as work:
            result, detail = restore_check(state_dir, Path(work), code_commit())
        print(f"{result.value}: {detail}")
        codes = {RestoreResult.PASSED: 0, RestoreResult.FAILED: 1, RestoreResult.NOT_CHECKED: 3}
        return codes[result]
    now, code = SystemClock().now_ns(), 0
    yesterday = utc_date(now - NS_PER_DAY).isoformat()
    try:
        store = MarketStore(Path(config.paths.market_data_dir))
        count = store.export_day(read_inputs(state_dir / "journal", 0, yesterday), yesterday)
        print(f"{yesterday}: {count} bars and quotes exported")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Market export failed: {error}", file=sys.stderr)
        code = 1
    try:
        manifest = make_backup(state_dir, now, code_commit())
        print(f"Backup holds inputs {manifest.first_seq} to {manifest.last_seq}")
        for path in prune(state_dir, now):
            print(f"Removed {path}")
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Backup failed: {error}", file=sys.stderr)
        code = 1
    return code


def report(args: argparse.Namespace, config: AppConfig) -> int:
    from bot.ledger_report import ledger_performance
    from bot.storage.store import CoreStore

    path = Path(config.paths.state_dir) / "core.sqlite"
    if not path.exists():
        print(f"There is no database at {path}", file=sys.stderr)
        return EXIT_NOT_RUNNING
    store = CoreStore.read_only(path)
    try:
        run, latest = store.last_run(), store.last_snapshot()
        if run is None or latest is None:
            print("The database holds no equity yet", file=sys.stderr)
            return EXIT_NOT_RUNNING
        all_anchors = store.day_anchors()
        after_last = utc_day(args.last, 1) if args.last else "9999"
        result, problem = None, ""
        try:
            result = ledger_performance(store, args.first or "", after_last)
        except ValueError as error:
            problem = str(error)
        today, today_equity = all_anchors[-1] if all_anchors else ("", None)
        average = sum((p.realized_pnl_usd for p in latest.positions), Decimal(0))
        lots = store.lot_profit()
        perps = any(i.split(".")[1] == "PERP" for i in store.multipliers())
    finally:
        store.close()
    experiment = "not a registered experiment"
    if args.json:
        print(
            encode(
                {
                    "mode": run.mode.value,
                    "money": "PAPER",
                    "experiment": experiment,
                    "performance": result,
                    "problem": problem,
                    "unfinished_day": today,
                    "unfinished_day_start_equity_usd": today_equity,
                    "equity_usd": latest.equity_usd,
                    "first_in_first_out_profit_usd": lots,
                    "average_cost_profit_usd": average,
                    "funding_paid_usd": latest.funding_paid_usd,
                    "perp_evidence": PERP_EVIDENCE if perps else None,
                    "note": PAST,
                }
            ).decode()
        )
        return 1 if result is None else 0
    lines = [f"PAPER {run.mode.value}, fake money only: {experiment}"]
    if perps:
        lines.insert(0, PERP_EVIDENCE)
    if result is None:
        lines.append(f"No performance figures: {problem}")
    else:
        lines += show_performance(result)
    if today_equity:
        change = latest.equity_usd / today_equity - 1
        lines.append(f"Unfinished   {today}: {change:+.2%}, not in the figures above")
    lines += [
        f"Funding      {money(latest.funding_paid_usd)} USD paid since the start, in all figures"
        if perps
        else f"Closed lots  {money(lots)} USD, first in first out with fees, since the start",
        f"Average cost {money(average)} USD realized, since the start",
        PAST,
    ]
    print("\n".join(lines))
    return 1 if result is None else 0


def utc_day(day: str, plus: int = 0) -> str:
    return (date.fromisoformat(day) + timedelta(days=plus)).isoformat()


def show_performance(r: PerformanceReport) -> list[str]:
    def share(value: float | Decimal | None) -> str:
        return "None" if value is None else f"{value:.2%}"

    def plain(value: float | Decimal | None) -> str:
        return "None" if value is None else f"{value:.2f}"

    return [
        f"Days         {r.first_day} to {r.last_day}, {r.days} complete",
        f"Return       {share(r.total_return)} in total, {share(r.annual_return)} per year",
        f"Volatility   {share(r.annual_volatility)} per year",
        f"Sharpe       {plain(r.sharpe)}, with a risk-free rate of zero",
        f"Losses       largest drawdown {share(r.max_drawdown)}, worst day {share(r.worst_day)}",
        f"Exposure     {share(r.exposure_share)} of days, turnover"
        f" {plain(r.turnover_per_year)} per year",
        f"Trades       {r.trade_count}, maker share {share(r.maker_share)}",
        f"Costs        fees {money(r.fees_usd)} USD, slippage {money(r.slippage_usd)} USD,"
        f" {share(r.cost_share_of_gross_profit)} of gross profit",
        f"Cost check   {plain(r.average_cost_bps)} bps, modelled {plain(r.modelled_cost_bps)} bps,"
        f" ratio {plain(r.cost_ratio)}",
        *(f"Warning      {text}" for text in r.warnings),
    ]


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mode", type=ExecutionMode, choices=MODES, default="PAPER_SIM")
    common.add_argument("--config", type=Path, help="use this file as the second layer")
    common.add_argument("--model", default="", help="a model of the lab, for config/model.toml")
    top = argparse.ArgumentParser(prog="sq", description="Paper trading. Fake money only.")
    commands = top.add_subparsers(dest="command", required=True)
    commands.add_parser("run", parents=[common], help="run until SIGINT or SIGTERM")
    status = commands.add_parser("status", parents=[common], help="show the running core")
    status.add_argument("--json", action="store_true")
    commands.add_parser("watch", parents=[common], help="live status with safety keys")
    for name, command in COMMANDS.items():
        item = commands.add_parser(name, parents=[common], help=command.value)
        item.add_argument("--reason", required=True)
        if name == "flatten-all":
            item.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    load = commands.add_parser("import-history", parents=[common], help="import a Kraken archive")
    load.add_argument("--archive", type=Path, help="for Kraken; Coinbase candles are downloaded")
    load.add_argument("--csv", help="file name inside the archive")
    find = commands.add_parser("find-coins", parents=[common], help="write config/coins.toml")
    find.add_argument("--archive", type=Path, required=True, help="Kraken's full OHLCVT zip")
    build = commands.add_parser("build-daily", parents=[common], help="daily bars for models")
    build.add_argument("--archive", type=Path, required=True, help="Kraken's full OHLCVT zip")
    build.add_argument("--workers", type=int, default=6)
    commands.add_parser("import-binance", parents=[common], help="daily bars, for learning only")
    commands.add_parser("import-binance-us", parents=[common], help="daily bars for the lab")
    days = commands.add_parser("update-days", parents=[common], help="new days for the paper bot")
    days.add_argument("--to", dest="own", type=Path, required=True, help="the folder of the bot")
    commands.add_parser("backup", parents=[common], help="export yesterday and copy the ledger")
    commands.add_parser("alert-check", parents=[common], help="tell a person if the core stopped")
    commands.add_parser("restore-check", parents=[common], help="prove that backups restore")
    figures = commands.add_parser("report", parents=[common], help="returns, losses and costs")
    figures.add_argument("--from", dest="first", type=utc_day, help="first day, YYYY-MM-DD")
    figures.add_argument("--to", dest="last", type=utc_day, help="last day, YYYY-MM-DD")
    figures.add_argument("--json", action="store_true")
    check = commands.add_parser("check-history", parents=[common], help="compare with Kraken")
    for item in (load, check):
        item.add_argument("--instrument", required=True)
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "run":
            check_boot(args.mode, os.environ)
            if args.mode is ExecutionMode.BACKTEST:
                raise BootRefused("the core does not run backtests: use python -m lab")
        config = of_model(read_config(args.mode, args.config), args.model)
    except (BootRefused, ValueError, OSError) as error:
        print(f"Start refused: {error}", file=sys.stderr)
        return EXIT_CONFIG
    if args.command in ("import-history", "check-history"):
        return history(args, config)
    if args.command == "find-coins":
        from bot.coins import find_coins

        return find_coins(args.archive)
    if args.command in ("build-daily", "import-binance", "import-binance-us"):
        from bot.daily import build_daily, import_binance, import_binance_us

        market = Path(config.paths.market_data_dir)
        if args.command == "import-binance":
            return import_binance(market, SystemClock().now_ns())
        if args.command == "import-binance-us":
            return import_binance_us(market, SystemClock().now_ns())
        return build_daily(market, args.archive, args.workers)
    if args.command == "update-days":
        from bot.daily import update_days

        return update_days(args.own, ROOT / "var" / "market", SystemClock().now_ns())
    if args.command in ("backup", "restore-check"):
        return backup(args, config)
    if args.command == "alert-check":
        return alert_check(config)
    if args.command == "report":
        return report(args, config)
    if args.command == "watch":
        from bot.tui import run_tui

        return run_tui(Path(config.paths.control_socket))
    return run(config) if args.command == "run" else talk(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
