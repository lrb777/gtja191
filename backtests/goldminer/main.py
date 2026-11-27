# coding=utf-8
"""掘金日线：T 日收盘冻结信号，T+1 09:30 开盘买入，T+5 14:55 收盘清仓。

只负责交易和打印日志，不再写 plan/events、不再做审计，也不跑固定三股票验证。
日志格式：
    2024-10-11: 开盘价批量买入198只, 单票目标金额309,193元
    2024-10-17: 收盘清仓207只
回测结束后打印绩效指标。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import string
import sys
from datetime import datetime, time
from pathlib import Path

from gm import api as gm


STRATEGY_ID = "cfb5661b-e86e-11f1-bb90-60189562a247"
TOKEN = os.environ.get("GM_TOKEN", "")
_local_settings_path = Path(__file__).with_name("local_settings.json")
if not TOKEN and _local_settings_path.is_file():
    TOKEN = json.loads(_local_settings_path.read_text(encoding="utf-8-sig")).get("GM_TOKEN", "")
SIGNALS_DIR = r"output\goldminer_multifactor\signals_rotate_top5_corr1_aligned_top400_iclinear"
PROJECT_ROOT = r"E:\gtja191"
MAX_SIGNAL_PERIODS = None  # None=全部；改成 2 可只跑前两期
SIGNAL_INITIAL_CASH = 50_000_000
INVESTED_FRACTION = 0.99
SIGNAL_EXCHANGES = ("SHSE", "SZSE")
COMMISSION_RATE = 0.0003
SLIPPAGE_RATE = 0.001
CLOCK = "SHSE.000905"


def load_signal_cycles(folder, max_periods=None):
    """读取冻结信号，校验 manifest/schedules/calendar，返回交易日和持仓周期。"""
    folder = Path(folder)
    if max_periods is not None and (type(max_periods) is not int or max_periods < 1):
        raise ValueError("max_periods 须为正整数，或使用 None 回放全部信号")

    def rows(filename, required):
        with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            if set(required) - set(columns) or len(set(columns)) != len(columns):
                raise ValueError(f"{filename} 缺少必需列或表头重复")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{filename} 第 {reader.line_num} 行列数不符")
                yield row

    manifest_path = folder / "manifest.json"
    manifest = {}
    file_records = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json 不是有效对象")
        if "holding_period_days" in manifest and manifest["holding_period_days"] != 5:
            raise ValueError("信号不是五交易日持仓")
        if "frequency" in manifest and manifest["frequency"] != "1d":
            raise ValueError("信号频率不是日线")
        if "files" in manifest:
            file_records = manifest["files"]
            if not isinstance(file_records, dict):
                raise ValueError("manifest.json 的 files 格式有误")
            for filename in ("calendar.csv", "schedules.csv", "targets.csv"):
                record = file_records.get(filename)
                expected = record.get("sha256") if isinstance(record, dict) else record
                if not isinstance(expected, str) or not re.fullmatch("[0-9a-fA-F]{64}", expected):
                    raise ValueError(f"manifest.json 缺少有效的 {filename} SHA-256")
                digest = hashlib.sha256()
                with (folder / filename).open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != expected.lower():
                    raise ValueError(f"{filename} 的 SHA-256 与 manifest.json 不符")

    days = [row["date"] for row in rows("calendar.csv", ("date",))]
    if not days or days != sorted(set(days)):
        raise ValueError("calendar.csv 须含严格升序且不重复的交易日")
    for day in days:
        if datetime.strptime(day, "%Y-%m-%d").date().isoformat() != day:
            raise ValueError(f"calendar.csv 日期格式不正确 {day}")
    day_index = {day: index for index, day in enumerate(days)}
    schedules = {}
    cycles = []
    source_fields = ("signal_date", "entry_date", "exit_date")
    for row in rows("schedules.csv", ("period_id", "target_count", *source_fields)):
        period = int(row["period_id"])
        target_count = int(row["target_count"])
        candidate_count = int(row["candidate_count"]) if row.get("candidate_count") else None
        if period < 1 or period in schedules or target_count < 1:
            raise ValueError(f"无效期数或目标数量 {period}")
        if candidate_count is not None and candidate_count < target_count:
            raise ValueError(f"第 {period} 期候选数量少于目标持仓数")
        signal = row["signal_date"]
        index = day_index.get(signal, -1)
        if index < 0 or index + 6 >= len(days):
            raise ValueError(f"第 {period} 期日历缺少信号日或 T+6 观察日")
        entry, after_entry, exit_day, next_open = (days[index + offset]
                                                   for offset in (1, 2, 5, 6))
        explicit_exit = row.get("exit_order_date")
        valid_exit_labels = (exit_day, next_open) if explicit_exit == exit_day else (exit_day,)
        if (row["entry_date"] != entry or row["exit_date"] not in valid_exit_labels
                or (explicit_exit and explicit_exit != exit_day)):
            raise ValueError(f"第 {period} 期交易日不符合 T+1 开盘、T+5 收盘")
        if cycles and signal < cycles[-1]["exit"]:
            raise ValueError(f"第 {period} 期顺序错误或与上一期重叠")
        schedules[period] = row
        cycles.append({"period": period, "signal": signal, "entry": entry,
                       "after_entry": after_entry, "exit": exit_day, "next_open": next_open,
                       "target_count": target_count, "factor": row.get("factor")})
    if not cycles:
        raise ValueError("schedules.csv 没有信号")

    by_period = {period: {} for period in schedules}
    seen_symbols = {period: set() for period in schedules}
    for row in rows("targets.csv", ("period_id", "symbol", "rank", *source_fields)):
        period = int(row["period_id"])
        schedule = schedules.get(period)
        if schedule is None or any(row[field] != schedule[field] for field in source_fields):
            raise ValueError(f"第 {period} 期候选日期与调仓表不一致")
        if schedule.get("factor") and row.get("factor") != schedule["factor"]:
            raise ValueError(f"第 {period} 期候选因子与调仓表不一致")
        rank, symbol = int(row["rank"]), row["symbol"]
        ranked, symbols = by_period[period], seen_symbols[period]
        if not re.fullmatch(r"(?:SHSE|SZSE|BJSE)\.[0-9]{6}", symbol):
            raise ValueError(f"第 {period} 期非法掘金股票代码 {symbol!r}")
        if rank < 1 or rank in ranked or symbol in symbols:
            raise ValueError(f"第 {period} 期排名无效或排名、股票代码重复")
        ranked[rank] = symbol
        symbols.add(symbol)

    for cycle in cycles:
        period = cycle["period"]
        ranked = by_period[period]
        expected_count = schedules[period].get("candidate_count")
        if (len(ranked) < cycle["target_count"]
                or (expected_count and len(ranked) != int(expected_count))):
            raise ValueError(f"第 {period} 期候选数量与调仓表不符")
        if max(ranked) != len(ranked):
            raise ValueError(f"第 {period} 期排名须从 1 连续编号")
        cycle["candidates"] = [ranked[rank] for rank in range(1, len(ranked) + 1)]

    counts = {"calendar.csv": ("calendar_row_count", len(days)),
              "schedules.csv": ("period_count", len(cycles)),
              "targets.csv": ("target_row_count", sum(map(len, by_period.values())))}
    for filename, (key, count) in counts.items():
        record = file_records.get(filename)
        if ((key in manifest and manifest[key] != count)
                or (isinstance(record, dict) and "rows" in record and record["rows"] != count)):
            raise ValueError(f"{filename} 行数与 manifest.json 不符")

    selected = cycles[:max_periods]
    return days[day_index[selected[0]["signal"]]:day_index[selected[-1]["next_open"]] + 1], selected


def signal_folder():
    path = Path(SIGNALS_DIR)
    if path.is_absolute():
        return path.resolve()
    if PROJECT_ROOT:
        return (Path(PROJECT_ROOT) / path).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "settings.py").is_file() and (parent / path).is_dir():
            return (parent / path).resolve()
    matches = []
    if os.name == "nt":
        for drive in string.ascii_uppercase:
            candidate = Path(f"{drive}:/中山证券quant/gtja191") / path
            try:
                if candidate.is_dir():
                    matches.append(candidate.resolve())
            except OSError:
                continue
    if len(matches) != 1:
        raise ValueError("请在 PROJECT_ROOT 或 SIGNALS_DIR 中指定唯一的信号目录")
    return matches[0]


def _share_count(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if math.isfinite(number) and number >= 0 and number.is_integer() else None


def stock_sellable_volume(position):
    """Backtest T+1 sellable shares, excluding outstanding sell-order freezes.

    available includes available_today. available_now is live-only and can be
    a default zero in backtests, so it is deliberately not used here.
    """
    total = _share_count(position.get("volume"))
    if not total:
        return 0
    limits = [total]
    available = _share_count(position.get("available"))
    available_today = _share_count(position.get("available_today"))
    if available is not None and available_today is not None:
        limits.append(available - available_today)
    today = _share_count(position.get("volume_today"))
    frozen = _share_count(position.get("order_frozen"))
    frozen_today = _share_count(position.get("order_frozen_today"))
    if all(value is not None for value in (today, frozen, frozen_today)):
        limits.append(total - today - max(0, frozen - frozen_today))
    return max(0, min(limits)) if len(limits) > 1 else 0


def _log_sell_quantities(day, symbol, total, sellable, position):
    if sellable < total:
        print(f"{day}: 卖出数量 {symbol} 持仓{total}，可卖{sellable}，保留{total - sellable}"
              f"（available={position.get('available')}，available_today={position.get('available_today')}，"
              f"volume_today={position.get('volume_today')}，order_frozen={position.get('order_frozen')}）",
              flush=True)


def snapshot(ctx):
    account = ctx.account()
    positions = {p["symbol"]: dict(p) for p in account.positions()
                 if (_share_count(p.get("volume")) or 0) > 0}
    holdings = {symbol: int(p["volume"]) for symbol, p in positions.items()}
    sellable = {symbol: stock_sellable_volume(p) for symbol, p in positions.items()}
    return {"holdings": holdings, "sellable_holdings": sellable,
            "position_quantities": positions,
            "available": float(account.cash["available"]),
            "balance": float(account.cash["balance"])}


def load_flags(path):
    path = Path(path)
    if not path.is_file():
        return {}
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            packed = (int(row["is_suspended"])
                      | (int(row["is_st"]) << 1)
                      | (int(row["limit_status"]) << 2)
                      | (int(row["is_open_limit"]) << 6))
            bucket = result.get(row["date"])
            if bucket is None:
                bucket = {}
                result[row["date"]] = bucket
            bucket[row["symbol"]] = packed
    return result


def entry_tradable(flags, day, symbol):
    if not flags:
        return True  # old signals without flags
    row = flags.get(day, {}).get(symbol)
    if row is None:
        return False
    return not (row & 1 or (row >> 1) & 1 or (row >> 6) & 1)


def exit_tradable(flags, day, symbol):
    if not flags:
        return True  # old signals without flags
    row = flags.get(day, {}).get(symbol)
    if row is None:
        return False
    return not (row & 1) and ((row >> 2) & 15) not in (5, 6)


def init(context):
    if not context.is_backtest_model():
        raise RuntimeError("此脚本只允许掘金回测模式")
    if not SIGNALS_DIR:
        raise ValueError("请设置 SIGNALS_DIR")
    folder = signal_folder()
    days, cycles = load_signal_cycles(folder, MAX_SIGNAL_PERIODS)
    context.entry_flags = load_flags(folder / "entry_flags.csv")
    context.exit_flags = load_flags(folder / "exit_flags.csv")
    context.probe_cycles = cycles
    context.probe_calendar = days
    context.signal_days = {c["signal"]: c for c in cycles}
    context.entry_days = {c["entry"]: c for c in cycles}
    context.exit_days = {c["exit"]: c for c in cycles}
    context.signal_targets = {}
    context._submitted_close_days = set()

    gm.subscribe(symbols=CLOCK, frequency="1d", count=0, wait_group=False)
    gm.schedule(schedule_func=submit_open, date_rule="1d", time_rule="09:30:00")
    gm.schedule(schedule_func=submit_close_sells, date_rule="1d", time_rule="14:55:00")
    print("信号加载完成: {}期, 每期{}~{}只, 买入{} ~ {}, 最后清仓{}".format(
        len(cycles), min(c["target_count"] for c in cycles),
        max(c["target_count"] for c in cycles),
        cycles[0]["entry"], cycles[-1]["entry"], cycles[-1]["exit"]), flush=True)


def quote_prices(day, symbols, field, cutoff="23:59:59", require_volume=False):
    fields = "symbol,eob," + field + (",volume" if require_volume else "")
    result = {}
    for offset in range(0, len(symbols), 100):
        batch = set(symbols[offset:offset + 100])
        bars = gm.history(symbol=",".join(sorted(batch)), frequency="1d",
                          start_time=day + " 00:00:00", end_time=day + " " + cutoff,
                          fields=fields, adjust=gm.ADJUST_NONE, fill_missing=None,
                          skip_suspended=False, df=False)
        for bar in bars:
            eob = str(bar["eob"])
            if bar["symbol"] not in batch or eob[:10] != day:
                continue
            if field == "close" and len(eob) >= 19 and eob[11:19] > cutoff:
                continue
            price = float(bar.get(field) or 0)
            volume = float(bar.get("volume") or 0)
            if (math.isfinite(price) and price > 0
                    and (not require_volume or (math.isfinite(volume) and volume > 0))):
                if bar["symbol"] in result:
                    raise ValueError(f"重复日线报价 {day} {bar['symbol']}")
                result[bar["symbol"]] = price
    return result


def slipped_price(raw_price, side):
    if raw_price is None:
        return None
    return raw_price * (1 + SLIPPAGE_RATE if side == 1 else 1 - SLIPPAGE_RATE)


def issue(ctx, cycle, leg, symbol, volume, limit=None):
    buy = leg == "entry"
    try:
        orders = gm.order_volume(
            symbol=symbol, volume=volume,
            side=gm.OrderSide_Buy if buy else gm.OrderSide_Sell,
            order_type=gm.OrderType_Market if limit is None else gm.OrderType_Limit,
            position_effect=gm.PositionEffect_Open if buy else gm.PositionEffect_Close,
            price=0 if limit is None else limit,
        )
        if not orders:
            print(f"{ctx.now.strftime('%Y-%m-%d')}: 委托未返回 {symbol}", flush=True)
        return any(int(order.get("status", 0)) not in (5, 8, 12) for order in (orders or []))
    except Exception as exc:
        print(f"{ctx.now.strftime('%Y-%m-%d')}: 下单异常 {symbol} {type(exc).__name__}", flush=True)
        return False


def submit_open(ctx):
    day = str(ctx.now)[:10]
    cycle = ctx.entry_days.get(day)
    if not cycle:
        return
    if not time(9, 30) <= ctx.now.time().replace(tzinfo=None) < time(9, 31):
        print(f"{day}: 早盘回调时间异常 {ctx.now}", flush=True)
        return
    submit_signal_buys(ctx, cycle, snapshot(ctx))


def freeze_signal(ctx, cycle):
    candidates = [s for s in cycle["candidates"] if s.partition(".")[0] in SIGNAL_EXCHANGES]
    cutoff = ctx.now.strftime("%H:%M:%S")
    closes = quote_prices(cycle["signal"], candidates, "close", cutoff, require_volume=True)
    selected = [s for s in candidates if s in closes][:cycle["target_count"]]
    ctx.signal_targets[cycle["period"]] = selected
    if not selected:
        print(f"{cycle['signal']}: 信号日没有可用行情", flush=True)


def share_quantity(symbol, budget, open_price):
    unit_cost = slipped_price(open_price, 1) * (1 + COMMISSION_RATE)
    volume = math.floor(budget / unit_cost)
    if symbol.startswith(("SHSE.688", "SHSE.689")):
        return volume if volume >= 200 else 0
    return volume // 100 * 100


def submit_signal_buys(ctx, cycle, before):
    period = cycle["period"]
    selected = ctx.signal_targets.get(period)
    if not selected:
        print(f"{cycle['signal']}: 未找到已冻结的本期股票名单", flush=True)
        return
    opens = quote_prices(cycle["entry"], selected, "open")
    per_stock = max(0.0, before["available"]) * INVESTED_FRACTION / cycle["target_count"]
    planned = []
    filtered = 0
    for symbol in selected:
        # Special-status filter comes first: it must apply even when there is
        # no usable open price for that symbol.
        if not entry_tradable(getattr(ctx, "entry_flags", {}), cycle["entry"], symbol):
            filtered += 1
            continue
        if symbol not in opens:
            continue
        quantity = share_quantity(symbol, per_stock, opens[symbol])
        if quantity:
            planned.append((symbol, quantity, opens[symbol]))
    print("{}: 开盘价批量买入{}只, 单票目标金额{:,.0f}元".format(
        cycle["entry"], len(planned), per_stock), flush=True)
    if filtered:
        print(f"{cycle['entry']}: 入场过滤{filtered}只（ST/停牌/开盘涨跌停/无flags）", flush=True)
    for symbol, quantity, price in planned:
        issue(ctx, cycle, "entry", symbol, quantity, limit=price)


def submit_signal_exits(ctx, cycle, holdings, sellable_holdings=None, position_quantities=None):
    if sellable_holdings is None:
        before = snapshot(ctx)
        sellable_holdings = before["sellable_holdings"]
        position_quantities = before["position_quantities"]
    position_quantities = position_quantities or {}
    attempted = 0
    skipped = []
    missing = 0
    blocked = 0
    unavailable = 0
    flags = getattr(ctx, "exit_flags", {})
    day_flags = flags.get(cycle["exit"], {})
    for symbol, volume in holdings.items():
        if symbol not in day_flags:
            missing += 1
            skipped.append(symbol)
            continue
        if not exit_tradable(flags, cycle["exit"], symbol):
            blocked += 1
            skipped.append(symbol)
            continue
        quantity = min(volume, sellable_holdings.get(symbol, 0))
        _log_sell_quantities(cycle["exit"], symbol, volume, quantity,
                             position_quantities.get(symbol, {}))
        if quantity <= 0:
            unavailable += 1
            skipped.append(symbol)
            continue
        # Sell the entire sellable quantity, including legitimate odd lots.
        if issue(ctx, cycle, "exit", symbol, quantity):
            attempted += 1
    if skipped:
        print(f"{cycle['exit']}: 跳过卖出{len(skipped)}只"
              f"（停牌/跌停{blocked}，无flags{missing}，无可卖数量{unavailable}）", flush=True)
    return attempted, skipped


def submit_close_sells(ctx):
    day = str(ctx.now)[:10]
    cycle = ctx.exit_days.get(day)
    if not cycle:
        return
    submitted_days = getattr(ctx, "_submitted_close_days", set())
    if day in submitted_days:
        return
    before = snapshot(ctx)
    holdings = before["holdings"]
    if not holdings:
        return
    ctx._submitted_close_days = submitted_days
    submitted_days.add(day)
    attempted, skipped = submit_signal_exits(
        ctx, cycle, holdings, before["sellable_holdings"], before["position_quantities"])
    print(f"{day}: 收盘卖出委托{attempted}只", flush=True)


def on_bar(context, bars):
    day = str(context.now)[:10]
    if not any(b["symbol"] == CLOCK and str(b["eob"])[:10] == day for b in bars):
        return
    if context.now.hour < 15:
        print(f"{day}: 日线回调早于收盘 {context.now}", flush=True)
        return
    cycle = context.signal_days.get(day)
    if cycle:
        freeze_signal(context, cycle)


def on_order_status(context, order):
    status = int(order.get("status", 0))
    if status in (5, 8, 12):
        print("{}: 委托异常 {} status={} {}".format(
            context.now.strftime("%Y-%m-%d"), order.get("symbol", ""), status,
            order.get("ord_rej_reason_detail", "")), flush=True)


def on_execution_report(context, execrpt):
    return


def on_backtest_finished(context, indicator):
    indicator = indicator or {}
    print("*" * 50)
    print("回测完成，绩效指标：")
    print("  累计收益率: {:,.2%}".format(indicator.get("pnl_ratio", 0)))
    print("  年化收益率: {:,.2%}".format(indicator.get("pnl_ratio_annual", 0)))
    print("  夏普比率:   {:.4f}".format(indicator.get("sharp_ratio", 0)))
    print("  最大回撤:   {:,.2%}".format(indicator.get("max_drawdown", 0)))
    print("  胜率:       {:,.2%}".format(indicator.get("win_ratio", 0)))
    print("  开仓/平仓:  {} / {}".format(indicator.get("open_count", 0),
                                        indicator.get("close_count", 0)))


def terminal_args(argv):
    credentials = {"--token", "--apitoken", "--strategy_id", "--serv_addr"}
    controlled = {"--mode", "--filename"}
    result = [argv[0]]
    i = 1
    while i < len(argv):
        option, sep, _ = argv[i].partition("=")
        keep = option in credentials
        if not keep and option not in controlled and not option.startswith("--backtest_"):
            raise SystemExit("收到无法识别的终端参数")
        size = 1 if sep else 2
        if i + size > len(argv) or (not sep and argv[i + 1].startswith("--")):
            raise SystemExit("终端参数缺少值")
        if keep:
            result.extend(argv[i:i + size])
        i += size
    return result


if __name__ == "__main__":
    if Path(__file__).name != "main.py":
        raise SystemExit("请将脚本保存为掘金策略目录中的 main.py")
    sys.argv[:] = terminal_args(sys.argv)
    if not SIGNALS_DIR:
        raise SystemExit("请设置 SIGNALS_DIR")
    calendar, _ = load_signal_cycles(signal_folder(), MAX_SIGNAL_PERIODS)
    start_date, end_date = calendar[0], calendar[-1]
    gm.run(
        strategy_id=os.environ.get("GM_STRATEGY_ID") or STRATEGY_ID,
        filename="main.py",
        mode=gm.MODE_BACKTEST,
        token=os.environ.get("GM_TOKEN") or TOKEN,
        backtest_start_time=start_date + " 09:00:00",
        backtest_end_time=end_date + " 23:00:00",
        backtest_adjust=gm.ADJUST_NONE,
        backtest_initial_cash=SIGNAL_INITIAL_CASH,
        backtest_commission_ratio=COMMISSION_RATE,
        backtest_slippage_ratio=SLIPPAGE_RATE,
        backtest_match_mode=1,
        backtest_transaction_ratio=1.0,
        backtest_intraday=0,
    )
