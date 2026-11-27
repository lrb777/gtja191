# coding=utf-8
"""掘金日线：执行 style-neutral 多因子目标权重。

信号包由 step6_style_neutral_multifactor_weights.py 生成：
- weights.csv：每个调仓期的目标权重
- schedules.csv：信号日、T+1 开盘买入日、T+5 14:55 清仓日
- calendar.csv：交易日
- entry_flags.csv / exit_flags.csv：入场、离场交易状态

回测按周期持有：T+1 09:30 开盘买入，T+5 14:55 清仓；不在持有期内调仓。
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import string
import sys
from datetime import datetime, time
from pathlib import Path

from gm import api as gm


STRATEGY_ID = "3e2f1c91-dbdc-11f1-85fc-c4efbbe4d835"
TOKEN = os.environ.get("GM_TOKEN", "")
_local_settings_path = Path(__file__).with_name("local_settings.json")
if not TOKEN and _local_settings_path.is_file():
    TOKEN = json.loads(_local_settings_path.read_text(encoding="utf-8-sig")).get("GM_TOKEN", "")
SIGNALS_DIR = "output/style_neutral_multifactor/research/baseline_v1/04_weights_lasso"
PROJECT_ROOT = r"E:\gtja191"
MAX_SIGNAL_PERIODS = None
SIGNAL_INITIAL_CASH = 50_000_000
INVESTED_FRACTION = 0.99
SIGNAL_EXCHANGES = ("SHSE", "SZSE")
COMMISSION_RATE = 0.0003
SLIPPAGE_RATE = 0.001
CLOCK = "SHSE.000905"


def load_weight_bundle(folder, max_periods=None):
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
                    raise ValueError(f"{filename} 第 {reader.line_num} 行列数不齐")
                yield row

    manifest = {}
    manifest_path = folder / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))

    days = [row["date"] for row in rows("calendar.csv", ("date",))]
    if not days or days != sorted(set(days)):
        raise ValueError("calendar.csv 须含严格升序且不重复的交易日")
    day_index = {day: index for index, day in enumerate(days)}

    schedules = {}
    cycles = []
    schedule_fields = ("period_id", "signal_date", "entry_date",
                       "exit_order_date", "exit_date", "target_count")
    for row in rows("schedules.csv", schedule_fields):
        period = int(row["period_id"])
        target_count = int(row["target_count"])
        if period < 1 or period in schedules or target_count < 1:
            raise ValueError(f"无效期数或目标数量: {period}")
        signal = row["signal_date"]
        index = day_index.get(signal, -1)
        if index < 0 or index + 6 >= len(days):
            raise ValueError(f"第 {period} 期日历缺少信号日或 T+6 观察日")
        entry, exit_order, exit_date = days[index + 1], days[index + 5], days[index + 6]
        if (row["entry_date"] != entry or row["exit_order_date"] != exit_order
                or row["exit_date"] != exit_date):
            raise ValueError(f"第 {period} 期交易日不符合 T+1 开盘、T+5 清仓")
        if cycles and signal < cycles[-1]["exit_order"]:
            raise ValueError(f"第 {period} 期顺序错误或与上一期重叠")
        schedules[period] = row
        cycles.append({
            "period": period,
            "signal": signal,
            "entry": entry,
            "exit_order": exit_order,
            "exit_date": exit_date,
            "target_count": target_count,
            "factor": row.get("factor"),
        })
    if not cycles:
        raise ValueError("schedules.csv 没有信号")

    by_period = {period: {} for period in schedules}
    weight_fields = ("period_id", "date", "entry_date", "exit_order_date",
                     "exit_date", "symbol", "weight")
    max_weight = float(manifest.get("max_weight", 1.0))
    for row in rows("weights.csv", weight_fields):
        period = int(row["period_id"])
        schedule = schedules.get(period)
        if schedule is None:
            raise ValueError(f"weights.csv 出现未知期数: {period}")
        for weight_field, schedule_field in (("date", "signal_date"),
                                             ("entry_date", "entry_date"),
                                             ("exit_order_date", "exit_order_date"),
                                             ("exit_date", "exit_date")):
            if row[weight_field] != schedule[schedule_field]:
                raise ValueError(f"第 {period} 期 weights.csv 日期与 schedules.csv 不一致")
        symbol = row["symbol"]
        if not re.fullmatch(r"(?:SHSE|SZSE|BJSE)\.[0-9]{6}", symbol):
            raise ValueError(f"第 {period} 期非法掘金股票代码: {symbol!r}")
        weight = float(row["weight"])
        if not math.isfinite(weight) or weight < 0 or weight > max_weight + 1e-12:
            raise ValueError(f"第 {period} 期权重非法: {symbol} {weight}")
        bucket = by_period[period]
        if symbol in bucket:
            raise ValueError(f"第 {period} 期股票代码重复: {symbol}")
        bucket[symbol] = weight

    weight_rows = 0
    for cycle in cycles:
        period = cycle["period"]
        weights = by_period[period]
        weight_rows += len(weights)
        if len(weights) != cycle["target_count"]:
            raise ValueError(f"第 {period} 期权重数量与 schedules.csv 不一致")
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"第 {period} 期权重合计不是 1: {total}")
        cycle["weights"] = weights

    if manifest.get("weight_rows") is not None and int(manifest["weight_rows"]) != weight_rows:
        raise ValueError("weights.csv 行数与 manifest.json 不一致")
    if manifest.get("first_weight_date") and manifest["first_weight_date"] != cycles[0]["signal"]:
        raise ValueError("首期信号日与 manifest.json 不一致")
    if manifest.get("last_weight_date") and manifest["last_weight_date"] != cycles[-1]["signal"]:
        raise ValueError("末期信号日与 manifest.json 不一致")

    selected = cycles[:max_periods]
    start = day_index[selected[0]["signal"]]
    end = day_index[selected[-1]["exit_date"]]
    return days[start:end + 1], selected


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


def load_flags(path, dates=None):
    path = Path(path)
    if not path.is_file():
        return {}
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if dates is not None and row["date"] not in dates:
                continue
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
        return True
    row = flags.get(day, {}).get(symbol)
    if row is None:
        return False
    return not (row & 1 or (row >> 1) & 1 or (row >> 6) & 1)


def exit_tradable(flags, day, symbol):
    if not flags:
        return True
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
    days, cycles = load_weight_bundle(folder, MAX_SIGNAL_PERIODS)
    entry_dates = {cycle["entry"] for cycle in cycles}
    exit_dates = {cycle["exit_order"] for cycle in cycles}
    context.entry_flags = load_flags(folder / "entry_flags.csv", entry_dates)
    context.exit_flags = load_flags(folder / "exit_flags.csv", exit_dates)
    context.probe_cycles = cycles
    context.probe_calendar = days
    context.entry_days = {cycle["entry"]: cycle for cycle in cycles}
    context.exit_days = {cycle["exit_order"]: cycle for cycle in cycles}
    context._submitted_close_days = set()

    gm.subscribe(symbols=CLOCK, frequency="1d", count=0, wait_group=False)
    gm.schedule(schedule_func=submit_open, date_rule="1d", time_rule="09:30:00")
    gm.schedule(schedule_func=submit_close_sells, date_rule="1d", time_rule="14:55:00")
    print("权重信号加载完成: {} 期, 每期 {}~{} 只, 买入 {} ~ {}, 最后清仓 {}".format(
        len(cycles), min(c["target_count"] for c in cycles),
        max(c["target_count"] for c in cycles),
        cycles[0]["entry"], cycles[-1]["entry"], cycles[-1]["exit_order"]), flush=True)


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


def share_quantity(symbol, budget, open_price):
    unit_cost = slipped_price(open_price, 1) * (1 + COMMISSION_RATE)
    if not math.isfinite(unit_cost) or unit_cost <= 0 or budget <= 0:
        return 0
    volume = math.floor(budget / unit_cost)
    if symbol.startswith(("SHSE.688", "SHSE.689")):
        return volume if volume >= 200 else 0
    return volume // 100 * 100


def submit_open(ctx):
    day = str(ctx.now)[:10]
    cycle = ctx.entry_days.get(day)
    if not cycle:
        return
    if not time(9, 30) <= ctx.now.time().replace(tzinfo=None) < time(9, 31):
        print(f"{day}: 早盘回调时间异常 {ctx.now}", flush=True)
        return
    before = snapshot(ctx)
    submit_weight_buys(ctx, cycle, before)


def submit_weight_buys(ctx, cycle, before):
    weights = cycle["weights"]
    selected = [s for s in weights if s.partition(".")[0] in SIGNAL_EXCHANGES]
    opens = quote_prices(cycle["entry"], selected, "open")
    total_budget = max(0.0, before["available"]) * INVESTED_FRACTION
    planned = []
    filtered = 0
    missing_price = 0
    for symbol in selected:
        if not entry_tradable(getattr(ctx, "entry_flags", {}), cycle["entry"], symbol):
            filtered += 1
            continue
        if symbol not in opens:
            missing_price += 1
            continue
        quantity = share_quantity(symbol, total_budget * weights[symbol], opens[symbol])
        if quantity:
            planned.append((symbol, quantity, opens[symbol]))
    print("{}: 目标买入{}只, 计划{}只, 目标仓位{:.2%}, 过滤{}只, 无开盘价{}只".format(
        cycle["entry"], cycle["target_count"], len(planned),
        sum(weights[s] for s, _, _ in planned) * INVESTED_FRACTION,
        filtered, missing_price), flush=True)
    for symbol, quantity, price in planned:
        issue(ctx, cycle, "entry", symbol, quantity, limit=price)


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
    attempted = 0
    skipped = []
    missing = 0
    blocked = 0
    unavailable = 0
    flags = getattr(ctx, "exit_flags", {})
    day_flags = flags.get(cycle["exit_order"], {})
    for symbol, volume in holdings.items():
        if symbol not in day_flags:
            missing += 1
            skipped.append(symbol)
            continue
        if not exit_tradable(flags, cycle["exit_order"], symbol):
            blocked += 1
            skipped.append(symbol)
            continue
        quantity = min(volume, before["sellable_holdings"].get(symbol, 0))
        _log_sell_quantities(cycle["exit_order"], symbol, volume, quantity,
                             before["position_quantities"].get(symbol, {}))
        if quantity <= 0:
            unavailable += 1
            skipped.append(symbol)
            continue
        # Sell the entire sellable quantity, including legitimate odd lots.
        if issue(ctx, cycle, "exit", symbol, quantity):
            attempted += 1
    if skipped:
        print(f"{cycle['exit_order']}: 跳过卖出{len(skipped)}只"
              f"（停牌/跌停{blocked}，无flags{missing}，无可卖数量{unavailable}）", flush=True)
    print(f"{day}: 收盘卖出委托{attempted}只", flush=True)


def on_bar(context, bars):
    return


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
    print("  开/平仓:    {} / {}".format(indicator.get("open_count", 0),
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


def option_value(argv, name):
    for index, arg in enumerate(argv):
        if arg == name and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith(name + "="):
            return arg.partition("=")[2]
    return None


if __name__ == "__main__":
    if Path(__file__).name != "main.py":
        raise SystemExit("请将脚本保存为掘金策略目录中的 main.py")
    sys.argv[:] = terminal_args(sys.argv)
    if not SIGNALS_DIR:
        raise SystemExit("请设置 SIGNALS_DIR")
    calendar, _ = load_weight_bundle(signal_folder(), MAX_SIGNAL_PERIODS)
    start_date, end_date = calendar[0], calendar[-1]
    gm.run(
        strategy_id=(os.environ.get("GM_STRATEGY_ID")
                     or option_value(sys.argv, "--strategy_id") or STRATEGY_ID),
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
