# coding=utf-8
"""
本地回测结果分析：净值曲线、回撤、分年统计
用法: python scripts/extra_local_report.py <run_dir>
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

if len(sys.argv) != 2:
    raise SystemExit("用法：python scripts/report_goldminer_run.py <run_dir>")
RUN_DIR = sys.argv[1]
INITIAL_CASH = 5e7

# 加载数据
df = pd.read_csv(os.path.join(RUN_DIR, 'daily_equity.csv'))
df['date'] = pd.to_datetime(df['date'])
df['nav'] = df['nav'].astype(float)
df['market_value'] = df['market_value'].astype(float)
df['cum_ret'] = df['nav'] / INITIAL_CASH - 1
df['peak'] = df['nav'].cummax()
df['drawdown'] = (df['nav'] - df['peak']) / df['peak']
df['invested'] = df['market_value'] / df['nav']
df['daily_ret'] = df['nav'].pct_change()

with open(os.path.join(RUN_DIR, 'engine_metrics.json'), 'r', encoding='utf-8') as f:
    engine = json.load(f)

# 分年统计
df['year'] = df['date'].dt.year
yearly = []
for year, g in df.groupby('year'):
    start_nav = g['nav'].iloc[0]
    end_nav = g['nav'].iloc[-1]
    ret = end_nav / start_nav - 1
    dd = g['drawdown'].min()
    vol = g['daily_ret'].std() * np.sqrt(244)
    sharpe = (ret / vol) if vol > 0 else 0
    yearly.append({'year': year, 'return': ret, 'max_dd': dd, 'vol': vol, 'sharpe': sharpe, 'days': len(g)})

# 绘图
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, gridspec_kw={'height_ratios': [2, 2, 1]})

# 1. 净值
ax1 = axes[0]
ax1.plot(df['date'], df['nav'] / INITIAL_CASH, color='#1a73e8', linewidth=1.2, label='NAV')
ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
ax1.set_ylabel('Net Value', fontsize=12)
ax1.set_title('Multifactor Rotation Backtest (Local)', fontsize=14, fontweight='bold')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)

# 2. 累计收益
ax2 = axes[1]
ax2.fill_between(df['date'], 0, df['cum_ret'] * 100, where=df['cum_ret'] >= 0, color='#2e7d32', alpha=0.3)
ax2.fill_between(df['date'], 0, df['cum_ret'] * 100, where=df['cum_ret'] < 0, color='#d32f2f', alpha=0.3)
ax2.plot(df['date'], df['cum_ret'] * 100, color='#1a73e8', linewidth=1.2)
ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax2.set_ylabel('Cumulative Return (%)', fontsize=12)
ax2.grid(True, alpha=0.3)

# 3. 回撤
ax3 = axes[2]
ax3.fill_between(df['date'], df['drawdown'] * 100, 0, color='#d32f2f', alpha=0.4)
ax3.plot(df['date'], df['drawdown'] * 100, color='#d32f2f', linewidth=0.8)
ax3.set_ylabel('Drawdown (%)', fontsize=12)
ax3.set_xlabel('Date', fontsize=12)
ax3.grid(True, alpha=0.3)

max_dd = df['drawdown'].min() * 100
max_dd_date = df.loc[df['drawdown'].idxmin(), 'date']
ax3.annotate(f'Max DD: {max_dd:.1f}%', xy=(max_dd_date, max_dd),
             xytext=(30, -20), textcoords='offset points', fontsize=11,
             color='#d32f2f', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#d32f2f'))

ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.xticks(rotation=45)

# 统计文本
final_ret = df['cum_ret'].iloc[-1]
n_years = len(df) / 244
ann_ret = (1 + final_ret) ** (1 / n_years) - 1
ann_vol = df['daily_ret'].std() * np.sqrt(244)
sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
win_rate = (df['daily_ret'] > 0).mean()

stats_text = f'Total: {final_ret:+.2%}  |  Ann Ret: {ann_ret:+.2%}  |  Ann Vol: {ann_vol:.2%}  |  Sharpe: {sharpe:.2f}  |  Max DD: {max_dd:.2%}  |  Win: {win_rate:.1%}  |  Days: {len(df)}'
fig.text(0.5, 0.01, stats_text, ha='center', fontsize=10, style='italic',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout(rect=[0, 0.03, 1, 1])
out_png = os.path.join(RUN_DIR, 'local_report.png')
plt.savefig(out_png, dpi=150, bbox_inches='tight')
print(f'Chart saved: {out_png}')

# 打印统计
print()
print('=' * 70)
print('=== 本地回测结果（来自 daily_equity.csv）===')
print('=' * 70)
print(f'运行目录: {RUN_DIR}')
print(f'日期范围: {df["date"].iloc[0].strftime("%Y-%m-%d")} ~ {df["date"].iloc[-1].strftime("%Y-%m-%d")}')
print(f'交易日数: {len(df)}')
print(f'初始资金: {INITIAL_CASH:,.0f}')
print(f'期末净值: {df["nav"].iloc[-1]:,.2f}')
print(f'累计收益: {final_ret:+.2%}')
print(f'年化收益: {ann_ret:+.2%}')
print(f'年化波动: {ann_vol:.2%}')
print(f'夏普比率: {sharpe:.2f}')
print(f'最大回撤: {max_dd:.2%}')
print(f'日胜率: {win_rate:.1%}')
print(f'平均仓位: {df["invested"].mean():.1%}')
print(f'平均持仓: {df["position_count"].mean():.0f}只')
print()
print('=== 分年统计 ===')
print('{:>6s} | {:>10s} | {:>10s} | {:>8s} | {:>8s} | {:>6s}'.format('年份', '收益', '最大回撤', '波动', '夏普', '天数'))
print('-' * 70)
for y in yearly:
    print('{:>6d} | {:>+10.2%} | {:>10.2%} | {:>8.2%} | {:>8.2f} | {:>6d}'.format(
        y['year'], y['return'], y['max_dd'], y['vol'], y['sharpe'], y['days']))

print()
print('=== 引擎指标（engine_metrics.json）===')
for k, v in engine.items():
    print(f'  {k}: {v}')
