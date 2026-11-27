# coding=utf-8
"""兼容入口：计算并保存原始因子、原始IC与覆盖统计，等同Step2。

Step3单独读取原始缓存做中性化，不会重新计算因子公式。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.step2_compute_and_evaluate import main


if __name__ == '__main__':
    main()
