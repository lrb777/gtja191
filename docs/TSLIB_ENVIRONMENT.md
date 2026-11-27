# tslib 环境兼容记录

2026-11-11 已修复本机 `tslib` 的信号脚本依赖。Python 为 3.11.15，解释器位于 `C:\Users\INSATIABLE\anaconda3\envs\tslib\python.exe`。

## 报错原因

`numpy.dtype size changed, Expected 96 ... got 88` 出现在导入 pandas 阶段。该环境原为 NumPy 2.4.6、pandas 1.5.3，两者二进制不兼容；掘金 gm 3.0.192 在 Python 3.11 下还明确要求 NumPy < 2、pandas < 2。另有 PyArrow 26 在运行时要求 NumPy >= 2，故一起调整 Parquet 库。

| 依赖 | 信号运行所用版本 |
| --- | --- |
| NumPy | 1.26.4 |
| pandas | 1.5.3 |
| PyArrow | 19.0.1 |
| SciPy | 1.17.1（保留） |
| gm | 3.0.192（保留） |

项目新增 `constraints-tslib-py311.txt`。在对应 Python 3.11 环境修复或重新安装信号依赖时使用：

```powershell
python -m pip install -c constraints-tslib-py311.txt numpy pandas pyarrow
python -m pip check
python scripts/step6_all_factors_equal_weight_signals.py
```

约束文件需要在安装命令中显式通过 `-c` 使用，不会自动约束其他 pip 命令。约束中的 gm 只限定安装版本，不会自行安装掘金 SDK。避免在此环境单独升级 NumPy 或 pandas。

本机已验证：实际 tslib 运行信号脚本的 14 项小样本测试通过；脚本可加载；真实缓存指纹、股票/日期轴、189 因子、274 期及历史方向可读取。没有启动全量信号生成或改写因子缓存。

## CUDA 状态

按照用户最新要求，CUDA 环境留待后续处理。本次诊断期间发现 CuPy 14.2 要求 NumPy >= 2；已安装支持 NumPy 1.26 的 `cupy-cuda13x==13.6.0` 及 `fastrlock==0.8.4`，`pip check` 无依赖冲突。

实际 CUDA 初始化仍未通过：CUDA 13.1 的 NVRTC 报 `failed to open nvrtc-builtins64_131.dll`。因此本次仅确认 CPU/信号运行恢复，不声明 GPU 已恢复，不继续调整 CUDA DLL 或相关源码。现有 `requirements-cuda13.txt` 的 14.2 配置尚未改动；请勿将它直接重装到这套兼容环境，后续单独统一 CUDA 方案。

## 环境与 U 盘

代码、约束文件和输出随项目保存在 U 盘；Python 环境安装在每台电脑本机。换电脑后需在当地环境应用相同约束。输出目录仍由项目位置定位，不依赖 E/G 盘符。

官方说明：[NumPy 二进制兼容问题](https://numpy.org/doc/stable/user/troubleshooting-importerror.html)、[CuPy 13.6 安装要求](https://docs.cupy.dev/en/v13.6.0/install.html)。
