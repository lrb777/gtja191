# CUDA计算

Step2、Step3支持可选的CUDA后端。原命令默认使用CPU；四个因子公式模块和CPU算子保留为参照实现。
CUDA用于因子算子、因子内数组计算及每日Rank IC；Step1预处理、Step3行业/市值OLS中性化、Step4回测仍使用CPU。
幂运算（`**`与`POWER`）通过NumPy兼容桥在CPU执行，再回到GPU：CUDA与NumPy分数幂的末位差异会拆分并列排名，改变IC。
这里保留原NumPy结果，不给排名添加人为容差；运行记录会列出使用兼容桥的因子与调用次数。

## 本机运行

先激活`tslib`并进入项目目录：

```powershell
python scripts/step2_compute_and_evaluate.py --backend cuda
python scripts/step3_neutralize_ic.py --backend cuda
```

面板必须满足现有的真实报价schema2要求；CUDA不会绕过旧面板检查。
首次重建仍需先运行`python scripts/step1_preprocess.py`。收益端点仍为`t+1`开盘至`t+h`收盘，只计算五日、十日。

`--backend cuda`在没有可用CUDA、显存不足或因子抛出异常时停止，不会悄悄当作GPU成功。
`--backend cpu`强制使用原CPU计算。`--backend auto`在CUDA初始化失败或显存不足时明确打印CPU回退信息；
每次运行另保存`output/execution_step2.json`或`execution_step3.json`记录实际后端、显卡和回退项。
多个显卡可通过`--device 1`选择，默认0。

## 另一台电脑

U盘项目代码不包含本机Python环境。每台电脑均需自己的Conda环境、NVIDIA显卡及匹配驱动。
CUDA13.x Toolkit已安装时，可在激活的环境中安装本项目验证版本：

```powershell
python -m pip install -r requirements-cuda13.txt
```

CUDA12.x或未装Toolkit的电脑，按[CuPy官方安装说明](https://docs.cupy.dev/en/stable/install.html)选择匹配的wheel和CUDA组件。
同一环境只安装一种CuPy包。没有GPU的电脑可以直接使用CPU，不需要安装CuPy。
路径由项目位置确定，E/G盘符切换无需修改CUDA代码。

## 对照验证

```powershell
python scripts/verify_cuda.py --benchmark
```

该脚本仅构造小型合成数据，比较191因子在完整/缺失场景下的输出、NaN/Inf掩码，以及五日/十日逐日IC。
它不读取真实面板，不修改已有因子结果。可用`--json`保存报告（禁止写入任何`output`目录）。
加速幅度取决于面板规模、显卡双精度能力和数据传输成本；小样本或含大量递归的因子可能更慢。
GPU使用float64，并保留完整窗口与缺失值规则；不同硬件上的浮点运算仍可能有舍入差，验证结果需要同时看因子与IC。

本机RTX3060 Laptop已通过447项测试；在400日×31/64/65只股票、不同随机种子及完整/缺失两种场景中，
共1146次因子对照与4584次IC对照通过。因子最大误差1.22e-15，五日/十日IC、NaN/Inf掩码、正负号与零值均一致。
400日×512只股票的8个代表因子合成基准约10.97倍加速，已包含结果回传和CPU幂兼容桥，使用热身后缓存输入；
这个数字不代表全量191因子或Step1/3/4完整流程的加速幅度。

## 显存

GPU保留因子实际需要的输入，按日期小批处理排序，不构造完整“日期×股票×窗口”临时张量。
每个因子结束后释放空闲显存块。输入面板在一个后端实例的运行期间须保持不变。
6GB显存是否足以运行全部真实面板，仍取决于面板大小和具体因子的中间数组；显存不足可使用CPU或auto模式。
