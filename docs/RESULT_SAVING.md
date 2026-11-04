# 结果保存与中断恢复

Step2和Step3在开始计算前实际试写输出目录，每个因子完成全部周期和区间统计后立即保存检查点。
每次运行均创建独立目录，例如：

```text
output/runs/step2_20261021T030000000000Z_a1b2c3d4/
  run.json
  factors/alpha01.json
  factors/alpha02.json
  ...
  ic_results_3x3.json
  factor_summary_3x3.csv
  execution_step2.json
```

**完整结果以终端打印的运行目录为准。** 全部结果保存后，才尝试更新`output`下原来的固定文件名。
旧文件只读、被占用或无法覆盖时，旧文件保持不变，程序发出警告，新结果仍完整保存在运行目录。
Step3会优先读取与当前面板和代码匹配的最新完整Step2运行结果，避免原固定JSON更新失败时误用旧数据。
`run.json`的`complete=true`表示该次运行的JSON、CSV、执行信息均已保存。

中途写盘失败会立即停止；此前已保存的因子检查点不会被当作失败吞掉。
解除磁盘问题后，可以用原来打印的运行目录续算：

```powershell
python scripts/step2_compute_and_evaluate.py --backend cuda --resume 'G:\中山证券quant\gtja191\output\runs\step2_具体运行目录'
```

Step3同样支持`--resume`。已完成的因子直接复用，计算出错的因子重新尝试，未完成的继续计算。
续算会创建一个新的独立运行目录，保留原来的检查点。
恢复会核对面板、日期、代码、收益周期、后端和依赖版本；Step3还核对股票顺序和行业文件。
盘符本身不进入指纹，但数据或计算口径变化会拒绝混用检查点。
面板使用文件大小/修改时间及NPZ成员CRC识别，不读取整个面板进行密码学内容校验。

若整个默认输出目录不可写，可指定其他目录：

```powershell
python scripts/step2_compute_and_evaluate.py --backend cuda --output-dir 'G:\中山证券quant\gtja191\output_new'
```

若Step2用了自定义目录，Step3也指定同一目录，才能自动找到对应的原始IC。
本次修复不改变因子公式、缺失值规则、真实收益端点、五日/十日周期或CUDA计算路径。

旧版程序没有这些检查点。若已在最终保存前报错并退出，单靠旧CSV、旧JSON或`execution_step2.json`不能恢复那次内存统计。
其中执行信息只记录后端，不包含全部因子IC；需要安装本修复后重新计算一次。
