# 本地数据目录

raw保存原始日线、指数和行业数据；processed保存面板、日期轴、股票轴和缓存，均由Git忽略。

Step2的原始因子、原始IC及覆盖统计位于`processed/factor_raw/<版本>/`；Step3的中性化值与IC位于`processed/factor_neutralized/<版本>/`。各自latest.json只指向完整批次，原始矩阵无损压缩为npz，中性化矩阵为npy。旧factor_all和旧中性化批次保留，不自动复用或删除。

详见`docs/NEUTRALIZED_PIPELINE.md`与`docs/RAW_FACTOR_COVERAGE.md`。
