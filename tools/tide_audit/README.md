# 独立自旋验分器

遵循仓库 MIT 许可。适用于 Linux x86-64、GCC、Python 3.12 和 NumPy。仅在 CPU 支持 AVX2 和 FMA 时加载。单独编译和显式加载，求解器无需引入它。请只加载可信的本地库。

```sh
cc -O3 -fno-fast-math -ffp-contract=off -fPIC -shared tools/tide_audit/audit.c -o tools/tide_audit/tide.so
python -m pytest -q tools/tide_audit
python - <<'PY'
import numpy as np
from tools.tide_audit.score import SpinAudit
audit = SpinAudit("tools/tide_audit/tide.so")
print(audit(np.eye(9, dtype="f"), np.ones(9), offset=-.25))  # 8.75
PY
```

输入非空 FP32 方阵 A、正负一向量 s、可选 FP32 向量 h 和 FP64 常量，返回 sᵀAs + hᵀs + offset。非连续或未对齐数据可能复制。一般输入为双精度近似，极强抵消时按 FP32 最小单位做整数累加，可能显著变慢。非有限输入、维度和自旋错误会拒绝。该工具不操作 GPU，不改变原验分器或求解精度。

从源码根目录运行 `python -m tools.tide_audit.demo`。未编译时只打印 NumPy FP64 参考结果，原生测试显式跳过。编译后对相同的有向输入报告两种结果及相对单次舍入精确和的绝对误差。示例刻意使用强消去，普通 FP64 可能丢失小项。此工具不进入 wheel，不替代标准外验。

仅在可信目录按上方命令编译。不要使用全局 -march=native、-mavx2 或快速数学选项。加载后检查硬件、舍入到最近及渐进下溢，不支持时拒绝。近并列时对双方显式传 `exact=True` 逐项累加后一次舍入，代价随矩阵项数增长。舍入后仍相等不能证明精确和相等。偏置必须可精确表示为有限 FP64。
