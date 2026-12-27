# 带外场的相位修补

独立可选，不改变 PreparedRing。Python 3.10+、NumPy 1.24+，在源码根目录执行，或将 ringopt 的父目录加入导入路径。Linux 本地加速示例，若无编译器可跳过两条 g++ 命令。不要把本地二进制拷贝到其他指令集。

```sh
g++ -O3 -fno-fast-math -ffp-contract=off -std=c++17 -shared -fPIC ringopt/core.cpp -o ringopt/core.so
g++ -O3 -fno-fast-math -ffp-contract=off -std=c++17 -shared -fPIC ringopt/orbit.cpp -o ringopt/_orbit.so
python -m unittest ringopt.test_orbit ringopt.test_ring
python - <<'PY'
import numpy as np
from ringopt.orbit import Orbit
a=np.array([0.,1.,-.5,-.5,1.])
Q=np.triu(np.stack([np.roll(a,i) for i in range(len(a))]))
h=np.array([.25,0.,0.,-.125,0.])
for solver in [Orbit.from_matrix(Q,model="ising",field=h),Orbit(a,model="ising",field=h)]:
    for x,y in solver.run(warm_start=np.ones(5)):
        print(x,y)
        assert y==x@Q@x+h@x
PY
```

只接收 Ising，长度 1 至 65536，原式 xᵀQx + hᵀx + offset，默认最小，maximize=True 最大。矩阵与核首行、双向计项及输入幅度限制见 README.md，field 可另传同长度 FP32/64 实向量。矩阵必须严格循环且反射对称，允许上三角存储。不会忽略微小残差。核入口由调用者保证模型，不能代替完整矩阵识别。构造后使用快照。run 返回独立 int8 位串与浮点得分，首答、旧策略各阶段合并后的胜者、至多四次修补以及混合波检查点。rounds=0..4 控制弱站点修补，mix=False 关闭最后的混合波和它自带的局部修补。可在任意检查点停止，无硬截止保证。

对每个入围解，用 FFT 相关筛选平移、镜像与整体反号，再以真实场比较原相位及入围相位。按全场单翻代价取最弱的一批位置。其余位置冻结，保留在初始场中的贡献，只更新活动子矩阵。允许穿过较差状态并禁止立即翻回，回退至路径中估计最佳前缀，再重新按原式选优。最后让前三个极值频率分别与竞争模、邻频和二倍频混合，筛选并修补。活动矩阵至多 640²，候选池至多 48 行。

Orbit 只将 FFT 用于启发式提议。已返回解的自相关按异或计数 c[d]=N−2·popcount(x XOR rotate(x,d))，奇数长度也按实际位数处理。可安全累加的二进制网格使用 FP64，其他系数按二进制有理数累加，比较前不舍入偏置合并结果。纯 Python 后备使用大整数位操作。精确性限于给定浮点输入与已比较候选，显示分数转为 binary64。相位筛选本身、最佳前缀和最终搜索都没有最优保证。旧 PreparedRing 仍使用 FFT 自相关取整与偏差检测，不能视为整数证明。

仅在可信的干净目录编译。导入时读取同目录的可选共享库，无需在线编译，不随 wheel 安装。无编译器时用不含两份共享库的源码副本。整数相关仅针对合法的 ±1 位串。候选验分要求 IEEE 双精度、正常舍入、保留次正规数且不启用 fast-math；精确比较不会恢复传入前已经舍入的系数。
