# 合成数值诊断

外部 simulated-bifurcation 的独立诊断，不是 TorchIsing 自有求解器，也不是安装依赖。请在单独的 Python 3.12 环境中安装 NumPy、PyTorch 和下方指定版本。从源码根目录运行，临时观察每步后的非有限数，不测性能。

```sh
python -m pip install simulated-bifurcation==2.0.0
python -m sbcheck.demo --device cpu --n 64 --steps 8
python -m unittest sbcheck.test_demo
python -m sbcheck.demo --dt 1
python -m sbcheck.demo --dt 0.1
python -m sbcheck.demo
python -m sbcheck.demo --mode discrete --dt 0.25
```

默认 CPU，可另加 --device cuda。固定合成零场环，严格上三角 A，最小化 sᵀAs，J=−2A 经库对称化。64 路、160 步、不早停、不加热。不传 dt 即库原生默认，指定 dt 则斜率取 1/(steps·dt)。默认压力在第 159 次零基更新约 0.159，等终压为 159/160。步长会同时改变积分轨迹和模拟时间。CPU 上步长 1 的这个例子出现动量溢出，随后位置为 NaN，采样用位置是否非负决定正负，NaN 比较为假，仍会返回合法的负自旋。不同软硬件须直接观察，不由位串推断内部状态。
