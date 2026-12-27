# Source-only tools / 仅源码提供的工具

The wheel installs `torchising`. Use a trusted checkout of the same revision
for examples, benchmarks and the tools below. Start **each** command at the
repository root in a clean copy. Use a fresh Python environment with NumPy
and pytest. No automatic compiler or dataset download is needed on import.
Only load libraries you built yourself. Never reuse a native build across
incompatible machines.

| Tool | First command from the source root | Scope |
|---|---|---|
| [Integer COO](../research/field_coo/README.md) | Follow the manual build and smoke test in the guide | Linux C++17, NumPy, up to 1024 binary variables, dense internal storage |
| [Integer cuts](../tools/forest/README.md) | `cd tools && g++ -std=c++17 -O3 -shared -fPIC forest/chain.cpp -o forest/chain.so && g++ -std=c++17 -O3 -shared -fPIC forest/cut.cpp -o forest/envelope.so && python -m forest.demo` | Linux C++17, signed graph search and two-parent fusion |
| [Fixed forest](../research/block_forest/README.md) | `cd research/block_forest && c++ -std=c++17 example.cpp -o example && ./example` | Exact integer Ising updates on fixed forests |
| [Low-rank replay](../lrcheck/README.md) | `python -I lrcheck/sample.py` | Installed branch, CPU score checks. Separate Linux memory example |
| [In-memory FM](../research/ram_fm/README.md) | Follow the manual build in the linked guide | Single FP32 input, Linux GCC C++17 |
| [Ring checks](../tools/swell_demo/README.md) | `python -m tools.swell_demo.example` | NumPy, optional Orbit comparison |
| [GP suggestions](../gpq/README.md) | `python -m gpq.test_suggest` | Experimental CPU proposals, PyTorch and SciPy. See the installed-package check below the example in the guide |
| [Cold FM](../research/cold_fm/README.md) | `cd research/cold_fm && ./build.sh && python3 test.py` | Little-endian 64-bit Linux, GCC C++17 and Python standard library for tests |
| [Ridge bounds](../research/selection_bound/README.md) | `python -m research.selection_bound.prove` | NumPy, binary64 arithmetic contract |
| [Ring](../ringopt/README.md) and [Orbit](../ringopt/ORBIT.md) | `python -m unittest ringopt.test_ring ringopt.test_orbit` | NumPy, optional local C++17 |
| [Tide](../tools/tide_audit/README.md) | `python -m tools.tide_audit.demo` | NumPy reference only until built with GCC on AVX2/FMA Linux x86-64 |
| [Walk audit](../tools/walk_audit/README.md) | `cd tools/walk_audit && python -m pytest -q test_audit.py` | Quadratic term only, optional C SIMD |
| [External diagnostic](../sbcheck/README.md) | `python -m sbcheck.demo --device cpu --n 64 --steps 8` | Separate environment with PyTorch, NumPy and simulated-bifurcation==2.0.0 |

上表每行从本分支源码根目录单独执行。仅安装包即可使用求解器，表中独立工具不随包分发。
编译参数与取值范围见各行链接。整数图割启发式与固定森林精确更新是不同问题。
独立验分不改变求解器返回值，外部诊断只检查数值状态。运行示例前请确认输出文件名未占用。
