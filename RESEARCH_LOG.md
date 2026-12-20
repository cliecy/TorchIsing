# Pilot
Dense v0 scans the variable axis per proposal. Switching to eager factors alone barely changed single-problem latency. Fusion plus replay reduced wall time on the pilot. Launch overhead is a hypothesis pending profiling. GPU test discovery initially scanned the environment cache and failed. Restricting discovery to tests passed all five cases. See PERFORMANCE.md for score regressions and memory tradeoffs.

## v0.2
See [device measurements](DEVICES.md). Added a shared CPU and Metal loop, extended Triton to dense fields and compared random with sequential scans. Initial auto-device tests exposed CPU versus accelerator tensor mismatches. Tests now transfer scores explicitly and pin the exhaustive oracle to CPU. Next measure GPU RNG cost and compare fixed target times on public instances.
