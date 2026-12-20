# Pilot measurements

|N|Batch|Backend|Median ms|Mean ms ± SD|95% t interval ms|Median extra MiB|Mean score|Exact hits|
|---|---|---|---|---|---|---|---|---|
|16|1|v0|63.949|64.047 ± 0.448|63.726–64.367|8.135|126.00|10|
|16|1|torch|63.989|63.917 ± 0.650|63.452–64.382|8.394|126.00|10|
|16|1|triton|0.544|0.538 ± 0.034|0.514–0.563|8.386|126.00|10|
|512|1|v0|64.459|64.418 ± 0.975|63.720–65.115|10.375|32665.00|?|
|512|1|torch|63.550|63.433 ± 0.785|62.871–63.995|8.515|32454.30|?|
|512|1|triton|0.627|0.622 ± 0.035|0.598–0.647|8.507|32454.30|?|
|128|16|v0|1028.028|1026.843 ± 8.264|1020.932–1032.754|8.312|4930.71|?|
|128|16|torch|71.416|71.319 ± 0.602|70.888–71.749|12.766|4926.11|?|
|128|16|triton|2.979|2.992 ± 0.057|2.951–3.032|12.694|4926.11|?|

## Protocol and limitations

Warm GPU-resident FM input through host solution and score, including v0 matrix construction, random generation, synchronization and output transfers. Model generation, batch stacking, CUDA startup and one warm-up including JIT per shape excluded. Timings are wall time, not kernel time. Run ab5adc9 on one RTX 4090 (49140 MiB, driver 595.112.07), Python 3.12.15, torch 2.16.0+cu132, Triton 3.9.0. Peak extra allocated PyTorch bytes above starting allocation exclude driver and reserved pools.

Each row uses ten solver seeds on one fixed synthetic integer rank-8 FM or batch, FP32, maximize, 64 replicas × 512 proposals per problem. v0 loops serially over batch items with seed + item index, so streams overlap across batch trials. New backends share streams with each other, not v0. Intervals estimate timing variation only, assuming independent run times. Every returned winner checked by dense FP64 scoring. No tuning. No recorded trial failures.

At N=16 all trials reach 126 (exhaustive), median wall time ratio v0/Triton about 118× on this one small instance. This is full-budget latency, not first-hit time. At 512 and in batch, Triton mean scores are lower than v0. Optima unknown. No equal-quality speedup established there. Batch peak allocation increased. No commercial solver measurements or global ranking.

On idle Linux CUDA hardware run `CUDA_VISIBLE_DEVICES=0 python -m benchmarks.run` in a fresh checkout. Keep runs.jsonl to resume the same configuration. For the table run `python -m benchmarks.summary` against the archived experiments/runs.jsonl. Avoid mixing results across versions.
