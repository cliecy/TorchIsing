import torch, baseline021
from time import perf_counter

q = (
    torch.randint(-2, 3, (2048, 2048), generator=torch.Generator().manual_seed(0))
    .float()
    .cuda()
)
sa = baseline021.SimulatedAnnealing("cuda", 64, 512, 0)
sa.solve(q)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
    out = sa.solve(q)
print(out.solver_metadata, out.runtime, out.preprocessing_time)
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=7))
