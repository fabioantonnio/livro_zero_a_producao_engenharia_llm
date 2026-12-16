import torch
from torch.profiler import profile, record_function, ProfilerActivity, schedule
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def profiler_context(
    enabled: bool = False,
    output_dir: str = "logs/profiler",
    activities: list = None,
    schedule_cfg: dict = None,
    record_shapes: bool = True,
    profile_memory: bool = True,
    with_stack: bool = True,
    on_trace_ready = None,
):
    """Context manager para PyTorch Profiler."""
    if not enabled:
        yield None
        return

    activities = activities or [ProfilerActivity.CPU, ProfilerActivity.CUDA]

    if schedule_cfg:
        sched = schedule(**schedule_cfg)
    else:
        sched = schedule(wait=1, warmup=1, active=3, repeat=2)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    with profile(
        activities=activities,
        schedule=sched,
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        on_trace_ready=on_trace_ready or torch.profiler.tensorboard_trace_handler(output_dir),
    ) as prof:
        yield prof
        prof.step()


# Uso no Trainer:
# with profiler_context(enabled=cfg.profiler.enabled, ...) as prof:
#     for epoch in range(max_epochs):
#         train_epoch()
#         if prof: prof.step()