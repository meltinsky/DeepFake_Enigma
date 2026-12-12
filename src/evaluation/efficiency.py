"""
Model size and inference cost of one model: parameters, checkpoint size, inference time, peak GPU memory, FLOPs.

Timings use random 256x256 inputs, the evaluation device, fp32 (and fp16 autocast on CUDA), a few warm-up passes
and torch.cuda.synchronize() around the measured passes. Training cost is not measured here: it is taken from the
`epoch_seconds` column of the training history by src.evaluation.report, which also expresses every model's cost
relative to its baseline (computational overhead).
"""

import os
import time

import torch

from src.utils.hardware import autocast_ctx, synchronize


def _time_forward(model, batch, device, amp, warmup, iterations):
    with torch.no_grad(), autocast_ctx(device, amp):
        for _ in range(warmup):
            model(batch)
        synchronize(device)
        started = time.perf_counter()
        for _ in range(iterations):
            model(batch)
        synchronize(device)
    return (time.perf_counter() - started) / iterations


def measure_efficiency(model, args, device, batch_size, warmup=3, iterations=10):
    """model: loaded model in eval mode (as returned by load_model). Returns a JSON-serializable dict."""
    net = getattr(model, "model", model)
    parameters = sum(p.numel() for p in net.parameters())
    size = int(args.image_size)

    result = {
        "parameters": int(parameters),
        "parameters_millions": round(parameters / 1e6, 3),
        "size_fp32_mb": round(parameters * 4 / 2 ** 20, 2),
        "checkpoint_file_mb": round(os.path.getsize(args.checkpoint) / 2 ** 20, 2),
        "input_size": size,
        "device": str(device),
        "batch_size": int(batch_size),
    }

    batch = torch.rand(batch_size, 3, size, size, device=device)
    single = batch[:1]

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    seconds = _time_forward(model, batch, device, False, warmup, iterations)
    result["inference_ms_per_image_fp32"] = round(seconds / batch_size * 1000, 3)
    result["latency_ms_single_image_fp32"] = round(_time_forward(model, single, device, False, warmup, iterations * 3) * 1000, 3)
    if device.type == "cuda":
        result["peak_inference_memory_mb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
        seconds = _time_forward(model, batch, device, True, warmup, iterations)
        result["inference_ms_per_image_fp16"] = round(seconds / batch_size * 1000, 3)

    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(single)
        result["gflops_per_image"] = round(counter.get_total_flops() / 1e9, 3)
    except Exception:                                  # older torch versions have no FlopCounterMode
        result["gflops_per_image"] = None

    return result
