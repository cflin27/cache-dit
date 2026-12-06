"""Collect synchronized single-device generation timings and paired output images."""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from math import prod
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

PROMPTS = (
    "A red bicycle next to a blue door in warm afternoon light, documentary photograph.",
    "Three small ceramic bowls on a white table, still life, soft reflected light.",
    "A lighthouse on a rocky coast at dawn, fine watercolor on textured paper.",
    "Portrait of an elderly gardener holding a sunflower, natural skin detail.",
    "Night street market in the rain, neon reflections, wide-angle photography.",
    "A bird in flight over a mountain lake, pine trees and mist in the background.",
    "Isometric drawing of a small bakery with seven pastries on a display counter.",
    "A black dog and a white dog running through tall grass, candid action photograph.",
)


def main():
    """Use the generation CLI's parser and setup, with timings excluding output saving."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("bf16", "int8"), required=True)
    parser.add_argument("--cases", type=int, choices=range(1, len(PROMPTS) + 1), default=len(PROMPTS))
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--require-cache-hits", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--npu-profile", action="store_true")
    options, cli_args = parser.parse_known_args()
    if not cli_args or cli_args[0] != "--":
        parser.error("pass the Cache-DiT arguments after --")
    if options.passes < 1:
        parser.error("--passes must be positive")
    options.result_dir.mkdir(parents=True, exist_ok=True)
    args_for_cache_dit = cli_args[1:]
    sys.argv = ["cache_dit.generate", *args_for_cache_dit]
    import cache_dit
    import torch
    from cache_dit.cli.generate import get_model_args
    from cache_dit.cli.registers import ModelRegistry
    from cache_dit.platforms import current_platform

    if current_platform.device_type != "npu":
        raise RuntimeError("expected a real Ascend device")
    args = get_model_args()
    model = ModelRegistry.get_model(args, args.model)
    current_platform.synchronize()
    current_platform.reset_peak_memory_stats()
    start = perf_counter()
    model.setup()
    current_platform.synchronize()
    setup_s = perf_counter() - start
    setup_peak = current_platform.max_memory_allocated()
    try:
        start = perf_counter()
        model.warmup()
        current_platform.synchronize()
        warmup_s = perf_counter() - start
        samples = []
        for repeat in range(options.passes):
            for case, prompt in enumerate(PROMPTS[:options.cases]):
                inputs = dict(model.input_kwargs, prompt=prompt)
                seed = 1729 + case
                current_platform.synchronize()
                current_platform.reset_peak_memory_stats()
                start = perf_counter()
                output = model.infer(inputs, seed=seed)
                current_platform.synchronize()
                elapsed = perf_counter() - start
                peak = current_platform.max_memory_allocated()
                cache_stats = []
                if options.require_cache_hits:
                    cache_stats = [
                        dict(cached_steps=stat.cached_steps,
                             cfg_cached_steps=stat.cfg_cached_steps,
                             hits=stat.accumulated_cached_steps,
                             cfg_hits=stat.cfg_accumulated_cached_steps)
                        for stat in cache_dit.summary(model.pipe, logging=False)
                        if stat.cache_options
                    ]
                    if not any(row["hits"] + row["cfg_hits"] for row in cache_stats):
                        raise RuntimeError(f"Expected DBCache hits for case {case}, repeat {repeat}")
                image = model.images_from_output(output)
                if repeat == 0:
                    image.save(options.result_dir / f"case-{case:02d}.png")
                samples.append(dict(case=case, repeat=repeat, seed=seed, prompt=prompt,
                                    inference_s=elapsed, peak_allocated_bytes=peak, cache_stats=cache_stats))
                del image, output
        operator_counts = {}
        if options.profile:
            inputs = dict(model.input_kwargs, prompt=PROMPTS[0])
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                model.infer(inputs, seed=1729)
                current_platform.synchronize()
            for op in profile.key_averages():
                if "dynamic_quant" in op.key or "quant_matmul" in op.key:
                    operator_counts[op.key] = op.count
            profile.export_chrome_trace(str(options.result_dir / "cpu-operator-trace.json"))
            if options.variant == "int8" and not (
                any("dynamic_quant" in name for name in operator_counts)
                and any("quant_matmul" in name for name in operator_counts)
            ):
                raise RuntimeError(f"No dynamic activation or quantized matmul dispatch: {operator_counts}")
        if options.npu_profile:
            profile_npu(model, options.result_dir, current_platform)
    finally:
        model.close()
    source = Path(cache_dit.__file__).resolve()
    checked_files = ["cli/generate.py"]
    if options.variant == "int8":
        checked_files.append("quantization/mindiesd.py")
    result = dict(
        variant=options.variant,
        packages={name: version(name) for name in ("mindiesd", "torch", "torch-npu", "diffusers")},
        cli_args=args_for_cache_dit,
        package_file=str(source),
        package_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_hashes={
            name: hashlib.sha256((source.parent / name).read_bytes()).hexdigest()
            for name in checked_files
        },
        setup_s=setup_s,
        setup_peak_allocated_bytes=setup_peak,
        warmup_s=warmup_s,
        median_inference_s=statistics.median(row["inference_s"] for row in samples),
        peak_allocated_bytes=max(row["peak_allocated_bytes"] for row in samples),
        operator_counts=operator_counts,
        samples=samples,
    )
    payload = json.dumps(result, indent=2, allow_nan=False)
    (options.result_dir / "metrics.json").write_text(payload + "\n")
    print(payload, flush=True)


def profile_npu(model, result_dir, platform):
    """Record an untimed shape inventory and a separate host/device trace."""
    import torch
    import torch_npu

    transformer = model.pipe.transformer
    inputs = dict(model.input_kwargs, prompt=PROMPTS[0])
    shapes = Counter()
    transformer_calls = Counter()

    def record_call(module, args):
        transformer_calls["calls"] += 1

    def shape_hook(name):
        def record_shape(module, args):
            x = args[0]
            if isinstance(module, torch.nn.Linear):
                output_features = module.out_features
            else:
                output_features = module.output_feature
            shapes[name, prod(x.shape[:-1]), x.shape[-1], output_features,
                   str(x.dtype), str(module.weight.dtype)] += 1
        return record_shape

    with ExitStack() as stack:
        stack.callback(transformer.register_forward_pre_hook(record_call).remove)
        for name, module in transformer.named_modules():
            if isinstance(module, torch.nn.Linear) or type(module).__name__ == "W8A8OnlineQuantLinear":
                stack.callback(module.register_forward_pre_hook(shape_hook(name)).remove)
        model.infer(inputs, seed=1729)
        platform.synchronize()
    inventory = {
        "transformer_calls": transformer_calls["calls"],
        "linears": [dict(name=name, m=m, k=k, n=n, input_dtype=x_dtype,
                         weight_dtype=w_dtype, calls=calls)
                    for (name, m, k, n, x_dtype, w_dtype), calls in sorted(shapes.items())],
    }
    (result_dir / "linear-shapes.json").write_text(json.dumps(inventory, indent=2) + "\n")

    profiler = torch_npu.profiler
    config = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.AiCoreNone,
        data_simplification=False,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        record_shapes=True,
        on_trace_ready=profiler.tensorboard_trace_handler(str(result_dir / "npu-profile")),
        experimental_config=config,
    ) as trace:
        with (
            profile_range(transformer, "forward", "anima_transformer"),
            profile_range(model.pipe.text_encoder, "forward", "anima_text_encoder"),
            profile_range(model.pipe.vae, "decode", "anima_vae_decode"),
            torch.profiler.record_function("anima_infer"),
        ):
            model.infer(inputs, seed=1729)
            platform.synchronize()
        trace.step()


@contextmanager
def profile_range(component, method_name, label):
    """Mark model stage submissions in the host/device trace."""
    from torch.profiler import record_function

    original = getattr(component, method_name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        with record_function(label):
            return original(*args, **kwargs)

    had_override = method_name in vars(component)
    setattr(component, method_name, wrapped)
    try:
        yield
    finally:
        if had_override:
            setattr(component, method_name, original)
        else:
            delattr(component, method_name)


if __name__ == "__main__":
    main()
