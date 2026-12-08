"""Compare existing Ascend attention backends on Wan 2.2 text-to-video."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

PROMPT = "A red bicycle beside a stone wall, camera slowly moving to the right."


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("model_path", type=Path)
  parser.add_argument("backend", choices=["_native_npu", "_mindiesd_laser"])
  parser.add_argument("output", type=Path)
  parser.add_argument("--height", type=int, default=480)
  parser.add_argument("--width", type=int, default=832)
  parser.add_argument("--frames", type=int, default=49)
  parser.add_argument("--steps", type=int, default=12)
  parser.add_argument("--repeat", type=int, default=5)
  parser.add_argument("--model-revision", required=True)
  parser.add_argument("--source-revision", required=True)
  parser.add_argument("--trace-routing",
                      action="store_true",
                      help="Count operator calls separately from timing.")
  options = parser.parse_args()
  if options.repeat < 1:
    parser.error("--repeat must be positive")
  if options.output.exists():
    parser.error("output must be a new directory")
  if not options.model_revision.strip() or not options.source_revision.strip():
    parser.error("model and source revisions must be non-empty")
  model_index = options.model_path / "model_index.json"
  if not model_index.is_file():
    parser.error("model_path must contain a Diffusers model_index.json")
  model_index_hash = hashlib.sha256(model_index.read_bytes()).hexdigest()

  import numpy as np

  import cache_dit
  from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
  from cache_dit.cli.generate import add_selector_args, resolve_selector
  from cache_dit.cli.registers import ModelRegistry
  from cache_dit.platforms import current_platform as platform

  if platform.device_type != "npu" or platform.device_count() != 1:
    parser.error("make exactly one Ascend NPU visible")
  cli = get_base_args(parse=False)
  add_selector_args(cli)
  media = options.output / "sample.mp4"
  sampling = (f"H={options.height},W={options.width},frames={options.frames},"
              f"steps={options.steps},seed=1729")
  args = cli.parse_args([
    "wan2.2_t2v",
    "--model-path",
    str(options.model_path),
    "--attn-config",
    f"type={options.backend}",
    "--sampling-config",
    sampling,
    "--prompt",
    PROMPT,
    "--save-path",
    str(media),
  ])
  args = maybe_postprocess_args(resolve_selector(cli, args))
  if args.cache or args.compile or args.quantize or args.parallel_type:
    parser.error("expected eager, unquantized inference without caching or parallelism")
  model = ModelRegistry.get_model(args, args.model)
  config = {
    "cache": args.cache,
    "compile": args.compile,
    "quantize": args.quantize,
    "parallel_type": args.parallel_type,
    "model_dtype": str(model.init_config.torch_dtype),
    "cpu_offload": args.cpu_offload,
    "sequential_cpu_offload": args.sequential_cpu_offload,
    "module_layerwise_cpu_offload": args.module_layerwise_cpu_offload,
  }
  versions = {}
  for name in ("torch", "torch-npu", "diffusers", "mindiesd"):
    try:
      versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      versions[name] = None

  calls = Counter()
  forwards = Counter()
  attention_stage = ""
  hooks = []

  def record_stage(name):

    def before_forward(module, inputs):
      nonlocal attention_stage
      attention_stage = name
      forwards[name] += 1

    return before_forward

  def track(module, name, label):
    original = getattr(module, name)

    def counted(*args, **kwargs):
      output = original(*args, **kwargs)
      query = args[0] if args else kwargs["query"]
      key = args[1] if len(args) >= 2 else kwargs["key"]
      shape = (tuple(query.shape), tuple(key.shape), str(query.dtype))
      calls[(attention_stage, label, shape)] += 1
      return output

    setattr(module, name, counted)

  if options.trace_routing:
    npu_backend = importlib.import_module("cache_dit.attention.backends.npu")
    track(npu_backend, "npu_fusion_attention", "cache_dit_native_fusion_attention")
    if options.backend == "_mindiesd_laser":
      mindie_fas = importlib.import_module("mindiesd.layers.flash_attn.fused_attn_score")
      mindie_ops = importlib.import_module("mindiesd.layers._custom_ops")
      track(mindie_fas.torch_npu, "npu_fusion_attention", "torch_npu_fusion_attention")
      track(mindie_ops, "laser_attention", "mindiesd_laser_attention")

  options.output.mkdir(parents=True)
  measurements = []
  try:
    model.setup()
    if options.trace_routing:
      for name in ("transformer", "transformer_2"):
        transformer = getattr(model.pipe, name, None)
        if transformer is not None:
          hooks.append(transformer.register_forward_pre_hook(record_stage(name)))
    if not options.trace_routing:
      model.infer(seed=1729)
      platform.synchronize()
    for i in range(1 if options.trace_routing else options.repeat):
      platform.reset_peak_memory_stats()
      start = perf_counter()
      output = model.infer(seed=1729)
      platform.synchronize()
      if not options.trace_routing:
        measurements.append({
          "elapsed_s": perf_counter() - start,
          "peak_allocated_bytes": platform.max_memory_allocated(),
        })
      if i == 0:
        video = model.output_from_output(output)
        video.save(args)
        frames = np.asarray(video.video)
        if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
          raise RuntimeError(f"Unexpected decoded frame shape: {frames.shape}")
        np.save(options.output / "frames.npy", frames)
        frame_shape = frames.shape
      del output
  finally:
    for hook in hooks:
      hook.remove()
    if model.pipe is not None:
      model.close()

  metrics = {
    "requested_backend":
    options.backend,
    "mode":
    "routing" if options.trace_routing else "timing",
    "model_revision":
    options.model_revision,
    "model_index_sha256":
    model_index_hash,
    "source_revision":
    options.source_revision,
    "source":
    str(Path(cache_dit.__file__).resolve()),
    "device":
    platform.get_device_name(),
    "versions":
    versions,
    "config":
    config,
    "prompt":
    PROMPT,
    "sampling":
    sampling,
    "decoded_frame_shape":
    frame_shape,
    "runs":
    measurements,
    "transformer_forwards":
    dict(forwards),
    "operator_calls": [{
      "stage": stage,
      "op": op,
      "q": q,
      "k": k,
      "dtype": dtype,
      "count": count
    } for (stage, op, (q, k, dtype)), count in sorted(calls.items())],
  }
  (options.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
  if options.trace_routing:
    stages_with_attention = {stage for stage, _, _ in calls if stage}
    if not forwards or set(forwards) != stages_with_attention:
      raise RuntimeError("An executed denoising stage had no instrumented attention calls")


if __name__ == "__main__":
  main()
