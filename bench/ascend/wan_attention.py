"""Compare existing Ascend attention backends on Wan 2.2 text-to-video."""

import argparse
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
  parser.add_argument("--repeat", type=int, default=3)
  parser.add_argument("--trace-routing",
                      action="store_true",
                      help="Count operator calls separately from timing.")
  options = parser.parse_args()
  if options.repeat < 1:
    parser.error("--repeat must be positive")
  if options.output.exists():
    parser.error("output must be a new directory")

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
  model = ModelRegistry.get_model(args, args.model)

  calls = Counter()

  def track(module, name, label):
    original = getattr(module, name)

    def counted(query, key, value, *args, **kwargs):
      output = original(query, key, value, *args, **kwargs)
      shape = (tuple(query.shape), tuple(key.shape), str(query.dtype))
      calls[(label, shape)] += 1
      return output

    setattr(module, name, counted)

  if options.trace_routing:
    npu_backend = importlib.import_module("cache_dit.attention.backends.npu")
    track(npu_backend, "npu_fusion_attention", "cache_dit_native_fusion_attention")
    if options.backend == "_mindiesd_laser":
      mindie_fas = importlib.import_module("mindiesd.layers.flash_attn.fused_attn_score")
      mindie_ops = importlib.import_module("mindiesd.layers._custom_ops")
      track(mindie_fas.torch_npu, "npu_fusion_attention", "mindiesd_fusion_attention")
      track(mindie_ops, "laser_attention", "mindiesd_laser_attention")

  options.output.mkdir(parents=True)
  measurements = []
  try:
    model.setup()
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
        frame_count = len(video.video)
      del output
  finally:
    if model.pipe is not None:
      model.close()

  packages = ["torch", "torch-npu", "diffusers", "mindiesd"]
  metrics = {
    "requested_backend":
    options.backend,
    "model_revision":
    options.model_path.name,
    "source":
    str(Path(cache_dit.__file__).resolve()),
    "device":
    platform.get_device_name(),
    "versions": {
      name: importlib.metadata.version(name)
      for name in packages
    },
    "prompt":
    PROMPT,
    "sampling":
    sampling,
    "actual_frames":
    frame_count,
    "runs":
    measurements,
    "operator_calls": [{
      "op": op,
      "q": q,
      "k": k,
      "dtype": dtype,
      "count": count
    } for (op, (q, k, dtype)), count in sorted(calls.items())],
  }
  (options.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
  main()
