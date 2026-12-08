"""Measure four DBCache and MindIE-SD compile configurations on one Ascend NPU."""

import argparse
import hashlib
import importlib.metadata
import json
import statistics
from pathlib import Path
from time import perf_counter

PROMPTS = (
  "A red bicycle next to a blue door in warm afternoon light.",
  "Three ceramic bowls on a white table, soft reflected light.",
  "A lighthouse on a rocky coast at dawn, watercolor on paper.",
)
ARMS = {
  "baseline": (),
  "dbcache": ("--cache-config", ),
  "compile": ("--compile", ),
  "both": ("--cache-config", "--compile"),
}
PACKAGES = ("torch", "torch-npu", "diffusers", "mindiesd")


def main():
  """Load through the generate CLI and record synchronized per-request results."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--arm", choices=ARMS, required=True)
  parser.add_argument("--model", default="flux")
  parser.add_argument("--model-path", type=Path, required=True)
  parser.add_argument("--model-revision", required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--height", type=int, default=1024)
  parser.add_argument("--width", type=int, default=1024)
  parser.add_argument("--steps", type=int, default=28)
  parser.add_argument("--cases", type=int, choices=range(1, len(PROMPTS) + 1), default=3)
  parser.add_argument("--warmup-passes", type=int, default=1)
  parser.add_argument("--passes", type=int, default=3)
  parser.add_argument("--cache-config", default="DBCache,fn=1,bn=0,rdt=0.12,ws=4,mcc=3")
  options = parser.parse_args()
  if min(options.height, options.width, options.steps, options.warmup_passes, options.passes) < 1:
    parser.error("dimensions, steps, and pass counts must be positive")
  if not options.model_path.is_dir():
    parser.error("--model-path must point to a local checkpoint directory")
  if options.output.exists():
    parser.error("--output must be a new directory")

  import cache_dit
  import torch
  from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
  from cache_dit.cli.generate import add_selector_args, resolve_selector
  from cache_dit.cli.registers import ModelRegistry, TaskType
  from cache_dit.compile.utils import mindiesd_compile_available
  from cache_dit.platforms import current_platform as platform

  if platform.device_type != "npu" or platform.device_count() != 1:
    parser.error("make exactly one Ascend NPU visible before invoking the script")
  arm = ARMS[options.arm]
  if "--compile" in arm and not mindiesd_compile_available():
    parser.error("compiled arms require MindieSDBackend on Ascend")

  package_file = Path(cache_dit.__file__).resolve()
  source_files = ("cli/compile.py", "cli/optimize.py", "compile/utils.py")
  source_sha256 = {
    name: hashlib.sha256((package_file.parent / name).read_bytes()).hexdigest()
    for name in source_files
  }
  versions = {name: importlib.metadata.version(name) for name in PACKAGES}

  cli_args = [
    options.model,
    "--model-path",
    str(options.model_path),
    "--attn-config",
    "type=_native_npu",
    "--sampling-config",
    f"H={options.height},W={options.width},steps={options.steps},seed=1729",
    "--prompt",
    PROMPTS[0],
  ]
  for flag in arm:
    cli_args.append(flag)
    if flag == "--cache-config":
      cli_args.append(options.cache_config)
  model_parser = get_base_args(parse=False)
  add_selector_args(model_parser)
  args = maybe_postprocess_args(resolve_selector(model_parser, model_parser.parse_args(cli_args)))
  if ModelRegistry.get_task(args.model) != TaskType.T2I:
    parser.error("--model must select a registered text-to-image model")
  model = ModelRegistry.get_model(args, args.model)
  if model.init_config.torch_dtype != torch.bfloat16:
    parser.error("the selected model must load BF16 weights")

  options.output.mkdir(parents=True)
  try:
    platform.synchronize()
    setup_start = perf_counter()
    model.setup()
    platform.synchronize()
    setup_s = perf_counter() - setup_start
    warmups = []
    samples = []
    for phase, passes, rows in (
      ("warmup", options.warmup_passes, warmups),
      ("measure", options.passes, samples),
    ):
      for repeat in range(passes):
        for case, prompt in enumerate(PROMPTS[:options.cases]):
          seed = 1729 + case
          request = dict(model.input_kwargs, prompt=prompt)
          platform.synchronize()
          platform.reset_peak_memory_stats()
          start = perf_counter()
          output = model.infer(request, seed=seed)
          platform.synchronize()
          row = {
            "case": case,
            "repeat": repeat,
            "seed": seed,
            "prompt": prompt,
            "inference_s": perf_counter() - start,
            "peak_allocated_bytes": platform.max_memory_allocated(),
          }
          if phase == "measure":
            row["cache_groups"] = [{
              "cached_steps": list(stats.cached_steps),
              "cached_count": stats.accumulated_cached_steps,
              "executed_steps": stats.accumulated_executed_steps,
              "transformer_calls": stats.accumulated_transformer_executed_steps
            } for stats in cache_dit.summary(model.pipe, logging=False) if stats.cache_options]
            if repeat == 0:
              image = model.images_from_output(output)
              if image.size != (options.width, options.height):
                raise RuntimeError(f"Unexpected output size: {image.size}")
              image.save(options.output / f"case-{case:02d}.png")
          del output
          rows.append(row)
          print(json.dumps({"phase": phase, **row}), flush=True)

    times = [row["inference_s"] for row in samples]
    metrics = {
      "arm": options.arm,
      "model": args.model,
      "model_revision": options.model_revision,
      "pipeline": type(model.pipe).__name__,
      "device": platform.get_device_name(),
      "cache_dit_source": str(package_file),
      "source_sha256": source_sha256,
      "cache_dit_version": cache_dit.__version__,
      "versions": versions,
      "height": options.height,
      "width": options.width,
      "steps": options.steps,
      "attention": "_native_npu",
      "cache_config": options.cache_config if "--cache-config" in arm else None,
      "compile": "--compile" in arm,
      "setup_s": setup_s,
      "first_request_s": warmups[0]["inference_s"],
      "warmups": warmups,
      "samples": samples,
      "mean_s": statistics.mean(times),
      "median_s": statistics.median(times),
      "range_s": [min(times), max(times)],
      "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in samples),
    }
    (options.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
  finally:
    if model.pipe is not None:
      model.close()


if __name__ == "__main__":
  main()
