# DBCache with MindIE-SD compilation

Run this benchmark in a matched Ascend environment with Cache-DiT, MindIE-SD, PyTorch,
torch-npu, and Diffusers. Use a single exclusive NPU and a complete local FLUX.1-dev
checkpoint. Record the checkpoint revision, image digest, CANN version, and Cache-DiT
commit alongside the results.

From the repository root, set `ASCEND_RT_VISIBLE_DEVICES` to the runtime selector
for the assigned device. If the container presents only one device, the selector
may be `0`; verify the host card and framework mapping in your environment.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

for arm in baseline dbcache compile both; do
  python bench/ascend/compile_dbcache.py --arm "$arm" \
    --model-path "$FLUX_DIR" --model-revision "$FLUX_REVISION" \
    --output ".tmp/ascend-compile/$arm"
done
```

The four arms use BF16 and the same `_native_npu` attention backend, prompts,
seeds, image dimensions, and step count. Each arm starts a fresh process. The
runner records the first request, a warmup pass across all prompts, individual
steady request times, and peak PyTorch allocated bytes. It synchronizes the NPU
before and after inference and saves images outside the timed region. Each
steady request resets the peak counter immediately before inference, so the
reported peak includes resident weights and allocations during that request.

Start with `--cases 1 --passes 1` to check that all arms run and both cache-enabled
arms actually have cache hits. Validate the image dimensions and compare the saved
images with the matching baseline by prompt and seed (PSNR, SSIM, and sample
inspection). Log each cache group's counts separately. If the cache hits differ
between `dbcache` and `both`, preserve their step lists when explaining latency.

With Cache-DiT's metrics dependencies installed, compare paired PNGs using:

```bash
run=.tmp/ascend-compile
for arm in dbcache compile both; do
  cache-dit-metrics psnr ssim --img-true "$run/baseline" --img-test "$run/$arm"
done
```

For compiler evidence, rerun the compiled arms separately with MindIE-SD debug
logging (`MINDIE_LOG_LEVEL=debug MINDIE_LOG_TO_FILE=false`) and inspect the
rewrite counts and fused operations. A message saying
the backend was selected does not prove that an operator pattern matched. An
independent NPU profile can confirm a fused operator executed when compiler logs
are inconclusive. Keep these diagnostic timings out of the formal comparison.
For a reversed-order repeat, change the arm list to `both compile dbcache baseline`
and use a fresh output root such as `.tmp/ascend-compile-reverse`. Check that the
timing direction is stable, and treat cold-start costs and steady-state latency
as separate observations.
