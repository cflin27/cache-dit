# Wan 2.2 attention on Ascend

This benchmark compares the two existing Cache-DiT attention backends on
Wan2.2-T2V-A14B-Diffusers. On a single idle Ascend NPU, use the same
checkpoint, runtime, prompt, seed, and sampling settings. DBCache, compile,
and quantization are disabled.

Run each backend in a fresh process and use a new output directory.

```bash
python bench/ascend/wan_attention.py "$WAN_WEIGHTS" _native_npu out/native --model-revision "$WAN_REV" --source-revision "$CDIT_SHA"
python bench/ascend/wan_attention.py "$WAN_WEIGHTS" _mindiesd_laser out/mindiesd --model-revision "$WAN_REV" --source-revision "$CDIT_SHA"
```

Each output contains an encoded video, its decoded frames before encoding, device-synchronized request times
excluding video encoding, and per-request peak currently allocated device
memory after resetting allocator peaks. Run again in reverse order to check
order effects. Compare emitted videos at the same frame rate, dimensions,
and frame count. Compute PSNR on the emitted frame arrays before encoding.

Repeat separately with `--trace-routing` and new output directories to
report forward counts for the high- and low-noise denoisers and the shapes
and call counts for each instrumented attention entry point. Check that both
`transformer` and `transformer_2` appear for the full A14B checkpoint. The runner
fails if an executed denoiser has no instrumented attention calls.
Capture a separate device profile before making a kernel-level claim.
Trace runs do not emit latency samples. A MindIE-SD runtime can map an
explicit Laser request to fused attention based on hardware and shape, so
classify the result by the measured operator calls. Record image digest,
package versions, checkpoint revision, device family, and tested Git SHA
alongside the raw metrics.
