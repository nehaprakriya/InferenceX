# GLM-5.2 MI355X Patches

Patches for the in-image sglang to improve e2e_norm_intvty_p90 on the
agentic-coding workload (DeepSeek-V3/GLM-5.2, MI355X, TP=4 EP=4 EAGLE, CONC=4).

## eagle-fused-accept-hip.patch

Enables the fused EAGLE accept (`chain_accept` Triton kernel) on HIP for
simulated acceptance mode. The existing code gates this kernel behind
`_is_cuda` because real verification needs cross-rank broadcasts that
only the non-fused path provides on HIP. However, simulated acceptance
is deterministic across all ranks (every rank accepts the same simulated
length), so the fused path is safe and eliminates 3 cross-rank broadcasts
per decode step.

**Target file**: `python/sglang/srt/speculative/eagle_utils.py`
(in-image sglang, function `_chain_accept_applies`)

**Apply inside container**:
```bash
cd /sgl-workspace/sglang
git apply /path/to/patches/eagle-fused-accept-hip.patch
```

## Companion patches (in separate repos)

These patches are in their respective forks and must be applied together
for the full gain:

- **nehaprakriya/sglang** PR #4: routed scaling factor fusion + MLA weight pre-scaling
- **nehaprakriya/aiter** PR #3: FlyDSL MoE stage1 kernel name fix

## Combined impact

All patches together: **+13.6% e2e_norm_intvty_p90** at CONC=4 on the
1-hour agentic-coding benchmark. Orthogonal to HiCache configuration.
