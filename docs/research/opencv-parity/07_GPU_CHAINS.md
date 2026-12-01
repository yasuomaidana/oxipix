# 07: Threads or WGPU: one operation against a chain

Ticket OXI-111. **Status: preliminary.** The numbers below were taken at a load average of 54 falling to 32 (the plan
asks for under 10), so read them as direction, not as figures. They are replaced by a quiet-machine run before any
decision that costs work (OXI-113, OXI-114) is taken. Raw output:
[`results/gpu/gpu_chain_prelim_loaded.txt`](results/gpu/gpu_chain_prelim_loaded.txt).

## The theory

For one operation the multithreaded CPU is faster than WGPU, and for a chain of operations WGPU is faster, because a
chain pays upload and readback once.

## Method

`cargo run --release --example gpu_chain --features gpu,parallel` (`examples/gpu_chain.rs`). RGBA pictures of 640x480,
1080p and 4K; chains of N = 1, 2, 4, 8, 16 operations of two kinds: a 3x3 filter (alternating blur and sharpen) and a
perspective warp. Arms, in milliseconds (median of nine runs after two warm-ups):

| Arm | What it times |
|---|---|
| cpu 1t, cpu all | the `imgproc` kernels (`filter2d`, `warp_perspective`) one after the other, on one thread and on every thread (8) |
| gpu rt | today's `gpu_filter3x3` / `gpu_warp_perspective` per operation, each with upload and readback |
| gpu chain | one upload, N dispatches in one command encoder over two ping-pong buffers, one readback (`GpuContext::chain`, hidden and experimental) |
| transfer | the chain with no operation: upload and readback only |

Machine: Apple M3 (8 CPU threads, unified memory). One machine; a discrete GPU pays PCIe copies and will look worse.

## Preliminary results (load 54 to 32)

Single operation, GPU round trip against the CPU on all threads:

| Operation | 640x480 | 1080p | 4K |
|---|---|---|---|
| 3x3 filter | cpu 0.50, gpu 1.14 | cpu 2.69, gpu 6.02 | cpu 14.3, gpu 21.3 |
| warp | cpu 2.26, gpu 2.57 | cpu 28.7, gpu 9.8 | cpu 32.7, gpu 18.0 |

Chain of N 3x3 filters, GPU chain against the CPU on all threads (gpu rt in brackets):

| N | 640x480 | 1080p | 4K |
|---|---|---|---|
| 1 | cpu 0.50, gpu 1.12 | cpu 2.69, gpu 4.48 | cpu 14.3, gpu 20.0 |
| 4 | cpu 2.04, gpu 1.69 | cpu 10.4, gpu 8.2 (rt 26.9) | cpu 89, gpu 38.7 (rt 117) |
| 16 | cpu 6.2, gpu 3.6 (rt 19.2) | cpu 46.7, gpu 14.8 (rt 100.9) | cpu 502, gpu 69.6 (rt 507) |

Chain of N warps: the GPU chain beats the CPU on all threads from N = 1 or 2 at 1080p (8.3 against 28.7 ms at N = 1;
13.9 against 124.8 ms at N = 16) and at 4K (21.6 against 32.7 at N = 1; 34.5 against 427 at N = 16).

## What this suggests (to be confirmed on a quiet machine)

- **The first half holds for light operations.** One 3x3 filter is 2 to 2.4 times faster on all threads than through the
  GPU at every size, because the upload and readback cost more than the kernel (transfer alone is 2.8 ms at 1080p and
  15 ms at 4K).
- **It fails for heavy operations.** One perspective warp is already faster on the GPU at 1080p (9.8 against 28.7 ms).
  The CPU warp does a per-pixel division and bilinear sample, and the GPU does it in parallel with little data per pixel.
- **The second half holds.** The resident chain is nearly flat in N (3x3 filters at 1080p: 4.5 ms at N = 1, 14.8 ms at
  N = 16), while the CPU grows linearly. The break-even for 3x3 filters is N of about 4 at 1080p and 4K, and 8 to 16 at
  640x480. Calling the GPU once per operation (gpu rt) is never better than the CPU on all threads for 3x3 filters.
- **So the adapters are worth building, with a rule of thumb:** a chain of light 3x3 operations needs about four or more
  steps (more at small sizes) to beat the threads; heavy operations (warp, bilateral, large kernels, CLAHE) win from the
  first step on a large picture.

## Caveats

- Load average 54 to 32, not under 10. Several rows are visibly noisy (the warp "transfer" value at 640x480 is larger
  than the chain that includes it; 4K at N = 4 and 8 for the CPU is not monotone).
- The CPU baselines are the current `imgproc` kernels unfused. A CPU chain that runs stripe by stripe through all
  operations (OXI-114, T5) will be faster than the numbers above, and the comparison must be redone with it.
- One GPU, unified memory. A discrete GPU needs its own run before the rule of thumb is published.
- `gpu chain` uses one compute pass per operation with a fresh bind group and uniform buffers each time; pooling will
  lower the small-N figures.

## Decision

Provisional: build the resident `GpuImage` and the chain builder (OXI-113, OXI-114), starting with the heavy operations,
and re-measure on a quiet machine, against the stripe-fused CPU chain, before the numbers go into the guide.
