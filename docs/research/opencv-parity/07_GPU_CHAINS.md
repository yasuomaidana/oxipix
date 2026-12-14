# 07: Threads or WGPU: one operation against a chain

Ticket OXI-111. **Status: measured on a quiet machine** (1-minute load 9.4 at the start, 7.2 at the end), on one
machine. Raw output: [`results/gpu/gpu_chain_quiet.txt`](results/gpu/gpu_chain_quiet.txt). An earlier run at load 32 to
54 ([`gpu_chain_prelim_loaded.txt`](results/gpu/gpu_chain_prelim_loaded.txt)) is superseded; one of its conclusions was
wrong (see below). The `GpuContext::chain` measured here was an experiment; OXI-114 replaced it with `GpuChain`, and
`examples/gpu_chain.rs` now times the new builder (including its upload and readback).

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

## Results (ms, median of nine; Apple M3, 8 threads)

Single operation: the CPU on all threads against one GPU round trip.

| Operation | 640x480 | 1080p | 4K |
|---|---|---|---|
| 3x3 filter | cpu 0.35, gpu 0.82 | cpu 2.26, gpu 4.28 | cpu 9.26, gpu 14.77 |
| perspective warp | cpu 0.44, gpu 0.68 | cpu 2.71, gpu 4.23 | cpu 11.18, gpu 14.02 |

Chains: the CPU on all threads against the resident GPU chain (one upload, one submission, one readback).

| N | 640x480 filter | 1080p filter | 4K filter | 640x480 warp | 1080p warp | 4K warp |
|---|---|---|---|---|---|---|
| 1 | 0.35 / 0.87 | 2.26 / 3.21 | 9.26 / 15.53 | 0.44 / 0.63 | 2.71 / 3.64 | 11.18 / 14.80 |
| 2 | 0.74 / 1.01 | 4.35 / 3.80 | 16.91 / 18.87 | 0.88 / 0.74 | 5.84 / 3.47 | 21.80 / 17.86 |
| 4 | 1.33 / 1.14 | 8.79 / 7.37 | 31.88 / 21.09 | 1.81 / 0.92 | 10.45 / 3.97 | 42.38 / 17.52 |
| 8 | 2.71 / 1.59 | 17.43 / 7.77 | 65.70 / 31.15 | 3.58 / 1.17 | 21.58 / 5.73 | 81.22 / 23.07 |
| 16 | 5.74 / 2.50 | 34.86 / 12.96 | 138.40 / 52.03 | 7.01 / 1.91 | 48.33 / 8.71 | 170.94 / 32.42 |

(each cell: CPU all threads / GPU chain). Upload and readback alone cost 0.6 ms at 640x480, 3.1 ms (filter run) and
2.7 ms (warp run) at 1080p, and 9.8 to 10.4 ms at 4K.

## Verdict

- **One operation: threads win.** At every size, for both the filter and the warp, the CPU on all threads beats one GPU
  round trip (1.25 to 2.3 times faster). The transfer alone costs more than the kernel.
- **Chains: WGPU wins.** The break-even N, where the resident chain first beats all threads, is 2 for warps at every
  size, 2 for filters at 1080p, and 4 for filters at 640x480 and 4K. At N = 16 the chain is 2.3 to 5.5 times faster.
  Calling the GPU once per operation never beats the threads.
- **Decision rule met** (N* <= 8 at 1080p): the resident `GpuImage` and the chain builder (OXI-113, OXI-114) are worth
  building.

**Correction.** The loaded run reported that one warp was already faster on the GPU (9.8 ms against 28.7 ms at 1080p).
On the quiet machine the CPU warp takes 2.7 ms against the GPU's 4.2 ms: the load had slowed the CPU threads by about ten
times and the GPU hardly at all. Timings taken on a loaded machine are not evidence for this kind of question.

## Caveats

- One machine with unified memory. A discrete GPU pays PCIe copies; its break-even will be higher and needs its own run.
- The CPU chain here runs the operations one after the other over the whole picture. A CPU chain that carries a stripe of
  rows through all of them (OXI-114) will be faster, and these break-even points must be measured again against it.
- The CPU warp measured is main's f32 kernel; the fixed-point kernel of OXI-119 is faster on one thread, which moves the
  warp break-even up if it also wins on all threads.
- `gpu chain` creates a bind group and uniform buffers per step; pooling will lower the small-N times.
