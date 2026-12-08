# Memory-Aware Agent Serving

**CSE 291A: Systems for LLMs and AI Agents**

This project studies how to serve multi-step LLM agents efficiently under limited compute and memory.

The project began with a fixed-concurrency FIFO serving baseline. Phase 1 showed that increasing concurrency improves throughput until the server becomes compute/decode saturated, while process memory remains relatively flat because `llama.cpp` preallocates KV-cache capacity.

Based on these findings, Phase 2 shifts toward **KV-cache management during agent tool pauses**.

The main question is:

> When an agent pauses for a tool call, should its KV cache remain resident, be saved and restored later, or be discarded and recomputed when the agent resumes?

We evaluate several KV-management policies using controlled microbenchmarks, realistic agent traces, and a real ReAct agent workload.

## Key results

- Tail-aware min-waste cuts mean non-tool latency by 31–33% vs. the llama-server default and 13–17% vs. always-offload (RTX 5070, held-out TraceLab), with 44–63% fewer disk writes.
- It beats baselines tuned on dev traces and is best in all five boundary conditions.
- Independent M3 Pro reproduction: 79.8% vs. default, 14.2% vs. offload.
- No benefit on a HotpotQA ReAct agent, where each step adds more new tokens than it reuses.

---

# Phase 1: FIFO Baseline and Characterization

Phase 1 implements a fixed-concurrency FIFO serving baseline using:

- **Model:** Qwen2.5-1.5B-Instruct
- **Quantization:** Q4_K_M
- **Runtime:** `llama.cpp`
- **Scheduler:** FIFO with fixed client-side concurrency
- **Server parallelism:** 8 inference slots

The workload contains:

- short-context / short-output requests,
- long-context requests,
- long-output requests,
- multi-step tasks with controlled tool delays.

We sweep approximate context sizes of:

```text
1k, 2k, 4k tokens
```

and concurrency levels:

```text
1, 2, 4, 8, 16, 32
```

Each configuration is repeated across multiple trials with fixed-seed ordering and controlled reusable cache state.

## Phase 1 Metrics

We instrument both individual model requests and complete agent tasks.

Collected metrics include:

- task completion time,
- queueing time,
- execution time,
- throughput,
- p50 / p95 / p99 completion latency,
- prompt and output token counts,
- request-level timing,
- TTFT,
- TPOT,
- peak process memory,
- VRAM when available,
- failures and timeouts.

## Phase 1 Findings

### Throughput improves with concurrency, then saturates

Throughput increases substantially from concurrency 1 to 16, but changes very little between concurrency 16 and 32.

For the ~1k workload:

```text
Concurrency 1:  ~0.43 tasks/s
Concurrency 16: ~1.50 tasks/s
Concurrency 32: ~1.49 tasks/s
```

The same plateau appears for larger contexts.

### Execution time continues increasing after saturation

Higher concurrency reduces FIFO queueing, but active requests increasingly compete for the same inference capacity.

For the ~4k workload, mean execution time grows from approximately:

```text
Concurrency 1:   ~3 s
Concurrency 8:  ~10.5 s
Concurrency 16: ~18 s
Concurrency 32: >31 s
```

Once the server is saturated, additional concurrency mainly increases contention rather than completed work.

### Longer contexts are more expensive

Longer-context workloads consistently show:

- lower throughput,
- higher execution time,
- higher completion latency,
- higher tail latency.

### Process memory remains mostly flat

Peak process memory remains around roughly 1.9–2.0 GB across most Phase 1 configurations.

This is largely because `llama.cpp` preallocates KV-cache capacity, so process RSS is not a strong signal of changing request pressure.

### Prefix caching materially affects serving cost

Earlier experiments reused cached prompt state across trials, causing repeated long-context requests to appear artificially cheap.

Final Phase 1 experiments therefore clear reusable state between trials.

### No failures were observed

```text
Failure rate: 0%
```

## Phase 1 Bottleneck

The dominant bottleneck in the Phase 1 setup is **decode / compute capacity rather than physical memory exhaustion**.

Throughput largely saturates around concurrency 16 while execution time continues increasing. Simple adaptive concurrency based only on process memory therefore has little useful signal in this runtime.

These results motivated the Phase 2 shift toward direct management of KV state across agent steps.

---

# Phase 2: KV Management During Agent Tool Pauses

Multi-step agents alternate between model inference and external tool calls. While an agent waits for a tool result, its model state may remain unused even though other agents need inference capacity.

At each pause, we consider several possible behaviors:

- **Preserve:** keep the slot and KV state reserved
- **Release:** free the slot and reuse the KV only if it survives; otherwise recompute
- **SSD offload:** explicitly save KV state and restore it when the agent resumes
- **Recompute:** discard state and rebuild the prefix later

We also characterize the cost of host/CPU prompt caching. CPU cache behavior is measured, but CPU offload is not currently a standalone scheduling policy.

The goal is to minimize unnecessary recomputation, transfer overhead, slot contention, and memory occupancy while maintaining low latency.

---

# Experimental Hardware

Results in this repository were collected on two laptops. Hardware is reported alongside results because recomputation and KV-transfer costs are platform dependent. Results from the two machines are reported separately and never combined.

## RTX 5070 main platform

Phase 2 policy development, the main held-out baseline comparison (`results/replay/test`, `results/replay/tail_test`), the boundary study, the idle-period sweep, and the HotpotQA ReAct agent were run on:

```text
Machine:         ASUS TUF Gaming F16 (FX608JPR)
CPU:             Intel Core i7-14650HX (16 cores, 24 threads)
Memory:          16 GB RAM
GPU:             NVIDIA RTX 5070 Laptop GPU, 8 GB dedicated VRAM
OS:              Windows 11
llama.cpp:       build 11748 (CUDA)
```

## Apple M3 Pro reproduction machine

The Phase 1 concurrency sweep and the independent reproduction of the held-out comparison were run on:

```text
Machine:         14-inch MacBook Pro
Model ID:        Mac15,6
Model number:    MRX33LL/A
Chip:            Apple M3 Pro
CPU:             11 cores
                 5 performance + 6 efficiency
GPU:             14-core integrated Apple GPU
Memory:          18 GB unified memory
Metal support:   Metal 4
Architecture:    Darwin arm64
```

`llama.cpp` version:

```text
version: 0.7.0
build:   11669
commit:  620d2225c
```

Because Apple Silicon uses **unified memory**, the GPU does not have a separate dedicated VRAM pool. CPU and GPU allocations share the same physical memory.

Results from different machines are kept separate because the relative cost of recomputation, storage transfer, and KV reuse depends strongly on the hardware. Recomputation is about 6x more expensive on the M3 Pro than on the RTX 5070.

---

# Memory Measurement Methodology

Memory numbers are reported according to what the platform exposes.

### Process memory

Process RSS is collected using `psutil`.

On macOS, RSS reflects process memory within Apple's unified-memory architecture and should **not** be interpreted as dedicated GPU VRAM.

### NVIDIA GPU memory

When NVIDIA hardware is available, VRAM is collected using NVML through `nvidia-ml-py`.

### KV-cache size

Phase 2 directly measures KV-cache file size through the KV cost probe.

This lets us report:

- bytes per token,
- approximate KV size for different context lengths,
- save/restore cost,
- recomputation cost,
- host-cache behavior.

These measurements are more directly relevant to the Phase 2 problem than process RSS alone.

---

# KV Cost Characterization

We directly measure:

- KV size per token,
- recomputation cost,
- KV preserve/reuse cost,
- SSD save cost,
- SSD restore cost,
- host-cache reuse cost,
- TTFT,
- TPOT.

These measurements provide the cost model used by the Phase 2 policies.

## M3 Pro KV cost results

Median values over three repeats:

| Context | KV size | Recompute | Preserve | SSD save | SSD restore | Host-cache prefill | Host-cache wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| ~1k | 28.5 MiB | 776 ms | 21.6 ms | 7.6 ms | 2.6 ms | 22.4 ms | 30.4 ms |
| ~2k | 56.3 MiB | 1,536 ms | 23.6 ms | 14.3 ms | 5.0 ms | 23.4 ms | 41.5 ms |
| ~4k | 112.7 MiB | 3,337 ms | 26.3 ms | 30.9 ms | 10.2 ms | 26.8 ms | 72.4 ms |

The measured KV footprint is approximately:

```text
~28.2 KiB per token
```

which scales almost linearly:

```text
~1k context  -> 28.5 MiB
~2k context  -> 56.3 MiB
~4k context  -> 112.7 MiB
```

The key observation is that recomputation becomes much more expensive as context grows, while retaining or recovering KV state remains comparatively cheap.

For a ~4k context:

```text
Recompute:              ~3.34 s
Preserve/reuse:          ~26 ms
SSD save + restore:      ~41 ms
Host-cache prefill:      ~27 ms
Host-cache wall time:    ~72 ms
```

This cost gap strongly motivates retaining or offloading KV state rather than recomputing long prefixes whenever possible.

The host-cache experiment also successfully reused essentially the full prefix:

```text
~1k: ~1030 cached tokens
~2k: ~2050 cached tokens
~4k: ~4110 cached tokens
```

---

# Idle-Period Sweep

We measure how tool-call duration affects retained KV state and the cost of resuming an agent.

This directly studies the Phase 2 tradeoff:

- short pauses may favor retaining KV,
- longer pauses create more opportunity for another agent to use the slot,
- displaced state may need to be restored or recomputed.

Example:

```bash
python -m src.run_experiment \
  --concurrency 1 4 8 16 \
  --context-repeats 90 \
  --agent-history \
  --tool-delay 2 \
  --output-dir results/runs/idle_sweep_delay2
```

Multiple delay runs can be summarized with:

```bash
python analysis/idle_sweep.py \
  results/runs/idle_sweep_delay0.5 \
  results/runs/idle_sweep_delay2 \
  results/runs/idle_sweep_delay8
```

---

# Trace-Driven Evaluation

We use a scaled TraceLab workload derived from real coding-agent traces.

The workload preserves important agent characteristics including:

- multi-step request sequences,
- real tool-call timing patterns,
- context growth,
- model pauses,
- reusable prefixes,
- heterogeneous episode lengths.

Trace replay makes a KV-management decision at each agent pause.

The prepared workload is stored in:

```text
workloads/tracelab_episodes.json
```

---

# Phase 2 Policies

Implemented policies include:

### `preserve`

Always keep the agent's slot and KV state reserved.

### `release`

Release the slot during a tool call.

If the cached state is overwritten before the agent returns, its context must be recomputed.

This approximates `llama-server`'s default behavior.

### `offload`

Explicitly save KV state to disk at every tool pause and restore it on return.

### Fixed admission

Limit the number of concurrently active episodes using:

```text
--max-active K
```

### TTL

Retain state for a fixed time-to-live before allowing it to be reclaimed.

### Min-waste

Make reclaim decisions using measured costs such as:

- recomputation cost,
- transfer cost,
- expected pause duration,
- current slot demand,
- expected future reuse.

### Tail-aware min-waste

The current strongest policy extends min-waste with a tail-aware estimate.

If an agent has already waited longer than predicted, the elapsed wait provides evidence that the current tool call belongs to the heavy tail of the duration distribution.

The final policy also uses **ready-step priority** so agents that have returned from tools can resume promptly.

---

# Running Phase 2

Phase 2 uses a tighter KV budget so active agents can outnumber available slots.

Start a four-slot server:

```bash
mkdir -p results/slot_cache_phase2

llama-server \
  -hf Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M \
  --host 127.0.0.1 \
  --port 8090 \
  -c 16384 \
  -np 4 \
  -ngl 99 \
  --cache-ram 0 \
  --slot-save-path results/slot_cache_phase2
```

Verify:

```bash
curl http://127.0.0.1:8090/health
curl http://127.0.0.1:8090/slots
```

## Held-out TraceLab evaluation

Final policy:

```bash
python -m src.agent_replay \
  --policy min_waste \
  --split test \
  --server-url http://127.0.0.1:8090 \
  --save-dir results/slot_cache_phase2 \
  --arrival-rate 0.6 \
  --ready-priority \
  --tail-aware \
  --trials 5 \
  --seed 42 \
  --output-dir results/phase2_minwaste_test
```

Release/default baseline:

```bash
python -m src.agent_replay \
  --policy release \
  --split test \
  --server-url http://127.0.0.1:8090 \
  --save-dir results/slot_cache_phase2 \
  --arrival-rate 0.6 \
  --trials 5 \
  --seed 42 \
  --output-dir results/phase2_release_test
```

Always-offload baseline:

```bash
python -m src.agent_replay \
  --policy offload \
  --split test \
  --server-url http://127.0.0.1:8090 \
  --save-dir results/slot_cache_phase2 \
  --arrival-rate 0.6 \
  --trials 5 \
  --seed 42 \
  --output-dir results/phase2_offload_test
```

---

# RTX 5070 Main Results

Held-out TraceLab test split, 4 slots, 5 trials per configuration. Values are p50 completion / mean non-tool time in seconds; tokens computed are at rate 0.6.

| Policy | Rate 0.3 | Rate 0.6 | Tokens computed |
| --- | --- | --- | --- |
| Release (default) | 32.9 / 14.3 | 42.7 / 22.1 | 280k |
| Admission K=6 (best on dev) | 48.3 / 27.4 | 59.5 / 34.5 | 75k |
| Preserve | 90.4 / 59.7 | 101.0 / 69.9 | 38k |
| TTL 1 s | 38.3 / 14.6 | 47.5 / 21.5 | 119k |
| Offload | 27.8 / 11.6 | 35.2 / 17.5 | 38k |
| **Tail-aware min-waste** | **26.5 / 9.6** | **31.5 / 15.2** | **38k** |

Tail-aware min-waste (with ready-step priority) reduces mean non-tool time by 33% (95% CI 28–38%) at rate 0.3 and 31% (25–37%) at rate 0.6 relative to release, and by 17% (14–20%) and 13% (8–18%) relative to always-offload. It saves KV to disk only when a slot is needed: 78 and 118 saves per trial versus 211 for offload (44–63% fewer).

Every trial of every policy completes all 20 test episodes with no failed or timed-out requests.

Boundary study (`results/replay/boundary/`, rate 0.6, 3 trials): the policy beats both release and offload in all five conditions (2, 4, and 8 slots; tool times x0.3; half of the model on CPU). The gain grows with recomputation cost and shrinks with more slots.

Data: `results/replay/test/`, `results/replay/tail_test/`, `results/replay/summary.md`.

---

# M3 Pro Reproduction Results

At repository commit:

```text
07074dd412ba3593706ab37e2810cbadd1c8ab2a
```

we independently reran the held-out TraceLab test evaluation on the Apple M3 Pro machine described above.

Configuration:

```text
Split:          test
Arrival rate:   0.6 episodes/s
Trials:         5
Server slots:   4
Policy:         tail-aware min-waste + ready-step priority
```

## Aggregate results

| Policy | Mean non-tool time | Computed tokens | Mean slot wait |
|---|---:|---:|---:|
| **Tail-aware min-waste** | **54.26 s** | **38,251** | **2.90 s** |
| Always offload | 63.22 s | 38,251 | 3.55 s |
| Release / default | 268.51 s | 377,816 | 16.97 s |

The release/default policy performs substantially more recomputation:

```text
Release/default computed tokens:    ~377,816
Tail-aware min-waste computed:      ~38,251
```

while the tail-aware policy eliminates return-time KV recomputation in these trials.

All evaluated policies produced:

```text
0 output mismatches
```

---

# Statistical Significance

We use paired bootstrap confidence intervals over matched episodes.

Each policy replays the same test episodes with the same arrival seeds, allowing per-episode paired comparison.

## Tail-aware min-waste vs release/default

Mean non-tool latency:

```text
Tail-aware min-waste: 54.26 s
Release/default:      268.51 s
```

Relative reduction:

```text
79.8% lower mean non-tool latency
95% CI: 77.0% to 82.4% lower
```

Paired difference:

```text
-214.24 s
95% CI: -221.22 s to -206.86 s
```

Median completion-time difference:

```text
-232.96 s
95% CI: -238.59 s to -225.64 s
```

The confidence interval excludes zero.

## Tail-aware min-waste vs always-offload

Mean non-tool latency:

```text
Tail-aware min-waste: 54.26 s
Always offload:       63.22 s
```

Relative reduction:

```text
14.2% lower mean non-tool latency
95% CI: 10.4% to 18.2% lower
```

Paired difference:

```text
-8.96 s
95% CI: -11.53 s to -6.60 s
```

Median completion-time difference:

```text
-5.41 s
95% CI: -8.68 s to -1.72 s
```

This confidence interval also excludes zero.

These M3 Pro results show that the adaptive policy is better not only than release/recompute behavior, but also than blindly offloading every paused agent.

The exact magnitude of the improvement is hardware dependent and should not be directly combined with results from the RTX 5070 Laptop GPU.

---

# Real Agent Evaluation

We also evaluate the policies using a real **ReAct agent on HotpotQA**.

This provides an end-to-end tool-using agent workload rather than a replay-only benchmark.

The prepared task set is:

```text
workloads/hotpotqa_tasks.json
```

Example:

```bash
python -m src.react_agent \
  --policy min_waste \
  --tail-aware \
  --ready-priority \
  --split test \
  --arrival-rate 2 \
  --trials 3 \
  --save-dir SLOT_DIR
```

On this workload (RTX 5070), KV policies give no benefit. With two retrieved paragraphs, release is within 0.1 s of the fastest policy in p50 at 1, 2, and 4 questions/s. Returning full search pages makes contexts longer but slower under KV policies: at 2 questions/s, offload is 35%, min-waste 52%, and TTL 97% slower than release.

The reason is the ratio of reusable context to new tokens per step:

| Workload | Reusable | New | Ratio | Calls/episode |
| --- | --- | --- | --- | --- |
| TraceLab | 2,417 | 17 | 18.7x | 11.6 |
| HotpotQA, 2 paragraphs | 359 | 258 | 1.9x | 2.4 |
| HotpotQA, full page | 354 | 1,373 | 0.4x | 2.1 |

KV management is most valuable when each step reuses much more context than it adds and many steps follow.

---

# KV Cost Probe

Example server configuration for KV characterization:

```bash
mkdir -p results/slot_cache_kvprobe

llama-server \
  -hf Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M \
  --host 127.0.0.1 \
  --port 8090 \
  -c 32768 \
  -np 4 \
  -ngl 99 \
  --cache-ram 0 \
  --slot-save-path results/slot_cache_kvprobe
```

Run:

```bash
python experiments/kv_cost_probe.py \
  --server http://127.0.0.1:8090 \
  --lengths 1024 2048 4096 \
  --repeats 3 \
  --label m3pro_f16 \
  --out results/kv_cost/m3pro_f16 \
  --save-dir results/slot_cache_kvprobe
```

For host-cache characterization, restart the server with host cache enabled and run:

```bash
python experiments/kv_cost_probe.py \
  --server http://127.0.0.1:8090 \
  --lengths 1024 2048 4096 \
  --repeats 3 \
  --label m3pro_hostcache \
  --out results/kv_cost/m3pro_hostcache \
  --save-dir results/slot_cache_hostprobe \
  --host-cache
```

---

# Analysis

| Script | Purpose |
| --- | --- |
| `analysis/analyze.py` | Phase 1 aggregate analysis and plots |
| `analysis/ttft_tpot.py` | TTFT / TPOT analysis |
| `analysis/idle_sweep.py` | Idle-period and KV-retention analysis |
| `analysis/compare_policies.py` | Phase 2 policy comparison |
| `analysis/significance.py` | Paired bootstrap confidence intervals |
| `analysis/explain_tail.py` | Predicted vs. actual tool time and reclaim behavior |
| `analysis/plot_boundary.py` | Boundary-condition experiments |
| `analysis/answer_agreement.py` | Real-agent answer agreement |

Example policy comparison:

```bash
python analysis/compare_policies.py results
```

Example significance analysis:

```bash
python analysis/significance.py \
  results/phase2_m3pro_compare \
  --baseline release \
  --bootstrap 10000 \
  --seed 42 \
  --out results/significance_vs_release.csv
```

---

# Results Map

| Folder | Experiment |
| --- | --- |
| `results/runs/` | Phase 1 sweeps and idle-period experiments |
| `results/kv_cost/` | KV cost characterization |
| `results/idle_sweep/` | KV reuse across tool pauses |
| `results/replay/m3` | Early policy development (RTX 5070) |
| `results/replay/m4_dev` | Development-split tuning (RTX 5070) |
| `results/replay/tail_dev` | Tail-aware development experiments (RTX 5070) |
| `results/replay/test` | Held-out policy evaluation (RTX 5070) |
| `results/replay/tail_test` | Held-out tail-aware evaluation (RTX 5070) |
| `results/replay/boundary/` | Boundary-condition studies (RTX 5070) |
| `results/react/` | ReAct / HotpotQA evaluation (RTX 5070) |
| `results/phase2_minwaste_test/` | M3 Pro min-waste reproduction |
| `results/phase2_offload_test/` | M3 Pro offload reproduction |
| `results/phase2_release_test/` | M3 Pro release reproduction |
| `results/significance_vs_release.csv` | M3 Pro paired bootstrap vs release |
| `results/significance_vs_offload.csv` | M3 Pro paired bootstrap vs offload |

---

# Data Sources

## TraceLab

TraceLab coding-agent trace dataset, SyFI Lab, University of Washington, CC BY 4.0.

The repository contains a scaled sample at:

```text
workloads/tracelab_episodes.json
```

To rebuild it, download `syfi_coding_trace.jsonl.gz` from TraceLab release v0.0.2 and run:

```bash
python scripts/prepare_tracelab.py <path>
```

## HotpotQA

HotpotQA, Yang et al., EMNLP 2018, CC BY-SA 4.0.

The repository contains a 60-question sample of the distractor validation split:

```text
workloads/hotpotqa_tasks.json
```

---

# Repository Structure

```text
.
├── analysis/
│   ├── analyze.py
│   ├── answer_agreement.py
│   ├── compare_policies.py
│   ├── explain_tail.py
│   ├── idle_sweep.py
│   ├── plot_boundary.py
│   ├── significance.py
│   └── ttft_tpot.py
│
├── experiments/
│   └── kv_cost_probe.py
│
├── results/
│
├── scripts/
│   ├── prepare_hotpotqa.py
│   └── prepare_tracelab.py
│
├── src/
│   ├── agent_replay.py
│   ├── client.py
│   ├── gpu_memory.py
│   ├── kv_manager.py
│   ├── metrics.py
│   ├── react_agent.py
│   ├── run_experiment.py
│   ├── scheduler.py
│   └── workload.py
│
├── workloads/
│   ├── hotpotqa_tasks.json
│   └── tracelab_episodes.json
│
├── PROJECT_REPORT1027.md
├── README.md
└── requirements.txt
```

---

# Reproducibility

The project includes:

- fixed-seed trial ordering,
- repeated trials,
- explicit server configuration logging,
- cache clearing between trials,
- request-level timing and token statistics,
- TTFT / TPOT measurement,
- failure and timeout tracking,
- separate output directories,
- development/test split evaluation,
- output-token consistency checks,
- policy-decision overhead measurements,
- held-out test evaluation,
- paired episode-level bootstrap confidence intervals.

Earlier experiments showed that reusable prompt caches can significantly distort context-size comparisons, so reported measurements explicitly control reusable state where appropriate.

Results should always be reported together with:

- machine / GPU model,
- total system or unified memory,
- GPU VRAM when applicable,
- `llama.cpp` build,
- model and quantization,
- server context size,
- number of slots,
- KV-cache configuration,
- memory measurement method.

---

# Phase 2 Milestones

| Date | Milestone |
| --- | --- |
| Oct. 26, 2026 | Added KV cost characterization and TTFT / TPOT analysis |
| Oct. 26, 2026 | Added idle-period sweep and scaled TraceLab workload |
| Oct. 26, 2026 | Added per-pause KV trace replay |
| Oct. 26, 2026 | Added on-demand min-waste and TTL tuning |
| Oct. 26, 2026 | Added held-out test evaluation |
| Oct. 26, 2026 | Added real ReAct agent on HotpotQA |
| Oct. 26, 2026 | Added tail-aware min-waste reclaim |
| Oct. 27, 2026 | Merged Phase 2 KV-policy implementation and documented results |
| Nov. 17, 2026 | Independently reproduced the held-out TraceLab policy comparison on Apple M3 Pro |
| Nov. 17, 2026 | Added M3 Pro KV size, recompute, save/restore, and host-cache characterization |
| Nov. 17, 2026 | Added paired bootstrap confidence intervals for the M3 Pro reproduction |
| Dec. 2026 | Final report |

---

# Current Status

## Phase 1

- [x] FIFO fixed-concurrency baseline
- [x] mixed workload
- [x] context-length sweep
- [x] concurrency sweep through 32
- [x] multi-step tasks with tool delays
- [x] request-level instrumentation
- [x] latency / throughput / memory metrics
- [x] tail-latency measurements
- [x] cache-reset controls
- [x] reproducible repeated trials
- [x] automatic plots and HTML report

## Phase 2

- [x] KV cost characterization
- [x] TTFT / TPOT analysis
- [x] idle-period sweep
- [x] scaled TraceLab agent workload
- [x] per-pause agent trace replay
- [x] preserve / release / offload baselines
- [x] fixed admission baseline
- [x] TTL tuning
- [x] on-demand min-waste policy
- [x] tail-aware min-waste reclaim
- [x] ready-step priority
- [x] held-out test evaluation
- [x] real ReAct agent on HotpotQA
- [x] confidence intervals
- [x] boundary studies
- [x] independent M3 Pro policy reproduction
- [x] exact M3 Pro memory and KV-cost characterization
- [x] host-cache characterization
- [x] final report
