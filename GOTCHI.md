# Gotchi: the plan for a complete local AI system (v0, open for review)

**Status:** nothing is trained yet. This is the plan we intend to execute in public, and it is open to attack in
the [design discussion #16](https://github.com/nauta-project/nauta/discussions/16). Dates are targets, not
promises. A phase opens only when the one before it has replicated results. 中文概要见 [README.zh-CN.md](README.zh-CN.md).

Gotchi is not only a model file. It is the whole system someone needs to run capable AI on the hardware they
already own, with every part measured on that hardware by independent machines.

## The seven parts
| Part | What it is | Starts from | How it is checked |
|---|---|---|---|
| **1. Model** | A family of open derivatives of Qwen4-35B-A3B (Apache-2.0), one per hardware class: 8 GB GPU + RAM (measured on one machine so far), CPU-only (not yet measured), 16 GB Mac (not yet measured), and smaller devices later | Qwen4-35B-A3B and its best community quantizations | Quality against the full-precision reference (KL divergence and task scores), speed per class, all replicated |
| **2. Engine** | Validated llama.cpp builds and settings for each class, plus engine changes the network proves useful (batching, CPU-GPU expert placement, long context) | E-001 and E-002, then upstream contributions with human review | The kit, interleaved A/A, 3 custodians per class |
| **3. Harness** | An agent harness that runs locally (tools, memory, safe execution) and that people's own agents can use | Existing open harnesses (pi, OpenClaw, goose and others) | Agent tasks with machine-checkable rewards, run locally |
| **4. Data** | License-clean, scrubbed agent traces and calibration text in many languages | Contributed traces with consent; public datasets with clear licenses | Provenance and license recorded per file; nothing trained on unverified contributions |
| **5. Evaluation** | A suite that measures what matters on ordinary hardware: multilingual (English, Spanish, Chinese, Japanese, Korean, Indic and Southeast Asian languages, more), agentic, exactness | Public benchmarks plus held-out tasks the community writes | Published before any training run; never tuned on the test set |
| **6. Verification network** | The protocol already running: preregistered predictions, hardware classes, 3 independent custodians | `protocol/PROTOCOL.md`, the kit, the indexer (#2) | It checks itself: every rule changed so far came from a public critique |
| **7. Governance** | Who decides what, written down before it matters: the authority map | `GOVERNANCE.md`, issue #22 | Public decisions with recorded dissent |

## From today to Gotchi 1.0
| Phase | Target | What happens | Opens when |
|---|---|---|---|
| **A. Map and engine** | now to January 2027 | E-001 and E-002 across classes, kit 0.2, indexer, dashboard, engine profiles per class. Sprint #1 on 9-10 January | Already open |
| **B. Reference and compression** | January to March 2027 | Fixed multilingual prompt set with full-precision reference outputs; KL harness; calibration sets; quantization variants measured by the network | The indexer works and E-001 has 3 custodians in at least two classes |
| **C. Model surgery** | March to May 2027 | Expert pruning or merging with routing correction, layer skipping, distillation from the original; training on donated compute | Phase B's harness is replicated |
| **D. Verifiable RL** | May to June 2027 | Community-written agent tasks with machine-checkable rewards; RL to recover what compression lost | An evaluation suite exists that was published before training |
| **Gotchi 1.0 candidate** | mid-2027 | A release card per hardware class, the full recipe, data sources, evaluations and replicated results | Everything above, replicated |

Compute for phases C and D comes from donated time. We have applied to TPU Research Cloud, joined the AMD AI
Developer Program, and invited decentralized-training groups. Every pledge is logged in public and never buys
roadmap, results or silence (ROADMAP.md, "The compute ledger").

## The frontier track (open research, v0, 17 December 2026)
Gotchi is meant to be a whole agent: its model, its engine, its harness and its tools. The long-term aim is the
intelligence of today's closed frontier models on modest hardware, with excellent speed and depth. That is an aim,
not a claim. Every step is measured against the same published suite (#20), and the remaining gap is published per
benchmark.

| Milestone | What it means |
|---|---|
| **E1** | Beat Qwen4-35B-A3B **as it actually runs on modest hardware** (2-3 bit files) in reasoning, useful context and speed |
| **E2** | Match **full** Qwen4-35B-A3B (BF16) in reasoning and useful context, with a fraction of the fast memory |
| **E3** | Match the best open models on agent tasks, with knowledge on disk and context the model manages itself |
| **E4** | Close the gap with closed frontier models |

What the evidence says so far (research notes, not results):
- **Knowledge stored in weights costs bytes.** Controlled studies put it at about 2 bits per parameter. More knowledge
  in less fast memory has to live outside the dense weights (tables on the SSD, retrieval) or come from distilling
  better open teachers.
- **Qwen4-35B-A3B already declares 1M native context.** The open problems are whether that context stays useful at
  depth, and how to fit it on modest hardware.
- **New open bases arrived in the last weeks, and they change the starting point:**
  - a ternary 27B in about 6 GB;
  - a 15B MoE with 2.5B active parameters;
  - an adaptive-looping adapter for Qwen4.

  Every claim about them is their authors', unreplicated. Replicating them is a first job for the network.

| Line | First experiment (preregistered, cheap) |
|---|---|
| Bases per hardware class | [#26](https://github.com/nauta-project/nauta/issues/26) |
| Useful long context | Indexer budget sweep [#27](https://github.com/nauta-project/nauta/issues/27); trained context management [#29](https://github.com/nauta-project/nauta/issues/29) |
| Depth | Adaptive looping: replicate and port to llama.cpp [#28](https://github.com/nauta-project/nauta/issues/28) |
| Knowledge outside the weights | Table precision, community tables, retrieval [#30](https://github.com/nauta-project/nauta/issues/30) |
| KV cache precision | llama.cpp already applies a Hadamard rotation to quantized K/V by default (since April 2026). First experiment: KL against an f16 cache for q8_0/q8_0, q8_0/q4_0 and q4_0/q4_0, with the rotation on and off, on every backend [#33](https://github.com/nauta-project/nauta/issues/33). Newer methods must pass the same test: TurboQuant forks, and HayateQuant (announced for ICLR 2027; the paper is not public yet) |
| The Nauta engine | Context memory across VRAM, RAM and SSD on every OS, and a cheaper sparse-attention indexer: a design note is being written |
| The harness | Based on pi, light, adapted to each model: a design note is being written |

Two rules for this track:
- **Teachers and data:** only open teachers and data whose licenses allow it, checked file by file. Never outputs of
  closed models whose terms forbid training competing models.
- **The word "frontier"** is used only for what has been replicated, with its conditions attached.

## Where you can start today
| Workstream | First tasks | Who it needs |
|---|---|---|
| Measurement | Run the kit, publish a Result issue; #4, #5, #6, #11 | Anyone with a GPU, a Mac or a CPU |
| Infrastructure | Indexer #2, dashboard #3, hardware-class detector #7, privacy fix #13 | Developers and their agents |
| Exactness | Reference outputs #18, KL harness #19 | People who know llama.cpp logprobs and evaluation |
| Evaluation | Multilingual and agentic suite #20 | Labs and speakers of every language, especially Asian languages |
| Release rigor | Release card #21, authority map #22, custodian independence #14 | Careful readers, reviewers, governance people |
| Engine | Engine profiles #23, InferGen-style lowering #15 | Engine and kernel developers |
| Compute and alliances | Pledges, introductions to labs | Labs, companies, cloud programs |

## What we will not do
- Claim "frontier" or any number without replicated evidence and its conditions attached.
- Tune on the test set, or train on data without a clear license and consent.
- Release weights without the recipe, the data sources and the evaluation.
- Let money or compute buy decisions.

Translations of this page are welcome (#8). In Chinese, Japanese or any language, a review in the
[design discussion](https://github.com/nauta-project/nauta/discussions/16) counts as a contribution.
