# Introduction

Harness is a suite of system level design to make agent models more productive and easier to control. AI agent models are fast powerful horses but we need something to restrict them so that they can run in the right direction.

The **core components** are:

- **Tooling Integration**. Agent models have the ability to utilize tools, this is an old but essential topic. We got APIs, bash terminals, Model Context Protocols (MCP) and SKILL.
- **Memory Management.** Models live upon the context and they are stateless beyond that, so that instead of telling the model do not make the mistakes again in the chat window, we should write it down as a permanent document like `AGENT.md`.
- **Infrastructure Support.** Model needs a sandbox to play around with, and system prompts, sub-agent prompts, schedule orchestration of sub-agents spawn, when to compact context, how to log info to user, etc.

So writing so far, I just feel like Harness is nothing special or novel. It is just a compilation of old ideas used to make model more productive in agentic flow, or you can say it is the first time that gather these scattered concepts together? Which means we can do overall optimizations now or it brings us a new model evolving direction? Well, it might be. But nothing quite impressive.

# Materials

Ordered as a reading path, not a bibliography.

**Start here.**

- https://arxiv.org/abs/2606.20683 — Guo et al., 2026: *From Question Answering to Task Completion: A Survey on Agent System and Harness Design*. The best map of the field; its decomposition of the runtime into observation, context, control, action, state and verification is the frame the rest of this list fits into.
- https://www.thoughtworks.com/insights/blog/architecture/engineering-the-harness-a-practical-pattern-for-reliable-coding-agents — Böckeler, Thoughtworks: where `Agent = Model + Harness` and the **guides / sensors / human gates** vocabulary come from.
- https://www.langchain.com/blog/improving-deep-agents-with-harness-engineering — LangChain, 2026: harness work as a repeatable process (trace analysis → targeted change → re-measure), with the 52.8 → 66.5 result on Terminal-Bench 2.0.

**How we got here.**

- https://arxiv.org/abs/2005.11401 — Lewis et al., NeurIPS 2020: the original RAG paper. Retrieval as a better *input*, not a better *process*.
- https://www.anthropic.com/engineering/building-effective-agents — Anthropic, 2024: *Building Effective Agents*. The workflow-vs-agent distinction, and when a fixed pipeline beats an open loop.
- https://arxiv.org/abs/2210.03629 — Yao et al., 2022: ReAct. The missing link between RAG and the harness — interleaving thought, action and observation.
- https://arxiv.org/abs/2310.08560 — Packer et al., 2023: MemGPT. The operating-system analogy made concrete: context window as RAM, external storage as disk, paging.
- https://arxiv.org/abs/2405.15793 — Yang et al., NeurIPS 2024: SWE-agent. The agent-computer interface paper; the strongest argument that the interface is part of the policy.

**Context engineering.**

- https://mitchellh.com/writing/my-ai-adoption-journey — Hashimoto, Feb 2026, step 5 "Engineer the Harness". Where the term was coined; the ratchet of turning every agent mistake into a permanent guardrail.
- https://www.anthropic.com/research/effective-context-engineering-for-ai-agents — Anthropic, 2025. Context as a finite resource with diminishing returns: compaction, structured note-taking, sub-agent isolation.
- https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus — Manus. The most concrete practitioner list: KV-cache stability, masking instead of removing, file system as context, recitation, keeping failures in context.
- https://research.trychroma.com/context-rot — Chroma. The empirical counterweight to "more context is better".

**Evidence, and the skeptical case.**

- https://arxiv.org/abs/2607.22585 — Vats & Golev, 2026: *The Scaffold Effect in Coding Agents*. Harness choice across three scaffolds and two models: up to 40× difference in tokens per solved task, 0–8 point pass-rate difference. Read before trusting any leaderboard.
- https://arxiv.org/abs/2611.25380 — Chen, 2026: *Beyond Weight Updates*. Evolving the harness (prompts, tool schemas, skills, scaffolding) with frozen weights recovers most of the gain of RL/SFT at a fraction of the compute.
- https://arxiv.org/abs/2603.28052 — Lee et al., 2026: *Meta-Harness*. End-to-end search over harnesses, including prompt construction, retrieval and state updates; useful for how you would even define the search space.
- https://arxiv.org/abs/2407.01489 — Xia et al., 2024: Agentless. The necessary counterexample: a fixed three-phase pipeline matched or beat elaborate agent loops on SWE-bench at a fraction of the cost.
- https://arxiv.org/abs/2407.01502 — Kapoor et al., 2024: *AI Agents That Matter*. Why agent evaluation is broken: cost, reproducibility, benchmark overfitting.

**Control and security.**

- https://arxiv.org/abs/2609.08371 — Bouras et al., 2026: *Authority Is Not a String*. Capability-scoped authorization inside the harness: injection succeeds 3/75 runs versus 33–47/75 under ambient authority, with roughly no loss in task completion.
- https://arxiv.org/abs/2503.18813 — Debenedetti et al., 2025: CaMeL. The design-level precursor: separate control flow from data flow so untrusted text can never become an instruction.
