# What is Harness?

From function perspective, an agent is a system that organizes five operations around a task objective: **perception, state maintenance, reasoning and decision making, action,** and **feedback adaption**. From implementation, Agent = Model + Harness, we write it as $\mathcal{A}=\langle \mathcal{M}, \mathcal{H}\rangle$. For multi model agent, $\mathcal{M}=\{\mathcal{M}_{1},\dots,\mathcal{M}_{k}\}$ can be a set of backbone models, $\mathcal{H}$ denotes the execution harness surrounding $\mathcal{M}$.

We mainly talk about harness in this article, but the relation between harness and model is tight and them composed agent, so all these concepts might be mentioned later.

Harness can be decomposed into six components, $\mathcal{H} =\langle \mathcal{I}_{\text{obs}},\mathcal{C},\mathcal{L},\mathcal{I}_{\text{act}},\mathcal{S},\mathcal{V} \rangle$, which are:

- **Observation interface** $\mathcal{L}_{\text{obs}}$: transforms raw environment signals into modular usable observations.
- **Context manager** $\mathcal{C}$: determines what enters model context, when it enters and in what form, covering prompt construction, compression, tool description, etc.
- **Control loop** $\mathcal{L}$: orchestrates the observe-reason-act-feedback cycle. In multi-model setting, $\mathcal{L}$ also implements model routing and role assignment.
- **Action interface** $\mathcal{I}_{\text{act}}$: maps model output to executable operations, like MCP tools, function calls.
- **State and artifact store** $\mathcal{S}$: persists execution state and products, including conversation history, plans.
- **Verification and governance layer** $\mathcal{V}$: checks, constrains and repairs execution through tests, assertions, sandbox policies etc.

This decomposition is only for reference, there are many other ways to tear down harness, but mostly alike this.

# Why Harness?

## The Limits of Model

We need to couple model with harness, because we want model to solve more problems. But if we don't let it interact with real world, the result we can get will always be a **probabilistic output** but not a determined one due to current LLM's math essence. Also even with modern powerful models, they cannot solve super hard problems alone too, it needs outer source knowledge and verifications, it needs context management, 1 million token window is still not enough for massive tasks like math proof or code base maintenance.

Harness extends the ability range of model and makes it more determined and precise, which is aligned with real world, industrial pursuit. We call this agentic behavior.

From this perspective, harness is a must, it born because the increasing demands toward LLM exceeds the limited training iteration speed, we are reaching the **resource-performance boundary**. LLaMA3.1 grows from 70B to 405B with increased training time from 7.0M to 30.84M H100 GPU hours but yielded only modest gains on several representative benchmarks. Also many of the traditional benchmarks are short-horizon and static, which differs from current demands a lot. We are reaching the measurement boundary too. Since then it doesn't worth optimizing model alone, we need to find some other way.

## An Analogy

I find that **agent** design is very similar to **computer** design.

Model itself is like a CPU and its context is the memory, and now we want to build a system on it. So how are the tasks scheduled, what can enter memory, what form should external information be stored, how to find them, these questions appeared in computer systems appears in agent design again, but with a new looking.

Think about it, we care what enters context, how to plan tasks, how to store long-term external knowledge and artifacts, how to retrieve them efficiently, these are exactly the same!

What can CPU do is just doing arithmetical operations very fast but not having the ability to achieve complex functions like a computer system, and an LLM can only output text alone but not completing tasks with simple instructions like an agent too.

# How to harness?

In this section, let's build a simple agent with DeepSeek API as model and our hand written harness. The harness here will follow the decomposition mentioned above.

Code link: https://github.com/BUPTAntiRiver/hegent

In this project we implemented observation interface, action interface, context manager (with compaction), state storage, verification mechanism and control loop. Try asking it "what are the files in this project and summarize it." It can do this job well.

# Future of Harness

Not just model performance alone, harness cares more about how much it can improve the model in task solving? What is the token efficiency? How to solve toughest problem with minimum token cost? How to reduce actual time cost in tool using other than API latency? Should it be more versatile or have more expertise in some specific domain?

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
