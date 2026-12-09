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

**How we got here.**

- https://arxiv.org/abs/2210.03629 — Yao et al., 2022: ReAct. The missing link between RAG and the harness — interleaving thought, action and observation.
