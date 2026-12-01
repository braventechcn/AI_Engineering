# AI Engineering

**AI engineering** is the practice of turning AI models and prototypes into reliable applications. It includes connecting models to data and tools, evaluating how well a system performs its task, and deploying and maintaining it in production.

A beginner's guide to AI engineering in eleven modules. The curriculum starts with how language models process text, then covers knowledge retrieval, agent collaboration, and service deployment. It brings these topics together in the design of AI systems and products for real business workflows.

## Models, Language, and Knowledge

| Module | What you will learn |
| --- | --- |
| **1 · The LLM Stack and Prompt Engineering** | Understand how messages, context, and generation parameters shape a model's response. Write prompts that describe a task, provide examples, and specify an output format. Compare prompts using the same set of questions. |
| **2 · Deep Learning and Natural Language Processing** | Learn how tokenization, word embeddings, and language model training work. Follow a passage from tokens to vector representations, and see how attention lets a Transformer interpret each token in context. |
| **3 · Data Engineering and Retrieval-Augmented Generation** | Parse, clean, split, and index documents. Explore keyword search, vector search, and reranking. Learn how retrieval-augmented generation (RAG) supplies source material to a model and how to evaluate retrieval quality and answer quality separately. |

## Conversational Systems and Agent Collaboration

| Module | What you will learn |
| --- | --- |
| **4 · Customer Support System Architecture** | Trace a support request through intent detection, extraction of task details, knowledge retrieval, and tool calls. Learn how conversation state helps a system ask for missing information, confirm an action, and hand a case to a human. |
| **5 · Multi-Agent Collaboration and Communication** | Assign roles, break tasks into subtasks, and exchange messages between agents. Decide what belongs in shared state and what each agent should keep in its own memory. Design handoffs, reviews, and revisions. |
| **6 · Domain-Specific Languages and Execution Engines** | Use a domain-specific language (DSL) to describe steps, conditions, and dependencies. Follow a workflow definition through parsing and validation to see how an execution engine schedules, pauses, and resumes tasks. |
| **7 · Advanced Agent Capabilities** | Combine planning, tool selection, memory retrieval, and result verification in a multi-step task. Define permissions, stopping conditions, and points where a person must confirm an action. Use these controls to handle failures and uncertainty. |

## Deployment, Performance, and Concurrency

| Module | What you will learn |
| --- | --- |
| **8 · Model Deployment and Serving** | Expose a model as an inference service. Trace requests through queuing, batched execution, and streamed responses. Measure latency, throughput, and resource usage, and practice releasing and rolling back model versions. |
| **9 · Python Performance and Concurrency** | Distinguish tasks that wait for network or disk I/O from CPU-bound work. Choose between coroutines, threads, and processes. Use profiling to locate bottlenecks and manage load with concurrency limits, timeouts, and cancellation. |

## Systems Engineering and Product Design

| Module | What you will learn |
| --- | --- |
| **10 · Capstone Project: An Enterprise Customer Support Platform** | Bring a knowledge base, multi-turn conversations, agents, business tools, and model services together to handle a customer request from start to finish. Design for access control, idempotency (repeating a request has the same effect as submitting it once), failure recovery, and regression evaluation. |
| **11 · Industry Applications and Product Design** | Use customer needs, tasks, and business constraints to decide where AI can help and where people should retain responsibility. Define acceptance criteria using task completion rate, the consequences of errors, response time, and cost. Refine the product using feedback. |
