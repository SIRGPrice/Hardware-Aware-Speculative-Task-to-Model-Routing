# Hardware Efficient SWE: Hardware-Aware Speculative Task-to-Model Routing

**Heterogenous Hardware, Context and Model Architecture for Maximized Token per Second vs Cost Efficiency**

Antón Fernández Pérez, Independent, Ourense, Spain, antonfernperez@gmail.com

---

## Abstract

Agentic software engineering (SWE) workloads exhibit a bimodal structure: 80% of turns involve cheap exploration (bug localization, file retrieval) while 20% require expensive synthesis (patch generation, multi-module refactoring). Existing routers (SWE-Router, RouteLLM) optimize model selection alone, ignoring the hardware substrate. We observe a fundamental hardware asymmetry: consumer GPUs (RTX 4090/5090) offer 3-4  higher decode throughput (1,792 GB/s GDDR7) but limited VRAM (24--32 GB); unified-memory systems (DGX Spark/GB10) provide 128 GB capacity at 273 GB/s LPDDR5X bandwidth.

**Hardware Efficient SWE** is the first routing framework that jointly optimizes *model capability*, *hardware placement*, and *speculative decoding configuration* per subtask. We formalize routing as a constrained optimization over a heterogeneous device pool, prove that trajectory-conditioned hardware-aware routing weakly dominates model-only routing — strictly whenever the trajectory is informative and hardware asymmetry exists (Theorem 1) — and introduce a runtime scheduler that disaggregates prefill (compute-bound, Spark-favored) and decode (memory-bound, RTX-favored) across devices.

Simulation on SWE-Bench Verified with an explicit, fully parameterized cost model (250k prefill + 5k decode tokens/task; 10% workstation utilization) shows Hardware Efficient SWE achieves **46% resolve rate at $0.056/task** — x2.3 cheaper than Spark-only,x14 cheaper than Claude Sonnet 4 at matched quality tier — with **133 s latency** (x1.9  faster than Spark-only). A utilization crossover analysis shows local amortization becomes the cheapest option per resolved task — cheaper than any cloud API — above ~13% sustained utilization. Ablations: removing hardware awareness raises cost 64%, speculative decoding 61%, trajectory conditioning 34%.

**Keywords:** LLM serving, heterogeneous computing, model routing, speculative decoding, agentic software engineering, cost efficiency

---

## References

1. SWE-Router: Routing in Multi-turn Agentic Software Engineering Tasks (Son et al., arXiv:2607.00053, ICML 2026 DLC Workshop)
2. RouteLLM: Learning to Route LLMs with Preference Data (Ong et al., arXiv:2406.18665)
3. FrugalGPT: How to Use LLMs While Reducing Cost and Improving Performance (Chen et al., ICML 2023)
4. TaskSpec: Automatic Task Detection and Heterogeneous LLM Speculative Decoding (Ge et al., arXiv:2505.08600)
5. SwiftSpec: Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding (Zhang et al., arXiv:2506.11309)
6. Dovetail: A CPU/GPU Heterogeneous Speculative Decoding for LLM Inference (Zhang et al., arXiv:2412.18934, EMNLP 2025)
7. SpecRouter: Adaptive Routing for Multi-Level Speculative Decoding (Wu et al., arXiv:2505.07680)
8. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (Qin et al., arXiv:2407.00079)
9. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving (Zhong et al., OSDI 2024)
10. Hardware Disaggregation with DGX Spark: Optimizing LLM Tasks (DasRoot blog, 2026)
11. GPU Benchmarking: DGX Spark vs RTX 4090 (mrdbourke, GitHub 2026)
12. EXO: Combining NVIDIA DGX Spark + Apple Mac Studio for LLM Inference (EXO Labs blog, 2025)
13. SWE-Bench: Can Language Models Resolve Real-World GitHub Issues? (Jimenez et al., ICLR 2024)
14. SWE-Agent: Agent-Computer Interfaces Enable Automated Software Engineering (Yang et al., 2024)
15. ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., ICLR 2023)
16. RSTD: Runtime-Structured Task Decomposition for Agentic Coding Systems (Asthana et al., 2026)
17. Fast Inference from Transformers via Speculative Decoding (Leviathan et al., ICML 2023)
18. HybridFlow: Resource-Adaptive Subtask Routing for Efficient Edge-Cloud LLM Inference (Dong et al., 2025)
19. MegaScale-Infer: Serving MoE at Scale with Disaggregated Expert Parallelism (Zhu et al., 2025)
20. CodeDelegator: Mitigating Context Pollution via Role Separation in Code-as-Action Agents (2026)

*Full bibliography available in the paper PDF.*

## Appendix

- [Paper (PDF)](het_swe_router.pdf)
- [Mathematical annex (PDF)](mathematical_annex.pdf) — every equation of the paper, one by one, with all symbols defined and the values they produce in our setup
