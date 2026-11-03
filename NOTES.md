# NOTES

Working log: what I did at each step, and why.

1. I started with understanding the task, listing which tools can be used and which are not usable due to the privacy constraints.
2. Decided to build my own agent and evaluation system.
3. Started with data exploration and vision model setup to benchmark them.
4. Deciding on the router for the initial version, to separate out the drawings and reports: based on the content, image vs vectors.
5. Benchmarking the models for image classification.
6. Created evaluation for the Qwen models and the router:
   - Router: 86.8% accuracy
   - Report search: hit@1 92%
   - Text questions: cited page correct 96%
   - Damage diagnosis: 50% accuracy, about 22% recall averaged across failure types
   - Drawing extractor: annotation F1 0.48
7. Created a simple UI to chat and to visualize the trace.
