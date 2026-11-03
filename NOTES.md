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
8. Made changes to improve the retrieval part:
   - Balanced search: search now returns the best two passages from each report, instead of the six best overall.
     In v0, the fatigue report supplied two thirds of the search index, so almost every photo was diagnosed as fatigue.
   - Failure-type descriptions: both prompts now say what each failure type looks like, in the reports' own terms,
     so oxidised and discoloured metal is no longer read as corrosion when it's heat damage.
   - "No damage" stands: if the vision step sees no damage, the answer step can't turn the part into a failure.

   Drawing extractor:
   - Notes and title blocks come straight from the PDF's text layer, so they're exact.
   - Fragments and duplicates are removed: fragments like a lone "M", and near-duplicates from overlapping tiles.
     These were the main cause of v0's low precision.
9. Router v1: rules only, still no model call. Two new checks:
   - Grey-level flatness for drawings saved as JPEG (JPEG noise made them look like photos).
   - Ink pieces per 100 px for photos of text pages (a text row crosses ~15 letter strokes, a drawing row ~4 lines).
   - Router set 86.8% -> 100%, but the thresholds were chosen on that set, so I built a held-out set afterwards
     (other resolutions and JPEG qualities): 71.9% -> 98.6%. Remaining miss: a page that is mostly a ruled table
     looks like a drawing. v1 is now the default router.
10. Future improvements:
    - Test each v1 change on its own before making v1 the default (drawings and diagnosis still use v0 by default).
    - Drawings: fix half-read values (higher resolution, bigger model, check against the text layer); verify more answer keys.
    - Diagnosis: match photos to report figures by image similarity; re-rank passages so actions are backed again.
    - Router: a vision-model fallback only when the rules are unsure (tables, forms); new kinds of documents.
    - Evaluation: bigger test sets, photos not from the reports, a local judge for free-text answers.
11. How to scale and maintain privacy:
    - Scale: the router is cheap, model time is the cost (about 4 min per drawing page on one GPU). 1M documents need
      more GPU servers, batched serving (e.g. vLLM), a job queue keyed by sha256, and a vector database (e.g. Qdrant).
    - Privacy: all models in-house, no telemetry, network guard allows only the model servers, UI on localhost only,
      traces never committed, separate data per customer.
