"""Every version of every component, by name. Adding a version = one class + one line here.

The eval harness and the agent both build components from this registry, so a version that
was evaluated is exactly the version that runs.
"""
from .reports import Retriever
from .router import RulesRouter

ROUTERS = {
    # 64 levels/channel, top-4 colours: drawings >= 0.91, figures <= 0.72 on our data (margin 0.19)
    "v0_rules": lambda: RulesRouter(version="v0_rules", levels=64, k=4, threshold=0.81),
    # first feature I tried, kept for comparison: 16 levels, top-8 (margin only 0.008)
    "v0_rules_coarse": lambda: RulesRouter(version="v0_rules_coarse", levels=16, k=8, threshold=0.965),
}

DEFAULT_ROUTER = "v0_rules"

# Report search over artifacts/index (build: scripts/build_index.py)
REPORT_RETRIEVERS = {
    "v0_bm25": lambda: Retriever("v0_bm25", "bm25"),
    "v0_dense": lambda: Retriever("v0_dense", "dense"),
    "v0_hybrid": lambda: Retriever("v0_hybrid", "hybrid"),
}

DEFAULT_RETRIEVER = "v0_hybrid"
