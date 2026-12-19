"""Run all Model-1 (from-scratch) experiments.  Usage:
    python -m scripts.run_scratch translit lid normsent sent mtl
Each stage writes results/<name>.json and results/models/<name>.pt
"""
import sys

from src import exp_scratch as E

stages = sys.argv[1:] or ["translit", "lid", "normsent", "sent", "mtl"]
if "translit" in stages:
    E.run_translit()
if "lid" in stages:
    for chars, norm in [(True, False), (False, False), (True, True), (False, True)]:
        E.run_lid(use_chars=chars, norm=norm)
if "normsent" in stages:
    E.build_normalized_sentiment()
if "sent" in stages:
    for chars, norm in [(True, False), (False, False), (True, True), (False, True)]:
        E.run_sent(use_chars=chars, norm=norm)
if "mtl" in stages:
    E.run_multitask_scratch(use_chars=True, norm=False)
if "seeds" in stages:                       # robustness of the main Model-1 numbers
    for s in (1, 2):
        E.run_lid(use_chars=True, norm=False, seed=s, tag=f"_seed{s}")
        E.run_sent(use_chars=True, norm=False, seed=s, tag=f"_seed{s}")
