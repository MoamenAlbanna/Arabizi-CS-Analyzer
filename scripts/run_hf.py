"""Resumable runner for Models 2 and 3.  python -m scripts.run_hf [main|ablations|all]
Skips any configuration whose results/<name>.json already exists."""
import os, sys
from src import exp_hf as H

MAIN = [(("lid",), False, False), (("sent",), False, False), (("lid", "sent"), False, False)]
# sentiment x char-features ablation is covered by Model 1 (CPU budget); add (("sent",), True, False) on a GPU
ABL = [(("lid",), False, True), (("sent",), False, True)]
# XLM-R + char-CNN ((("lid",), True, False)) ran out of memory on the 8 GB CPU machine; run it on a GPU
which = sys.argv[1] if len(sys.argv) > 1 else "all"
cfgs = MAIN if which == "main" else ABL if which == "ablations" else MAIN + ABL
sm = H.short(H.MODEL_NAME)
for tasks, chars, norm in cfgs:
    kind = "m3_mtl" if len(tasks) > 1 else f"m2_{tasks[0]}"
    name = f"{kind}_{sm}_char{int(chars)}_norm{int(norm)}"
    if os.path.exists(os.path.join(H.RES, name + ".json")):
        print("skip", name, flush=True); continue
    is_main = not chars and not norm
    # ablations: 3 epochs (CPU budget); the main runs use up to 5 with early stopping
    H.run_hf(tasks=tasks, use_chars=chars, norm=norm, save_model=is_main, epochs=5 if is_main else 3,
             log=lambda m: print(m, flush=True))
print("ALL DONE", flush=True)
