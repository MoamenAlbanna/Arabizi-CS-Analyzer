"""Small hyper-parameter sweep for the Model-1 LID tagger (chars on, no norm).
Selection uses the VALIDATION macro-F1 only; test numbers are reported for transparency, never for choosing."""
import json, os
from src import exp_scratch as E
from src.train_utils import save_json
grid = [dict(d_model=64, n_layers=2, lr=1e-3), dict(d_model=256, n_layers=2, lr=1e-3),
        dict(d_model=128, n_layers=1, lr=1e-3), dict(d_model=128, n_layers=4, lr=1e-3),
        dict(d_model=128, n_layers=2, lr=3e-4), dict(d_model=128, n_layers=2, lr=3e-3),
        dict(d_model=128, n_layers=2, lr=1e-3, dropout=0.3)]
OUT = os.path.join(E.RES, "hparam_sweep_m1_lid.json")
done = {json.dumps(r["cfg"]): r for r in (json.load(open(OUT)) if os.path.exists(OUT) else []) if "cfg" in r}
rows = []
base = json.load(open(os.path.join(E.RES, "m1_lid_char1_norm0.json")))
rows.append({"cfg": "default", "d_model": 128, "n_layers": 2, "lr": 1e-3, "dropout": 0.1, "val_macro_f1": base["history"]["best_val_score"],
             "test_macro_f1": base["test"]["macro_f1"], "epochs": len(base["history"]["train_loss"]), "default": True})
for i, g in enumerate(grid):
    key = json.dumps(g)
    if key in done:                      # resumable: skip configurations already finished
        rows.append(done[key]); continue
    _, _, _, r = E.run_lid(use_chars=True, norm=False, tag=f"_hp{i}", **g)
    rows.append({"cfg": g, **{"dropout": 0.1}, **g, "val_macro_f1": r["history"]["best_val_score"], "test_macro_f1": r["test"]["macro_f1"],
                 "epochs": len(r["history"]["train_loss"]), "default": False})
    save_json(rows, OUT)
    os.remove(os.path.join(E.RES, r["name"] + ".json"))           # keep results/ tidy: only the sweep table is kept
    for suf in (".pt", "_full.pt"):
        p = os.path.join(E.MODELS, r["name"] + suf)
        if os.path.exists(p): os.remove(p)
save_json(rows, os.path.join(E.RES, "hparam_sweep_m1_lid.json"))
for r in rows: print(r)
