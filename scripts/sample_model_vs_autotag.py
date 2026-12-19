"""Agreement between Model 3 suggestions and the corpus' automatic tags on the
150-sentence self-annotation sample (no human labels involved)."""
import json, os, pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "annotation/self_annotation_sample_tokens_prefilled.csv"), keep_default_na=False)
d = d[(d.model3_suggestion != "") & (d.auto_tag != "")]
a, b = d.model3_suggestion, d.auto_tag
labels = sorted(set(a) | set(b))
cm = confusion_matrix(b, a, labels=labels)
out = {"sentences": int(d.item_id.nunique()), "tokens": len(d),
       "agreement": round(float((a == b).mean()), 4),
       "cohen_kappa": round(float(cohen_kappa_score(a, b)), 4),
       "labels": labels,
       "confusion_rows_autotag_cols_model3": cm.tolist(),
       "per_tag_agreement": {t: round(float((a[b == t] == t).mean()), 4) for t in labels if (b == t).any()},
       "autotag_distribution": b.value_counts().to_dict()}
json.dump(out, open(os.path.join(ROOT, "results/self_annotation_model_vs_autotag.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
