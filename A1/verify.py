"""Check saved results and source equivalence without training or scoring again."""
from pathlib import Path
import os
import nbformat
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
nb = nbformat.read("DLC_A1.ipynb",as_version=4)
nbformat.validate(nb)
cells = [c for c in nb.cells if c.cell_type=="code"]
source = []
for j in range(1,7):
    task = Path(f"task{j}/task{j}.py").read_text(encoding="utf8")
    source.extend(x.strip() for x in task.split("# %%")[1:])
assert [c.source for c in cells]==source
for i,c in enumerate(cells,1):
    assert c.execution_count==i and c.outputs
    assert not any(o.output_type=="error" for o in c.outputs)
def read(path):
    return pd.read_csv(path,index_col=0)
splits = read("task2/splits.csv")
with np.load("task2/manifest.npz") as manifest:
    assert set(manifest.files)==set(splits.index)
    ids = np.concatenate([manifest[k] for k in splits.index])
    assert len(np.unique(ids))==len(ids)
    assert ids.min()>=0 and ids.max()<read("task1/audit.csv").loc["Rows","Count"]
    for k in manifest.files:
        assert len(manifest[k])==splits.loc[k,"total"]
metrics = read("task5/test.csv")
assert len(metrics)==5
tn,fp,fn,tp = [metrics[k] for k in ["TN","FP","FN","TP"]]
assert (tn+fp==splits.loc["test","benign"]).all()
assert (fn+tp==splits.loc["test","attack"]).all()
for key,v in dict(precision=tp/(tp+fp),recall=tp/(tp+fn),FPR=fp/(tn+fp),
                  F1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/(tp+tn+fp+fn)).items():
    np.testing.assert_allclose(metrics[key],v)
recall = read("task5/recall.csv")
assert len(recall)==14
assert recall.total.sum()==splits.loc["test","attack"]
assert ((tp==recall.detected.sum()) & (fn==recall.missed.sum())).any()
comp = read("task6/comparison.csv")
np.testing.assert_allclose(comp.clean,metrics.loc["HGB"])
np.testing.assert_allclose(comp.naive-comp.clean,comp.change,atol=1e-8)
for seed in [42,73,101]:
    assert Path(f"task4/best_{seed}.pt").stat().st_size>0
print("OK:",len(cells),"cells,",len(ids),"distinct row indices, metrics and control verified.")
