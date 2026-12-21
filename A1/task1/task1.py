 # %%
from pathlib import Path
import os, sys, zipfile, hashlib, time, gc, random
import pandas as pd
import numpy as np
start = time.perf_counter()
seed = 42
np.random.seed(seed)
random.seed(seed)
data = Path(os.getenv("CIC_ZIP", Path.home()/"Downloads/MachineLearningCSV.zip"))
folders = [Path(f"task{i}") for i in range(1,7)]
for d in folders:
    d.mkdir(exist_ok=True)
def save(df, task, name):
    df.to_csv(folders[task-1]/(name+".csv"), float_format="%.10g")
with data.open("rb") as stream:
    digest = hashlib.file_digest(stream,"md5").hexdigest()
assert digest == "4f83860afbf29cac8163854095bf6cf7"
print(sys.version.split()[0], pd.__version__, np.__version__, digest)
# %%
def read_flows():
    with zipfile.ZipFile(data) as z:
        files = sorted(n for n in z.namelist() if n.endswith(".csv"))
        assert len(files)==8
        for n in files:
            for chunk in pd.read_csv(z.open(n), encoding="latin1", chunksize=75000,
                                     dtype={i:"float32" for i in range(78)}):
                chunk.columns = chunk.columns.str.strip()
                chunk["day"] = Path(n).name.split("-")[0]
                chunk["session"] = Path(n).name.split(".")[0]
                yield chunk
raw = pd.concat(read_flows(), ignore_index=True)
cols = list(raw.columns[:78])
for c in ["day","session","Label"]:
    raw[c] = raw[c].astype("category")
assert all(raw[c].dtype==np.float32 for c in cols)
days = pd.crosstab(raw.Label,raw.day,margins=True)
save(days,1,"distribution")
print(len(raw), len(cols), raw.Label.cat.categories.to_list())
print(days.to_string())
# %%
def hashes(frame, names):
    return pd.util.hash_pandas_object(frame[names],index=False)
def duplicate_stats(h, labels):
    pairs = pd.DataFrame({"h":h, "label":labels}).drop_duplicates()
    mixed = pairs.h[pairs.h.duplicated(False)].unique()
    return len(h)-len(pairs), mixed
raw_h = hashes(raw,cols)
copies, conflicts = duplicate_stats(raw_h,raw.Label)
print("Extra rows with the same label:",copies)
print("Conflicting vectors:",len(conflicts),"rows:",raw_h.isin(conflicts).sum())
# %%
issues, equal, constants, seen = {}, {}, [], {}
for c in cols:
    a = raw[c].to_numpy()
    issues[c] = [np.isnan(a).sum(),np.isinf(a).sum(),(a<0).sum()]
    if a.min()==a.max():
        constants.append(c)
    key = hashlib.sha256(a.tobytes()).digest()
    if key in seen and raw[c].equals(raw[seen[key]]):
        equal[c] = seen[key]
    seen.setdefault(key,c)
issues = pd.DataFrame(issues,index=["NaN","Inf","negative"]).T
save(issues,1,"numeric")
print(issues[issues.sum(axis=1)>0].to_string())
print("Constant:",constants)
for c,k in equal.items():
    print(c,"=",k)
# %%
bad = raw.Label.str.contains(r"[^\x00-\x7f]")
audit = pd.DataFrame([
    (len(raw),"Keep source metadata outside predictors"),
    (len(cols),"Numeric flow features"),
    (copies,"Collapse copies before partitioning"),
    (len(conflicts),"Remove ambiguous groups"),
    (issues.NaN.sum(),"Impute from training medians"),
    (issues.Inf.sum(),"Mark rates as missing"),
    (issues.negative.sum(),"Flag missing windows and clip negatives"),
    (len(constants),"Test variance on training only"),
    (len(equal),"Remove redundant measurements"),
    (bad.sum(),"Normalize web attack separators")],
    index=["Rows","Features","Copies","Mixed vectors","NaN","Infinity",
           "Negative cells","Constants","Repeated columns","Encoding"],
    columns=["Count","Action"])
save(audit,1,"audit")
print(audit.to_string())
detail = raw[["day","session","Label"]].copy()
original = hashes(raw,cols+["Label"]).to_numpy()
detail["extra"] = pd.Series(original).duplicated()
detail["conflict"] = raw_h.isin(conflicts)
for name, fn in [("NaN",np.isnan),("Inf",np.isinf),("negative",lambda x:x<0)]:
    detail[name] = sum(fn(raw[c]).astype("int16") for c in cols)
save(detail.groupby(["day","session","Label"],observed=True).sum(),1,"by_session")
del detail,raw_h,bad
gc.collect()
print("Audit time (s)",round(time.perf_counter()-start,2))


