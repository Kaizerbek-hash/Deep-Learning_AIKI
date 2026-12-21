 # %%
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import make_pipeline
labels = raw.Label.astype("str").str.replace(r"Web Attack .*? ","Web Attack - ",regex=True)
labels = labels.astype("category")
y = (labels!="BENIGN").to_numpy(dtype=np.int8)
# Fixed schema from the audit. Keep one zero column for the train-only variance test.
aliases = {"Bwd URG Flags","SYN Flag Count","CWE Flag Count","Avg Fwd Segment Size",
           "Avg Bwd Segment Size","Fwd Header Length.1","Subflow Fwd Packets",
           "Subflow Bwd Packets","Fwd Avg Bytes/Bulk","Fwd Avg Packets/Bulk",
           "Fwd Avg Bulk Rate","Bwd Avg Bytes/Bulk","Bwd Avg Packets/Bulk","Bwd Avg Bulk Rate"}
assert aliases == set(equal)
omit = {"Destination Port", *aliases}
features = [c for c in cols if c not in omit]
fields = ["Flow Duration","Total Fwd Packets","Total Backward Packets","Average Packet Size"]
inspection = raw[fields].copy()
for c in features.copy():
    if c.startswith("Init_Win"):
        flag = c+"_missing"
        raw[flag] = (raw[c]<0).astype("float32")
        features.append(flag)
    if c in ("Flow Bytes/s","Flow Packets/s"):
        raw[c] = raw[c].replace([np.inf,-np.inf],np.nan)
        flag = c+"_missing"
        raw[flag] = raw[c].isna().astype("float32")
        features.append(flag)
    # Fixed log resolution avoids float32 collisions during later scaling.
    raw[c] = np.log1p(raw[c].clip(lower=0)).round(5)
h = hashes(raw,features)
extra,mixed = duplicate_stats(h,labels)
ambiguous = h.isin(mixed)
keep = np.flatnonzero(~ambiguous & ~h.duplicated())
print("Raw / after resolving conflicts / unique:",len(raw),(~ambiguous).sum(),len(keep))
print("Mixed vectors / rows:",len(mixed),ambiguous.sum())
print("Extra non-conflicting rows:",len(raw)-ambiguous.sum()-len(keep))
print(labels.cat.categories.tolist())
# %%
def split(ids):
    train, rest = train_test_split(ids,test_size=.30,random_state=seed,
                                  stratify=labels.iloc[ids])
    val, test = train_test_split(rest,test_size=.5,random_state=seed,
                                 stratify=labels.iloc[rest])
    return train,val,test
train,val,test = split(keep)
parts = dict(train=train,validation=val,test=test)
counts = pd.DataFrame({k:np.bincount(y[v]) for k,v in parts.items()},
                      index=["benign","attack"]).T
counts["total"] = counts.sum(axis=1)
save(counts,2,"splits")
np.savez_compressed("task2/manifest.npz",**{k:v.astype("int32") for k,v in parts.items()})
print(counts)
# %%
def overlap(keys, parts):
    a,b,c = [keys[v] for v in parts.values()]
    return [int(np.isin(x,z).sum()) for x,z in [(a,b),(a,c),(b,c)]]
shared = overlap(h.to_numpy(),parts)
assert shared==[0,0,0]
print("Train-val / train-test / val-test:",shared)
print("Unique hashes:",h.iloc[keep].nunique())
# %%
def pipeline():
    return make_pipeline(SimpleImputer(strategy="median",copy=False),
                         VarianceThreshold(),
                         StandardScaler(copy=False))
def matrix(ids):
    return np.column_stack([raw[c].to_numpy()[ids] for c in features])
prep = pipeline()
X = prep.fit_transform(matrix(train))
V = prep.transform(matrix(val))
T = prep.transform(matrix(test))
yt,yv = y[train],y[val]
print(prep)
print("Removed:",np.array(features)[~prep[1].get_support()])
print(X.shape,V.shape,T.shape,X.dtype)
# %%
def processed_hash(x):
    return pd.util.hash_pandas_object(pd.DataFrame(x),index=False).to_numpy()
post = np.zeros(len(raw),dtype="uint64")
for ids,m in zip(parts.values(),(X,V,T)):
    post[ids] = processed_hash(m)
print("After transformation:",overlap(post,parts))
assert overlap(post,parts)==[0,0,0]
del post
gc.collect()
print("Elapsed seconds",round(time.perf_counter()-start))



