 # %%
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap
from threadpoolctl import threadpool_limits
limits = threadpool_limits(limits=4)
clock = time.perf_counter
def model(kind, value):
    if kind=="LR":
        return LogisticRegression(C=value, class_weight="balanced",
                                  max_iter=450, tol=1e-4, random_state=seed)
    return HistGradientBoostingClassifier(max_leaf_nodes=int(value),
                learning_rate=.15,max_iter=75,early_stopping=False,random_state=seed)
def scores(est,x):
    return est.predict_proba(x)[:,1]
tune,_ = train_test_split(np.arange(len(X)),train_size=150000,
                          stratify=yt,random_state=seed)
trials, best = [], {}
for kind,grid in {"LR":[.01,1.0],"HGB":[15,31]}.items():
    for value in grid:
        est = model(kind,value).fit(X[tune],yt[tune])
        trials.append((kind,value,ap(yv,scores(est,V))))
    best[kind] = max((r for r in trials if r[0]==kind), key=lambda r:r[2])[1]
search = pd.DataFrame(trials,columns=["model","C_or_leaves","val_AP"])
save(search,3,"grid")
print(search.to_string(index=False))
print("Selected:",best)
# %%
times, val_scores, fitted = {}, {}, {}
for kind,v in best.items():
    t = clock()
    fitted[kind] = model(kind,v).fit(X,yt)
    times[kind] = clock()-t
    val_scores[kind] = scores(fitted[kind],V)
    print(kind,"n =",len(yt),"seconds =",round(times[kind],2),
          "validation AP =",round(ap(yv,val_scores[kind]),7))
