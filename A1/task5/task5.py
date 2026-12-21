 # %%
from sklearn.metrics import (precision_recall_curve, confusion_matrix, roc_auc_score,
                             ConfusionMatrixDisplay)
def cut(ytrue,score):
    p,r,t = precision_recall_curve(ytrue,score)
    f = 2*p*r/np.maximum(p+r,1e-15)
    return t[np.argmax(f[:-1])]
threshold = {k:cut(yv,v) for k,v in val_scores.items()}
primary = ["LR","HGB","MLP42"]
winner = max(primary,key=lambda k:ap(yv,val_scores[k]))
print("Primary comparison",primary,"validation winner",winner)
print(pd.Series(threshold,name="validation max-F1 threshold").to_string())
# %%
def evaluate(truth,p,t,seconds,ms):
    tn,fp,fn,tp = confusion_matrix(truth,p>=t).ravel()
    return dict(AP=ap(truth,p),F1=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp),
                recall=tp/(tp+fn),FPR=fp/(fp+tn),ROC=roc_auc_score(truth,p),
                accuracy=(tp+tn)/len(p),threshold=t,train_s=seconds,ms10k=ms,
                TN=tn,FP=fp,FN=fn,TP=tp)
def predict(k,est,x):
    t0 = clock()
    p = logits(est,x).sigmoid().numpy() if k.startswith("MLP") else scores(est,x)
    return p,(clock()-t0)*1e7/len(x)
outputs,results = {},{}
truth = y[test]
for k,est in fitted.items():
    outputs[k],ms = predict(k,est,T)
    results[k] = evaluate(truth,outputs[k],threshold[k],times[k],ms)
metrics = pd.DataFrame(results).T
save(metrics,5,"test")
print(metrics.iloc[:,:6].round(7).to_string())
print(metrics.iloc[:,6:10].round(6).to_string())
print(metrics.iloc[:,10:].astype(int).to_string())
# %%
repeat = metrics.loc[["MLP"+str(s) for s in seeds]].agg(["mean","std"])
save(repeat,5,"seed_summary")
print(repeat.iloc[:,:7].T.round(8).to_string())
print(repeat[["train_s","ms10k"]].T.to_string())
fpr = metrics.at[winner,"FPR"]
print("FP per million benign / at test mix",fpr*1e6,fpr*(1-truth.mean())*1e6)
print("Baseline accuracy (all benign)",1-truth.mean())
# %%
pred = outputs[winner]>=threshold[winner]
cm = confusion_matrix(truth,pred)
fig,ax = plt.subplots(figsize=(4,3.1),layout="constrained")
ConfusionMatrixDisplay(cm,display_labels=["Benign","Attack"]).plot(
    ax=ax,cmap="Blues",values_format="d",colorbar=False)
ax.set_title(winner+" | test flows (count)")
fig.savefig("task5/matrix.png",dpi=200)
plt.close(fig)
display(Image(filename="task5/matrix.png",width=400))
# %%
family = labels.iloc[test].reset_index(drop=True)
by = pd.DataFrame({"family":family,"hit":pred}).loc[truth==1]
rec = by.groupby("family",observed=True).hit.agg(["sum","size"])
rec.columns = ["detected","total"]
rec["missed"] = rec.total-rec.detected
rec["recall"] = (rec.detected/rec.total).where(rec.total>=30)
save(rec,5,"recall")
print(rec.sort_values("missed",ascending=False).to_string(na_rep="counts only"))
# %%
wrong = np.flatnonzero(pred!=truth)
fields = ["Flow Duration","Total Fwd Packets","Total Backward Packets","Average Packet Size"]
errors = inspection.iloc[test[wrong]].copy()
errors.columns = ["us","fwd","bwd","avg_bytes"]
errors["family"] = family.iloc[wrong].to_numpy()
errors["score"] = outputs[winner][wrong]
errors["type"] = np.where(pred[wrong],"FP","FN")
sample = errors.groupby("type").sample(n=6,random_state=seed)
print(sample.round(3).to_string())
print("All errors, medians")
print(errors.groupby("type")[["us","fwd","bwd","avg_bytes"]].median())
save(errors.groupby(["type","family"])[["us","fwd","bwd","avg_bytes"]].median(),
     5,"error_medians")


