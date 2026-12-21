 # %%
# Negative control. Same fixed schema, all original rows, global preprocessing.
del X,V,T,net,fitted,val_scores
gc.collect()
na,nb,nc = split(np.arange(len(raw)))
print("Naive sizes:",len(na),len(nb),len(nc))
def copied(keys):
    return int(np.isin(keys[nc],keys[na]).sum())
print("Exact original feature + label copies:",copied(original))
print("Same model inputs:",copied(h.to_numpy()))
leaky = pipeline()
Z = leaky.fit_transform(matrix(np.arange(len(raw))))
print("Fit on all rows:",Z.shape)
# %%
naive = model("HGB",best["HGB"])
zx = Z[na]
t = clock()
naive.fit(zx,y[na])
duration = clock()-t
del zx
boundary = cut(y[nb],scores(naive,Z[nb]))
p,ms = predict("HGB",naive,Z[nc])
control = evaluate(y[nc],p,boundary,duration,ms)
comparison = pd.DataFrame({"clean":results["HGB"],"naive":control})
comparison["change"] = comparison.naive-comparison.clean
save(comparison,6,"comparison")
print(comparison.round(8).to_string())
print("Attack shares:",truth.mean(),y[nc].mean())
print("Total seconds",round(clock()-start))
