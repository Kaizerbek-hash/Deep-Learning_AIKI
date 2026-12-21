 # %%
import torch
from torch import nn
from copy import deepcopy
import matplotlib.pyplot as plt
from IPython.display import display,Image
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
class Detector(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Dropout(.15),
                                    nn.Linear(64,32),nn.ReLU(),nn.Dropout(.10),
                                    nn.Linear(32,1))
    def forward(self,x):
        return self.layers(x).squeeze(1)
seeds = [42,73,101]
torch.manual_seed(seed)
net = Detector(X.shape[1])
weight = torch.tensor([(yt==0).sum()/yt.sum()],dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
print(net)
print("Parameters",sum(p.numel() for p in net.parameters()),"positive weight",weight.item())
# %%
@torch.no_grad()
def logits(net,x):
    net.eval()
    return torch.cat([net(b) for b in torch.from_numpy(x).split(16384)])
def train_net(s):
    torch.manual_seed(s)
    net = Detector(X.shape[1])
    opt = torch.optim.Adam(net.parameters(),lr=.003,weight_decay=1e-5)
    x,binary = torch.from_numpy(X),torch.tensor(yt,dtype=torch.float32)
    history, peak, stale = [], -1, 0
    for epoch in range(1,21):
        net.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(8192):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[idx]),binary[idx])
            loss.backward()
            opt.step()
            total += len(idx)*loss.item()
        z = logits(net,V)
        vl = loss_fn(z,torch.tensor(yv,dtype=torch.float32)).item()
        quality = ap(yv,z.sigmoid().numpy())
        history.append((s,epoch,total/len(x),vl,quality))
        if quality>peak:
            peak,stale,state = quality,0,deepcopy(net.state_dict())
        else:
            stale += 1
            if stale>=3:
                break
    net.load_state_dict(state)
    torch.save(state,f"task4/best_{s}.pt")
    return net,history
print("Adam, batch 8192, patience 3, cap 20 epochs, seeds",seeds)
# %%
history = []
for s in seeds:
    name = f"MLP{s}"
    t = clock()
    fitted[name],run = train_net(s)
    times[name] = clock()-t
    history.extend(run)
    val_scores[name] = logits(fitted[name],V).sigmoid().numpy()
    print(name,len(run),"epochs",round(times[name],2),"s",flush=True)
curves = pd.DataFrame(history,columns=["seed","epoch","train","val","AP"])
save(curves,4,"curves")
peaks = curves.loc[curves.groupby("seed").AP.idxmax()].copy()
peaks["seconds"] = [times[f"MLP{s}"] for s in seeds]
save(peaks,4,"peaks")
print(peaks.to_string(index=False))
print(peaks[["AP","seconds"]].agg(["mean","std"]).to_string())
# %%
fig,axes = plt.subplots(2,1,figsize=(7,5),sharex=True,layout="constrained")
for (s,r),color in zip(curves.groupby("seed"),["#114678","#b3431c","#047960"]):
    axes[0].plot(r.epoch,r.train,color=color,label=f"{s} train")
    axes[0].plot(r.epoch,r.val,"--",color=color,label=f"{s} val")
    axes[1].plot(r.epoch,r.AP,".-",color=color,label=str(s))
for ax,lab in zip(axes,["Weighted BCE (loss)","Validation AP (fraction)"]):
    ax.set_ylabel(lab)
    ax.grid(alpha=.22)
    ax.legend(ncol=3,fontsize=8)
axes[1].set_xlabel("Epoch (passes through train)")
fig.savefig("task4/learning.png",dpi=200)
plt.close(fig)
display(Image(filename="task4/learning.png",width=690))
