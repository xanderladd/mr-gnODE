"""Model-free check on Chen 2024: does control-trial ALM/target covariation predict the photoinhibition effect? -> runs/chen_obs_gain.png"""
import numpy as np, json, glob, os
S="D:/mr-gnODE/ICML/data/synth"
rows=[]
for f in sorted(glob.glob(S+"/chen_*_stim.npz")):
    if "_ti_" in f: continue
    name=os.path.basename(f)[:-9]; z=np.load(S+"/"+name+".npz"); m=json.loads(str(z["meta"])); zs=np.load(f)
    R=len(m["regions"]); sb=m["stim_bin"]; b=m["bin_s"]
    pre=slice(sb-12,sb); w=slice(sb+1,sb+5)            # 300 ms before onset; 25-125 ms after
    alm_c=z["obs_0"][:,pre].mean((1,2))/b                # control: per-trial ALM pop rate before the stim time
    # ALM drop on stim trials, measured in the same window (includes light-locked interneuron spikes)
    alm_drop=(zs["obs_0"][:,w].mean()-z["obs_0"][:,w].mean())/b
    for r in range(1,R):
        tgt_c=z[f"obs_{r}"][:,pre].mean((1,2))/b
        sl=np.polyfit(alm_c,tgt_c,1)[0]; cc=np.corrcoef(alm_c,tgt_c)[0,1]
        obs=(zs[f"obs_{r}"][:,w].mean()-z[f"obs_{r}"][:,w].mean())/b
        rows.append((name[5:],m["regions"][r],cc,sl,alm_drop,sl*alm_drop,obs))
for x in rows: print(f"{x[0]:16s} {x[1]:9s} trial corr {x[2]:+.2f} slope {x[3]:+.3f}  ALM drop {x[4]:+6.1f} Hz -> implied {x[5]:+5.2f}  observed {x[6]:+5.2f} Hz")
A=np.array([(x[5],x[6]) for x in rows]); print("n",len(A),"implied vs observed r",np.corrcoef(A.T)[0,1].round(2),"median implied",np.median(A[:,0]).round(2),"median observed",np.median(A[:,1]).round(2))
th=np.array([(x[2]) for x in rows]); print("median trial corr",np.median(th).round(2))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cols={"Thalamus":"#2a6fdb","Striatum":"#e0a030","Midbrain":"#3aa676","Medulla":"#c0504d"}
fig,ax=plt.subplots(1,2,figsize=(9,3.8))
for reg,c in cols.items():
    p=[x for x in rows if x[1]==reg]
    ax[0].scatter([x[5] for x in p],[x[6] for x in p],color=c,s=22,label=reg,edgecolor="white",lw=.5)
    ax[1].scatter([x[4] for x in p],[x[6] for x in p],color=c,s=22,edgecolor="white",lw=.5)
for a in ax: a.axhline(0,color="#999",lw=.7); a.axvline(0,color="#999",lw=.7)
ax[0].plot([-10,10],[-10,10],"--",color="#888",lw=.8); ax[0].set_xlim(-12,25)
ax[0].set_xlabel("implied by control-trial covariation (Hz)\n(slope across trials x measured ALM change)"); ax[0].set_ylabel("observed downstream change, 25-125 ms (Hz)")
ax[0].set_title(f"A  observational estimate vs photoinhibition (r = {np.corrcoef(A.T)[0,1]:.2f})",loc="left",fontsize=9); ax[0].legend(fontsize=7)
ax[1].set_xlabel("measured ALM population change (Hz)\n(all good units, incl. light-driven interneurons)")
ax[1].set_title("B  measured ALM often RISES under VGAT-ChR2",loc="left",fontsize=9)
plt.tight_layout(); plt.savefig("D:/mr-gnODE/ICML/runs/chen_obs_gain.png",dpi=120)
