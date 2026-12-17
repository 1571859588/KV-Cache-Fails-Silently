#!/usr/bin/env python3
"""Fig 1-3 for ICML, drawn with REAL measured data from artifact/results.
Style mirrors apevon/fig1_lattice.py (DejaVu Serif, navy/rust/green/slate,
no top/right spines, panel labels top-left, 300 dpi, PNG+PDF)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

NAVY="#1E3A5F"; RUST="#C85A32"; GREEN="#2E6F5E"; SLATE="#64748B"
RES="/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/artifact/results"
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","latex_icml","figs")

plt.rcParams.update({
    "font.family":"serif","font.serif":["DejaVu Serif"],"font.size":7.2,
    "axes.linewidth":0.6,"axes.edgecolor":"#333333",
    "xtick.major.width":0.5,"ytick.major.width":0.5,
    "xtick.major.size":2.2,"ytick.major.size":2.2,
    "mathtext.fontset":"dejavuserif","savefig.facecolor":"white"})

def rd(fn):
    d=[]
    for l in open(os.path.join(RES,fn)):
        l=l.strip()
        if l: d.append(json.loads(l))
    return d

def save(fig,name):
    os.makedirs(OUT,exist_ok=True)
    fig.savefig(os.path.join(OUT,name+".png"),dpi=300,bbox_inches="tight",pad_inches=0.02)
    fig.savefig(os.path.join(OUT,name+".pdf"),bbox_inches="tight",pad_inches=0.02)
    print("saved",name)

# ---------- load real data ----------
fmt={r["arm"]:r for r in rd("exp10_format_2x2.jsonl")}
blk={r["arm"]:r for r in rd("exp10_blockfloat.jsonl")}
amp=[r for r in rd("exp10_amp_decomp.jsonl")]
gainj=json.load(open(os.path.join(RES,"exp10_fullgain_v2.json")))
gains={g["layer"]:g["gain_mean"] for g in gainj["gains"]}
edge=rd("exp10_binade_edge.jsonl")
gt=rd("exp10_gt16.jsonl")
pred={r["model"]:r for r in rd("exp10_pred.jsonl")}
serv=rd("exp10_serving_alpha.jsonl")
bf16=fmt["bf16"]["nll"]

# =================== FIG 1 ===================
fig=plt.figure(figsize=(6.8,2.30))
gs=fig.add_gridspec(1,3,width_ratios=[1.0,1.22,1.30],wspace=0.42,
                    left=0.085,right=0.985,top=0.80,bottom=0.20)
# (a) per-layer amplification gain (real fullgain_v2)
ax=fig.add_subplot(gs[0,0])
L=np.arange(28); g=np.array([gains.get(i,1.0) for i in L])
ax.bar(L,g,color=[RUST if i==0 else NAVY for i in L],width=0.72,linewidth=0)
ax.axhline(1.0,color=SLATE,lw=0.7,ls=(0,(3,2)))
ax.set_yscale("log"); ax.set_ylim(0.85,400); ax.set_xlim(-0.8,27.8)
ax.set_yticks([1,10,100]); ax.set_yticklabels(["1","10","100"])
ax.set_xlabel("layer",labelpad=2); ax.set_ylabel("NLL gain @ 5% noise",labelpad=1)
ax.text(1.2,230,"213.7",color=RUST,fontsize=6.6)
ax.text(8.5,150,"DC/AC 23.6 @ L0",color=SLATE,fontsize=5.6)
ax.spines[["top","right"]].set_visible(False)
ax.set_title("damage is layer-0 only",fontsize=7.2,pad=3,loc="left")

# (b) schematic: real dc_rms / mean_eta / ac_rms
dcr=26.722; eta=0.7807; sig=1.585   # real
b=round(dcr/eta-0.5)*eta+0.5*eta     # put on a tie
axb=fig.add_subplot(gs[0,1])
xlo,xhi=b-2.2*eta,b+2.2*eta
axb.set_xlim(xlo,xhi); axb.set_ylim(-0.46,1.16); axb.axhline(0,color="#333",lw=0.65)
for k in range(-3,4):
    gx=b+k*eta
    if xlo<gx<xhi: axb.plot([gx,gx],[0,0.085],color=NAVY,lw=0.9,solid_capstyle="butt")
xs=np.linspace(xlo,xhi,600); dens=np.exp(-0.5*((xs-(b+0.35*eta))/(sig))**2*0.02)
dens=np.exp(-0.5*((xs-(b+0.35*eta))/(0.55*eta))**2)
axb.fill_between(xs,0,0.90*dens,color=RUST,alpha=0.16,lw=0)
axb.plot(xs,0.90*dens,color=RUST,lw=0.85)
axb.axvline(b,color=RUST,lw=0.7,ls=(0,(2,1.5)))
axb.text(b,0.965,"DC $b$ on a tie",color=RUST,fontsize=6.1,ha="center")
axb.annotate("",xy=(b-0.5*eta,0.47),xytext=(b+0.5*eta,0.47),
             arrowprops=dict(arrowstyle="<->",color=SLATE,lw=0.55))
axb.text(b+0.05*eta,0.515,"AC cloud",ha="left",color=SLATE,fontsize=5.9)
axb.text(xlo+0.1*eta,-0.11,r"ULP $\eta=2^{\lfloor\log_2|b|\rfloor-3}$",color=NAVY,fontsize=5.9)
axb.text(xlo+0.1*eta,-0.33,"tokens on both sides flip\nresidual sign",color=SLATE,fontsize=5.8)
axb.set_yticks([]); axb.set_xlabel("key value in one channel",labelpad=1)
axb.spines[["left","right","top"]].set_visible(False)
axb.set_title("the DC sits on a binade tie",fontsize=7.2,pad=3,loc="left")

# (c) residual sign (schematic with real b, eta, sig)
axc=fig.add_subplot(gs[0,2])
rng=np.random.default_rng(3); n=150
xt=rng.normal(0,0.55*eta,n)
rsym=np.round((b+xt)/eta)*eta-(b+xt)
rzp =np.round(xt/(eta/16))*(eta/16)-xt
idx=np.arange(1,n+1); axc.axhline(0,color="#333",lw=0.5)
axc.plot(idx,rzp,color=GREEN,lw=0.55,marker="o",ms=1.5,mfc=GREEN,mec="none")
axc.plot(idx,rsym,color=RUST,lw=0.55,marker="o",ms=1.5,mfc=RUST,mec="none")
axc.set_xlim(0,n+1); axc.set_ylim(-1.05*eta,1.05*eta)
axc.set_xlabel("token index",labelpad=1); axc.set_ylabel(r"rounding residual $r_t$",labelpad=1)
axc.text(6,0.80*eta,r"symmetric e4m3: sign follows $x_t$",color=RUST,fontsize=5.8,
         bbox=dict(facecolor="white",edgecolor="none",alpha=0.85,pad=0.6))
axc.text(6,-0.92*eta,r"zero-point: $16\times$ smaller",color=GREEN,fontsize=5.8,
         bbox=dict(facecolor="white",edgecolor="none",alpha=0.85,pad=0.6))
axc.spines[["top","right"]].set_visible(False)
axc.set_title("residual becomes content-coupled",fontsize=7.2,pad=3,loc="left")
for a,lab in [(ax,"(a)"),(axb,"(b)"),(axc,"(c)")]:
    a.text(-0.19,1.09,lab,transform=a.transAxes,fontsize=8,fontweight="bold")
save(fig,"fig1_lattice")

# =================== FIG 2 ===================
fig2=plt.figure(figsize=(7.0,2.45))
g2=fig2.add_gridspec(1,2,width_ratios=[1.25,1.05],wspace=0.30,
                     left=0.075,right=0.985,top=0.80,bottom=0.20)
# (a) 2x2 format map (real NLL)
axm=fig2.add_subplot(g2[0,0]); axm.set_xlim(0,3); axm.set_ylim(0,2)
axm.set_xticks([]); axm.set_yticks([])
for s in axm.spines.values(): s.set_visible(False)
cells=[("INT8\nsymmetric",1.597,NAVY,0,0),("INT8\n+zero-point",1.5975,NAVY,0,1),
       ("e4m3\nsymmetric",4.0039,RUST,1,0),("e4m3\n+zero-point",1.6022,NAVY,1,1)]
for lab,val,col,cx,cy in cells:
    x=cx; y=1-cy
    fill="#E8EEF4" if col==NAVY else "#F7E4DC"
    axm.add_patch(Rectangle((x*1.45,y),1.30,0.86,facecolor=fill,edgecolor="#333",lw=0.6))
    axm.text(x*1.45+0.65,y+0.66,lab,ha="center",va="center",fontsize=6.0,color="#222")
    axm.text(x*1.45+0.65,y+0.30,f"{val:.2f}",ha="center",va="center",fontsize=9.5,
             color=col,fontweight="bold")
    verdict="cliff" if val>3 else "immune"
    axm.text(x*1.45+0.65,y+0.10,verdict,ha="center",va="center",fontsize=5.6,
             color=RUST if verdict=="cliff" else GREEN)
axm.set_xlim(0,3.95)
axm.text(0.65,1.95,"symmetric",ha="center",fontsize=5.8,color=SLATE)
axm.text(2.10,1.95,"asymmetric +zp",ha="center",fontsize=5.8,color=SLATE)
axm.text(2.92,1.55,"block-float",fontsize=5.6,color=SLATE)
axm.text(2.92,1.33,"MXFP8",fontsize=5.6,color=RUST); axm.text(3.62,1.33,"4.01",fontsize=5.6,color=RUST)
axm.text(2.92,1.13,"NVFP4",fontsize=5.6,color=RUST); axm.text(3.62,1.13,"4.75",fontsize=5.6,color=RUST)
axm.set_title("only symmetric floating storage cliffs",fontsize=7.2,pad=3,loc="left")

# (b) dumbbell real
axd=fig2.add_subplot(g2[0,1])
arms=[("INT8 sym",fmt["int8_sym_pt"]["nll"]),("INT8 +zp",fmt["int8_asym_ch"]["nll"]),
      ("e4m3 sym",fmt["fp8_sym_pt_e4m3"]["nll"]),("e4m3 +zp",fmt["fp8_asym_ch"]["nll"]),
      ("MXFP8",blk["mxfp8"]["nll"]),("NVFP4",blk["nvfp4"]["nll"])]
ys=np.arange(len(arms))[::-1]
for y,(lab,v) in zip(ys,arms):
    cliff=v>3
    axd.plot([bf16,v],[y,y],color=(RUST if cliff else GREEN),lw=0.8,alpha=0.55)
    axd.plot(bf16,y,marker="o",ms=4.2,mfc="white",mec=NAVY,mew=0.8)
    axd.plot(v,y,marker="s",ms=4.2,mfc=(RUST if cliff else GREEN),mec="none")
axd.axvline(bf16,color=NAVY,lw=0.6,ls=(0,(3,2)))
axd.set_yticks(ys); axd.set_yticklabels([a[0] for a in arms],fontsize=6.2)
axd.set_xlim(1.4,5.0); axd.set_xlabel("NLL (probe)",labelpad=1)
axd.axvspan(1.55,1.65,color=GREEN,alpha=0.10,lw=0)
axd.set_ylim(-1.35,ys[0]+0.5)
axd.text(1.60,-1.05,"BF16 band",fontsize=5.6,color=GREEN,ha="center")
axd.spines[["top","right"]].set_visible(False)
axd.set_title("a zero-point returns e4m3 to the band",fontsize=7.2,pad=3,loc="left")
for a,lab in [(axm,"(a)"),(axd,"(b)")]:
    a.text(-0.10,1.09,lab,transform=a.transAxes,fontsize=8,fontweight="bold")
save(fig2,"fig2_formatmap")

# =================== FIG 3 ===================
fig3=plt.figure(figsize=(7.0,2.35))
g3=fig3.add_gridspec(1,2,width_ratios=[1.15,1.0],wspace=0.32,
                     left=0.075,right=0.985,top=0.80,bottom=0.205)
# (a) real alpha sweep, 16 measured points
ax3=fig3.add_subplot(g3[0,0])
for fmtname,col in [("e4m3",RUST),("e5m2",SLATE)]:
    pts=sorted([(r["alpha"],r["nll"]) for r in edge if r["fmt"]==fmtname])
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    ax3.plot(xs,ys,color=col,lw=0.9,marker="o",ms=3.0,mfc=col,mec="none",
             label=("e4m3" if col==RUST else "e5m2"))
ax3.axvline(1.0,color="#333",lw=0.6)
ax3.axhspan(1.4,2.0,color=GREEN,alpha=0.08,lw=0)
ax3.set_yscale("log");
ax3.yaxis.set_major_locator(FixedLocator([1.5,2,3,4,6,8]))
ax3.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f"{v:g}"))
ax3.yaxis.set_minor_formatter(NullFormatter())
ax3.set_xlabel(r"DC rescale $\alpha$",labelpad=1)
ax3.set_ylabel("NLL",labelpad=1); ax3.set_xlim(0.955,1.01); ax3.set_ylim(1.3,11)
ax3.legend(frameon=False,fontsize=6.0,loc="lower left",handlelength=1.2)
ax3.annotate("4.02",xy=(1.0,4.02),xytext=(1.0025,5.6),fontsize=5.8,color=RUST,
             arrowprops=dict(arrowstyle="-",color=RUST,lw=0.4))
ax3.text(0.9805,9.2,"e5m2 window",fontsize=5.7,color=SLATE)
ax3.spines[["top","right"]].set_visible(False)
ax3.set_title("placement, not format",fontsize=7.2,pad=3,loc="left")
# (b) serving F1 vs alpha (real) + refs
ax3b=fig3.add_subplot(g3[0,1])
app=sorted([(float(r["alpha"]),r["f1_mean"]) for r in serv if r["mode"]=="app"])
xs=[p[0] for p in app]; ys=[p[1] for p in app]
ax3b.axhline(0.5425,color=NAVY,lw=0.7,ls=(0,(3,2))); ax3b.text(0.992,0.575,"BF16 0.5425",fontsize=5.6,color=NAVY)
ax3b.axhline(0.5206,color=GREEN,lw=0.7,ls=(0,(1,2))); ax3b.text(0.992,0.470,"skip-0 0.5206",fontsize=5.6,color=GREEN)
ax3b.plot(xs,ys,color=RUST,lw=0.9,marker="s",ms=3.4,mfc=RUST,mec="none")
ax3b.annotate("PPL recovers,\nF1 does not",xy=(1.02,0.112),xytext=(1.001,0.30),
              fontsize=5.8,color=RUST,arrowprops=dict(arrowstyle="-",color=RUST,lw=0.4))
ax3b.set_xlabel(r"serving $\alpha$",labelpad=1); ax3b.set_ylabel("task F1",labelpad=1)
ax3b.set_ylim(0,0.62); ax3b.set_xlim(0.985,1.025)
ax3b.spines[["top","right"]].set_visible(False)
ax3b.set_title("same knob, no transfer",fontsize=7.2,pad=3,loc="left")
for a,lab in [(ax3,"(a)"),(ax3b,"(b)")]:
    a.text(-0.16,1.09,lab,transform=a.transAxes,fontsize=8,fontweight="bold")
save(fig3,"fig3_staircase")
print("ALL DONE")
