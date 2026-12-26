"""Reproduce report figures using saved experiment summaries only.

This script performs no fitting, model selection, or evaluation. It reads results/
and writes vector PDFs, PNG previews, plotted source tables, and a manifest under
report_assets/. Run from any directory with Python 3 and matplotlib/pandas/numpy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "report_assets"
COLORS = {"LR": "#356C9B", "RF": "#C5823F"}
MARKERS = {"LR": "o", "RF": "s"}
MANIFEST = {
    "backend": "Python / matplotlib",
    "script": "prepare_report_figures.py",
    "data_policy": "Read saved results only; no training, selection, or new test evaluation.",
    "figures": [],
    "sources": {},
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 7,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .65, "lines.linewidth": 1.35, "lines.markersize": 3.5,
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "savefig.facecolor": "white",
})


def read(stage: str, stem: str) -> pd.DataFrame:
    path = ROOT / "results" / stage / f"{stem}.csv"
    key = path.relative_to(ROOT).as_posix()
    frame = pd.read_csv(path)
    MANIFEST["sources"][key] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(frame), "columns": frame.columns.tolist(),
    }
    return frame


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.45, color="#E2E5E8")


def title(ax, letter, text):
    ax.set_title(f"{letter}  {text}", loc="left", pad=7, fontweight="bold")


def model_legend(ax, **kwargs):
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=m)
               for m in ["LR", "RF"]]
    ax.legend(handles=handles, **kwargs)


def save(fig, stem, table, *, conclusion, caption, mappings, uncertainty):
    OUT.mkdir(exist_ok=True)
    fig.canvas.draw()
    # Export at the declared physical dimensions, without bbox-induced resizing.
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    table.to_csv(OUT / f"{stem}_data.csv", index=False)
    MANIFEST["figures"].append({
        "stem": stem, "size_inches": fig.get_size_inches().tolist(),
        "archetype": "quantitative grid", "conclusion": conclusion,
        "caption": caption, "source_mappings": mappings, "uncertainty": uncertainty,
        "source_table": f"{stem}_data.csv", "exports": [f"{stem}.pdf", f"{stem}.png"],
        "statistics": "Descriptive summaries; no significance test or confidence interval.",
    })
    plt.close(fig)


def official_outage():
    d = read("final", "outage_summary").query("p == 0").copy()
    assert len(d) == 14 and d.n.eq(1111).all()
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.35), sharey=True)
    fig.subplots_adjust(left=.075, right=.99, bottom=.21, top=.84, wspace=.13)
    points = []
    for ax, fault, letter in zip(axes, ["random", "common"], ["a", "b"]):
        for model in ["LR", "RF"]:
            part = d.loc[d.model.eq(model) & d.fault.isin(["clean", fault])].sort_values("k")
            yerr = part.fault_group_sd_pp if fault == "random" else None
            ax.errorbar(part.k, 100 * part.accuracy, yerr=yerr,
                        color=COLORS[model], marker=MARKERS[model], capsize=2.2,
                        elinewidth=.8, capthick=.8, label=model)
            for row in part.itertuples():
                points.append({"panel": fault, "model": model, "k": row.k,
                               "accuracy_pct": 100*row.accuracy,
                               "outage_set_sd_pp": row.fault_group_sd_pp if fault == "random" else np.nan})
        title(ax, letter, "Random AP failures" if fault == "random" else "Most-common AP failures")
        ax.set(xlim=(-.7, 20.7), ylim=(81.8, 92.5), xticks=[0, 5, 10, 20],
               yticks=[82, 84, 86, 88, 90, 92], xlabel="Failed AP count, k")
        grid(ax)
    axes[0].set_ylabel("Building-floor accuracy (%)")
    axes[1].legend(loc="lower left", ncol=2, handlelength=2.0)
    fig.text(.075, .035, "Official held-out test: 1,111 scans. Random-outage bars: ±1 SD across 20 AP sets.",
             fontsize=6.6, color="#4C5359")
    save(fig, "fig01_official_outage", pd.DataFrame(points),
         conclusion="Common-AP outages are more damaging than equally sized random outages; RF retains higher absolute official-test accuracy.",
         caption="Official held-out building-floor accuracy under random (a) and most-common (b) AP failures. The zero-failure point is clean evaluation. Random failures average 20 shared AP sets; error bars are one sample standard deviation across AP sets after averaging RF predictions' accuracy across three model seeds. RF curves are means over seeds 42, 43, and 44; LR is deterministic. Common-AP curves show descriptive point estimates without error bars. All conditions use the same 1,111 official test scans.",
         mappings=[{"file":"results/final/outage_summary.csv", "filter":"p == 0; clean and each outage type", "columns":["model","fault","k","n","accuracy","fault_group_sd_pp"], "transform":"accuracy × 100; fault_group_sd_pp is already in percentage points"}],
         uncertainty="Random panels only: ±1 SD over 20 outage sets after RF seed averaging. No intervals across test samples; RF seed variability is not represented by these bars.")


def drop_reversal():
    d = read("final", "e6_vs_development").query("k == 20").copy()
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 2.3), sharey=True)
    fig.subplots_adjust(left=.15, right=.99, bottom=.18, top=.79, wspace=.12)
    points = []
    for ax, fault, letter in zip(axes, ["random", "common"], ["a", "b"]):
        for j, model in enumerate(["LR", "RF"]):
            r = d.loc[d.model.eq(model) & d.fault.eq(fault)].iloc[0]
            vals = [r.accuracy_drop_pp_dev, r.accuracy_drop_pp_test]
            x = np.arange(2) + (j-.5)*.34
            ax.bar(x, vals, width=.32, color=COLORS[model], label=model, zorder=3)
            for xpos, val, stage in zip(x, vals, ["Development", "Official"]):
                ax.text(xpos, val+.19, f"{val:.2f}", ha="center", va="bottom", fontsize=6.1)
                points.append({"fault":fault,"model":model,"stage":stage,"accuracy_drop_pp":val})
        title(ax, letter, "Random 20" if fault == "random" else "Common 20")
        ax.set(xticks=[0,1], xticklabels=["Dev.","Official"], ylim=(0,10.1), yticks=[0,2,4,6,8,10])
        grid(ax)
    axes[0].set_ylabel("Accuracy drop from clean (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.58,1.015), handlelength=1.2)
    save(fig,"fig02_drop_reversal",pd.DataFrame(points),
         conclusion="The smaller common-20 accuracy drop changes from RF on development folds to LR on the official test, while the random-20 ordering persists.",
         caption="Accuracy drops relative to each model's clean baseline at k=20. Development estimates aggregate five held-out location folds (19,937 scans); official estimates use 1,111 test scans. RF has the smaller common-20 drop during development (6.60 versus 8.75 pp), whereas LR has the smaller drop on the official set (6.03 versus 6.45 pp). This reversal concerns the drop, not absolute accuracy; RF remains more accurate on the official set. Bars are descriptive point estimates and do not show uncertainty.",
         mappings=[{"file":"results/final/e6_vs_development.csv","filter":"k == 20","columns":["model","fault","k","accuracy_drop_pp_dev","accuracy_drop_pp_test","n_dev","n_test"],"transform":"None; drop columns already use percentage points."}],
         uncertainty="None drawn. Development fold variation, random-outage variation, and official RF seed variation are distinct and are not pooled.")


def concentrated_damage():
    dose = read("final","loss_dose").query("p == 0").copy()
    recall = read("final","class_recall").query("p == 0").copy()
    bins = [(-1,0,"0"),(0,2,"1–2"),(2,5,"3–5"),(5,9,"6–9"),(9,20,"10+")]
    dose_rows = []
    for model in ["LR","RF"]:
        for lo,hi,label in bins:
            b = dose.loc[dose.model.eq(model) & dose.lost_ap_count.gt(lo) & dose.lost_ap_count.le(hi)]
            clean = np.average(b.clean_accuracy, weights=b.n)
            outage = np.average(b.outage_accuracy, weights=b.n)
            dose_rows.append({"panel":"dose","model":model,"group":label,"n":int(b.n.sum()),
                              "clean_pct":100*clean,"outage_pct":100*outage,"drop_pp":100*(clean-outage)})
    q = pd.DataFrame(dose_rows)
    assert q.groupby("model").n.sum().eq(1111).all()
    clean = recall.loc[recall.condition.eq("clean")]
    merged = recall.loc[recall.condition.eq("common20")].merge(clean, on=["model","p","label"], suffixes=("_outage","_clean"),validate="one_to_one")
    merged["drop_pp"] = 100*(merged.recall_clean-merged.recall_outage)
    labels = sorted(merged.label.unique())
    fig,axes = plt.subplots(1,2,figsize=(6.75,2.55),gridspec_kw={"width_ratios":[1,1.37]})
    fig.subplots_adjust(left=.075,right=.99,bottom=.25,top=.84,wspace=.28)
    left,right = axes
    for j,model in enumerate(["LR","RF"]):
        b=q.loc[q.model.eq(model)]
        left.bar(np.arange(len(b))+(j-.5)*.34,b.drop_pp,width=.32,color=COLORS[model],label=model)
        r=merged.loc[merged.model.eq(model)].set_index("label").loc[labels]
        right.bar(np.arange(len(r))+(j-.5)*.36,r.drop_pp,width=.34,color=COLORS[model],label=model)
    counts=q.loc[q.model.eq("LR"),"n"].tolist()
    left.set(xticks=np.arange(5),xticklabels=[f"{b[2]}\nn={n}" for b,n in zip(bins,counts)],
             ylabel="Accuracy drop (pp)",xlabel="Observed signals removed per scan",ylim=(-2,45),yticks=[0,10,20,30,40])
    right.axvspan(7.5,12.5,color="#F3F4F5",zorder=0)
    for x in [3.5,7.5]: right.axvline(x,color="#CBD0D5",linewidth=.65,linestyle="--")
    right.axhline(0,color="#889098",linewidth=.6)
    right.set(xticks=np.arange(13),xticklabels=[v.replace("_",":") for v in labels],
              ylabel="Recall drop (pp)",xlabel="Building:floor class",ylim=(-8,70),yticks=[0,20,40,60],xlim=(-.6,12.6))
    right.tick_params(axis="x",labelsize=6.2,pad=2)
    title(left,"a","Loss dose under common 20")
    title(right,"b","Class-specific recall loss")
    left.legend(ncol=2,loc="upper left",handlelength=1.2)
    for ax in axes: grid(ax)
    fig.text(.075,.025,"Official test; clean and outage metrics use the same scans within each group. Shading marks building 2.",fontsize=6.5,color="#4C5359")
    recall_rows=[{"panel":"recall","model":r.model,"group":r.label,"n":r.support_clean,
                  "clean_pct":100*r.recall_clean,"outage_pct":100*r.recall_outage,"drop_pp":r.drop_pp}
                 for r in merged.itertuples()]
    save(fig,"fig03_concentrated_damage",pd.concat([q,pd.DataFrame(recall_rows)],ignore_index=True),
         conclusion="Official common-20 damage is concentrated in scans losing many observed signals and in building-2 classes.",
         caption="Where common-20 failures cause damage on the official test. (a) Accuracy drop within groups defined by the number of observed signals removed; counts denote distinct test scans. Saved exact-count summaries are combined using scan-count weights. Zero-loss scans are unchanged. (b) Clean-to-outage recall drop for every building-floor class; shading identifies building 2. RF metrics average three model seeds. These are descriptive conditional summaries, without confidence intervals; dose groups differ in class composition and do not establish a causal dose response.",
         mappings=[{"file":"results/final/loss_dose.csv","filter":"p == 0","columns":["model","lost_ap_count","n","clean_accuracy","outage_accuracy"],"transform":"Bin removed counts into 0, 1–2, 3–5, 6–9, 10+; compute n-weighted clean/outage accuracy, then 100×(clean−outage)."},
                   {"file":"results/final/class_recall.csv","filter":"p == 0; clean vs common20","columns":["model","condition","label","support","recall"],"transform":"Within each model/class, 100×(clean recall−common20 recall). All 13 classes are displayed."}],
         uncertainty="No intervals. RF is a mean across three seeds; sample counts label dose bins. Conditional groups are not independent experimental manipulations.")


def regularization():
    d=read("development","regularization_curve")
    fig,axes=plt.subplots(1,2,figsize=(6.75,2.3),gridspec_kw={"width_ratios":[1.5,1]})
    fig.subplots_adjust(left=.075,right=.99,bottom=.23,top=.84,wspace=.23)
    colors={"clean":"#52606C","random":"#356C9B","common":"#C5823F"}
    names={"clean":"Clean","random":"Random 20","common":"Common 20"}
    for fault in ["clean","random","common"]:
        b=d.loc[d.fault.eq(fault)].sort_values("C")
        y=100*b.accuracy.to_numpy()
        axes[0].plot(b.C,y,color=colors[fault],marker="o",label=names[fault])
        axes[0].fill_between(b.C,y-b.fold_sd_pp,y+b.fold_sd_pp,color=colors[fault],alpha=.12,linewidth=0)
    clean=d.loc[d.fault.eq("clean")].sort_values("C")
    axes[0].plot(clean.C,100*clean.train_accuracy,color="#81888D",ls=":",marker="x",label="Training")
    axes[0].set(ylabel="Building-floor accuracy (%)",ylim=(85.4,100.7),yticks=[86,90,94,98,100])
    axes[0].legend(ncol=2,loc="center left",bbox_to_anchor=(.04,.37),handlelength=1.7,columnspacing=1.1,fontsize=6.5)
    axes[1].plot(clean.C,clean.coefficient_l2,color=COLORS["LR"],marker="o")
    axes[1].set(ylabel="Coefficient L2 norm",ylim=(0,47),yticks=[0,10,20,30,40])
    for ax in axes:
        ax.set(xscale="log",xlabel="Inverse regularization strength, C",xticks=[.01,.1,1,10,100])
        ax.set_xticklabels(["0.01","0.1","1","10","100"])
        ax.axvline(.1,ls="--",color="#8E9499",linewidth=.75,zorder=0)
        grid(ax)
    title(axes[0],"a","Development accuracy")
    title(axes[1],"b","Model coefficient size")
    fig.text(.075,.035,"Bands: ±1 SD across 5 location folds. Dashed line: selected C = 0.1. Smaller C means stronger regularization.",fontsize=6.5,color="#4C5359")
    save(fig,"fig04_regularization",d,
         conclusion="Larger LR C increases coefficient size and reduces development accuracy; the saved selection is C=0.1.",
         caption="LR regularization on five development location folds. (a) Clean and outage validation accuracy, with bands showing one standard deviation across folds; the dotted curve is mean training accuracy. Random/common curves use k=20. (b) Mean coefficient L2 norm. Dashed vertical lines mark the saved selection C=0.1. Means are scan-count weighted as stored; fold SDs describe variation across the five folds, not uncertainty on the official test. Lower C corresponds to stronger regularization.",
         mappings=[{"file":"results/development/regularization_curve.csv","filter":"all rows; coefficient/training curves use fault == clean to avoid duplicate entries","columns":["C","fault","accuracy","fold_sd_pp","train_accuracy","coefficient_l2"],"transform":"Accuracy columns ×100; coefficient_l2 and fold_sd_pp unchanged."}],
         uncertainty="Accuracy bands only: ±1 SD across five location folds, as saved in fold_sd_pp. Coefficient norm and training accuracy show saved weighted means without spread.")


def augmentation():
    d=read("development","outage_summary_all")
    select=read("development","augmentation_cv")
    keys=["model","fault","k"]
    base=d.loc[d.p.eq(0),keys+["accuracy"]]
    q=d.merge(base,on=keys,suffixes=("","_baseline"),validate="many_to_one")
    q["gain_pp"]=100*(q.accuracy-q.accuracy_baseline)
    order=[("clean",0)]+[(f,k) for f in ["random","common"] for k in [5,10,20]]
    labels=["Clean","R5","R10","R20","C5","C10","C20"]
    fig,axes=plt.subplots(1,2,figsize=(6.75,2.55))
    fig.subplots_adjust(left=.075,right=.90,bottom=.27,top=.83,wspace=.16)
    norm=TwoSlopeNorm(vmin=-1.05,vcenter=0,vmax=1.05)
    plotted=[]
    for ax,model,letter in zip(axes,["LR","RF"],["a","b"]):
        b=q.loc[q.model.eq(model)].pivot(index="p",columns=["fault","k"],values="gain_pp").reindex(index=[0,.1,.2,.3],columns=pd.MultiIndex.from_tuples(order))
        data=b.to_numpy()
        assert np.isfinite(data).all() and np.allclose(data[0],0)
        mesh=ax.pcolormesh(np.arange(8),np.arange(5),data,cmap="RdBu",norm=norm,edgecolors="white",linewidth=.5,rasterized=False)
        ax.set(xlim=(0,7),ylim=(4,0),xticks=np.arange(7)+.5,xticklabels=labels,
               yticks=np.arange(4)+.5,yticklabels=["0 (ref.)","0.1","0.2","0.3"],xlabel="Evaluation scenario")
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
        for i,p in enumerate(b.index):
            for j,(fault,k) in enumerate(order):
                val=data[i,j]
                text="0.00" if abs(val)<.005 else f"{val:+.2f}"
                ax.text(j+.5,i+.5,text,ha="center",va="center",fontsize=6.4,
                        color="white" if abs(val)>.72 else "#20282F")
                plotted.append({"model":model,"p":p,"fault":fault,"k":k,"gain_pp":val})
        title(ax,letter,model)
        ax.axvline(1,color="#8E969B",lw=.8)
        ax.axvline(4,color="#8E969B",lw=.8)
    axes[0].set_ylabel("Training mask probability, p")
    axes[1].tick_params(labelleft=False)
    cax=fig.add_axes([.918,.27,.014,.56])
    cb=fig.colorbar(mesh,cax=cax,ticks=[-1,-.5,0,.5,1]);cb.set_label("Accuracy gain (pp)",fontsize=7)
    cb.solids.set_rasterized(False)
    fig.text(.075,.075,"R: random AP failures; C: most-common AP failures; number: failed AP count.",fontsize=6.5,color="#4C5359")
    fig.text(.075,.025,"Each cell compares with p = 0 in the same scenario. Saved selection: p = 0 for both models.",fontsize=6.5,color="#4C5359")
    assert select.loc[select.selected,"p"].eq(0).all()
    save(fig,"fig05_augmentation",pd.DataFrame(plotted),
         conclusion="Mask augmentation can improve common-20 accuracy, particularly for RF, but the saved overall selection remains p=0 for both models.",
         caption="Development accuracy changes from training-time masking, relative to p=0 within each evaluation scenario. R and C denote random and most-common failures, respectively; numbers denote failed AP counts. The reference row is exactly zero. Cells show saved scan-weighted means across five location folds, with augmented models averaged across three mask seeds and random scenarios averaged across 20 outage sets. RF improves under common-20 masking, but the saved average over all six outage conditions decreases for every nonzero p; the clean-accuracy-constrained selection therefore retains p=0 for both models. No uncertainty is encoded in this heatmap.",
         mappings=[{"file":"results/development/outage_summary_all.csv","filter":"all models and p; seven clean/outage conditions","columns":["model","p","fault","k","accuracy"],"transform":"Within model/fault/k, gain_pp=100×(accuracy at p−accuracy at p=0)."},
                   {"file":"results/development/augmentation_cv.csv","filter":"selected == True","columns":["model","p","selected","fault_gain_pp","clean_cost_pp"],"transform":"Saved p selection is checked; no new selection is performed."}],
         uncertainty="No intervals; heatmap displays descriptive mean gains only. Separate fold, training-mask, and random-outage variation is not pooled.")


def margin_case():
    contributions=read("development","case_contributions")
    cases=read("development","error_cases")
    c=contributions.query("fold == 1 and row == 736 and k == 5").copy()
    r=cases.query("model == 'LR' and fold == 1 and row == 736 and k == 5").iloc[0]
    assert len(c)==4 and np.isclose(c.contribution.sum(),r.margin_change)
    assert np.isclose(r.margin_before+c.contribution.sum(),r.margin_after)
    values=[r.margin_before,*c.contribution.tolist(),r.margin_after]
    labels=["Clean",*[ap.replace("WAP","AP") for ap in c.ap],"Outage"]
    bottom=[0.]
    running=r.margin_before
    for value in c.contribution:
        bottom.append(running)
        running+=value
    bottom.append(0.)
    fig,ax=plt.subplots(figsize=(3.25,2.4))
    fig.subplots_adjust(left=.18,right=.985,bottom=.29,top=.82)
    colors=["#65717A",*[COLORS["LR"] if x>0 else COLORS["RF"] for x in c.contribution],"#65717A"]
    ax.bar(np.arange(6),values,bottom=bottom,width=.67,color=colors,zorder=3)
    for i in range(5):
        endpoint=values[0] if i==0 else bottom[i]+values[i]
        ax.plot([i+.335,i+1-.335],[endpoint,endpoint],color="#7E878E",lw=.6,zorder=2)
    for i,(value,base) in enumerate(zip(values,bottom)):
        if i in [0,5]:
            y=base+value+(.04 if value>=0 else -.04)
            ax.text(i,y,f"{value:+.3f}",ha="center",va="bottom" if value>=0 else "top",fontsize=6.5)
        else:
            ax.text(i,base+value/2,f"{value:+.3f}",ha="center",va="center",fontsize=6.5,color="white")
    ax.axhline(0,color="#46525B",lw=.8)
    ax.set(xticks=np.arange(6),xticklabels=labels,ylim=(-.26,1.02),yticks=[0,.25,.5,.75,1],
           ylabel="True-minus-rival logit margin")
    ax.tick_params(axis="x",rotation=45,labelsize=6.5)
    ax.set_title("True class 2:3 versus rival 2:4",loc="left",fontweight="bold",pad=7)
    grid(ax)
    fig.text(.18,.03,"Development example: common 5; four observed signals lost.",fontsize=6.3,color="#4C5359")
    rows=[{"term":"clean","ap":"","value":r.margin_before,"margin_before_term":0.,"margin_after_term":r.margin_before}]
    for i,row in enumerate(c.itertuples(),1):
        rows.append({"term":"AP contribution","ap":row.ap,"value":row.contribution,
                     "margin_before_term":bottom[i],"margin_after_term":bottom[i]+row.contribution})
    rows.append({"term":"outage","ap":"","value":r.margin_after,"margin_before_term":0.,"margin_after_term":r.margin_after})
    save(fig,"fig06_margin_case",pd.DataFrame(rows),
         conclusion="Four erased observed signals jointly turn one LR true-versus-rival margin negative; individual erasures have mixed signs.",
         caption="Exact additive LR margin decomposition for a saved development error case (fold 1, training-data row 736; selected C=0.1). Under the common-5 outage, four observed AP signals are removed. The clean logit margin between true class 2:3 and predicted rival 2:4 is +0.056; the four saved contributions sum to −0.123, producing an outage margin of −0.066. Blue contributions increase the margin and orange contributions decrease it. Intermediate bars are an algebraic accumulation in the displayed order, not separately evaluated outages. The example illustrates a mechanism and does not estimate its prevalence.",
         mappings=[{"file":"results/development/case_contributions.csv","filter":"fold == 1 and row == 736 and k == 5","columns":["fold","row","k","ap","rssi_before","contribution"],"transform":"Saved contribution values displayed in saved AP order; cumulative sums determine bar positions."},
                   {"file":"results/development/error_cases.csv","filter":"model == LR and fold == 1 and row == 736 and k == 5","columns":["true_label","rival_label","lost","margin_before","margin_after","margin_change","sum_contributions"],"transform":"None. Assert margin_before + sum(contribution) == margin_after and sum(contribution) == margin_change."}],
         uncertainty="One deterministic saved example; no uncertainty intervals or prevalence claim.")


def main():
    for function in [official_outage,drop_reversal,concentrated_damage,regularization,augmentation,margin_case]:
        function()
    # Check that no source CSV changed while figures were generated.
    for relative,source in MANIFEST["sources"].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==source["sha256"]
    (OUT/"manifest.json").write_text(json.dumps(MANIFEST,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    captions=["# Report figure captions\n"]
    for f in MANIFEST["figures"]:
        captions.extend([f"## {f['stem']}\n",f["caption"]+"\n"])
    (OUT/"captions.md").write_text("\n".join(captions),encoding="utf-8")
    print(f"Saved {len(MANIFEST['figures'])} figures, plotted tables, captions, and manifest to {OUT}")


if __name__=="__main__":
    main()
