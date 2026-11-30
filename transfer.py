"""Cross-site transfer of a heart-disease classifier (UCI Heart Disease, 4 sites).
Leave-one-site-out validation: train on three sites, test on the fourth. Public, de-identified data."""
import os, io, zipfile, urllib.request, numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
import statsmodels.api as sm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
URL="https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
FILES={"Cleveland":"processed.cleveland.data","Hungarian":"processed.hungarian.data","Switzerland":"processed.switzerland.data","VA Long Beach":"processed.va.data"}
if not os.path.exists("processed.cleveland.data"):
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())).extractall(".")
cols=["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]
dfs=[]
for site,f in FILES.items():
    d=pd.read_csv(f,header=None,names=cols,na_values="?"); d["site"]=site; dfs.append(d)
df=pd.concat(dfs,ignore_index=True); df["y"]=(df.num>0).astype(int)
# predictors available in all sites with limited missingness; ca/thal/slope are mostly missing outside Cleveland
feats=["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak"]
df["cp_asympt"]=(df.cp==4).astype(int)
feats=["age","sex","cp_asympt","trestbps","chol","fbs","restecg","thalach","exang","oldpeak"]
# cholesterol == 0 is a placeholder for missing in the raw files
df.loc[df.chol==0,"chol"]=np.nan
print("Rows per site, % disease, % missing per predictor (all sites):")
print(df.groupby("site").agg(n=("y","size"),pct_disease=("y",lambda s:round(100*s.mean(),1))).to_string())
print((df.groupby("site")[feats].apply(lambda g:g.isna().mean()*100).round(0)).T.to_string())
rows=[]; fig,ax=plt.subplots(1,2,figsize=(10,4.5))
for site in FILES:
    tr=df[df.site!=site]; te=df[df.site==site]
    # drop predictors entirely missing in the test site
    use=[f for f in feats if te[f].notna().any() and tr[f].notna().any()]
    mdl=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=1000))
    mdl.fit(tr[use],tr.y); p=mdl.predict_proba(te[use])[:,1]
    auc=roc_auc_score(te.y,p)
    # bootstrap CI
    rng=np.random.default_rng(0); b=[]
    for _ in range(1000):
        i=rng.integers(0,len(te),len(te))
        if te.y.values[i].min()!=te.y.values[i].max(): b.append(roc_auc_score(te.y.values[i],p[i]))
    lo,hi=np.percentile(b,[2.5,97.5])
    lp=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
    m=sm.GLM(te.y,sm.add_constant(lp),family=sm.families.Binomial()).fit()   # calibration intercept & slope
    slope=m.params.iloc[1]; 
    m0=sm.GLM(te.y,np.ones(len(te)),offset=lp,family=sm.families.Binomial()).fit(); citl=m0.params.iloc[0]
    rows.append(dict(test_site=site,n=len(te),prevalence=round(te.y.mean(),2),AUC=round(auc,3),AUC_lo=round(lo,3),AUC_hi=round(hi,3),cal_slope=round(slope,2),cal_in_the_large=round(citl,2),brier=round(brier_score_loss(te.y,p),3),brier_after_intercept_update=round(brier_score_loss(te.y,1/(1+np.exp(-(lp+citl)))),3),predictors_used=len(use)))
    ax[0].errorbar(auc,len(rows)-1,xerr=[[auc-lo],[hi-auc]],fmt="o")
    q=pd.DataFrame({"p":p,"y":te.y.values}); q["bin"]=pd.qcut(q.p,5,duplicates="drop"); g=q.groupby("bin",observed=True).mean()
    ax[1].plot(g.p,g.y,"o-",label=site)
res=pd.DataFrame(rows); print(res.to_string(index=False)); res.to_csv("leave_one_site_out_results.csv",index=False)
ax[0].set_yticks(range(len(res))); ax[0].set_yticklabels(res.test_site); ax[0].set_xlabel("AUC on held-out site (95% bootstrap CI)"); ax[0].set_title("Leave-one-site-out discrimination")
ax[1].plot([0,1],[0,1],"k--"); ax[1].set_xlabel("Mean predicted probability"); ax[1].set_ylabel("Observed proportion with disease"); ax[1].legend(fontsize=7); ax[1].set_title("Calibration on held-out sites (quintiles)")
fig.tight_layout(); fig.savefig("transfer_results.png",dpi=150)
