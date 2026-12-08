"""Generate synthetic telemetry in SQLite, train/evaluate candidate models and publish a version."""
import argparse, hashlib, json, os, sqlite3, time, uuid
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['cpu_pct','memory_pct','disk_pct','latency_ms','error_rate_pct','packet_loss_pct']
ART = Path(os.getenv('ARTIFACT_DIR', ROOT/'artifacts'))
DB = ROOT/'data'/'telemetry.db'

def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    stress = rng.beta(2, 4, n)
    X = np.column_stack([np.clip(20+65*stress+rng.normal(0,12,n),0,100),
        np.clip(35+60*stress+rng.normal(0,10,n),0,100),
        np.clip(40+45*stress+rng.normal(0,14,n),0,100),
        np.clip(20+240*stress**2+rng.normal(0,20,n),0,1000),
        np.clip(0.2+9*stress**3+rng.normal(0,.7,n),0,100),
        np.clip(.1+5*stress**3+rng.normal(0,.35,n),0,100)])
    score = -5 + .035*X[:,0]+.018*X[:,1]+.02*X[:,2]+.009*X[:,3]+.16*X[:,4]+.25*X[:,5]
    p = 1/(1+np.exp(-score))
    y = rng.binomial(1,p)
    DB.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB) as c:
        c.execute('CREATE TABLE IF NOT EXISTS telemetry (sample_id INTEGER PRIMARY KEY, cpu_pct REAL, memory_pct REAL, disk_pct REAL, latency_ms REAL, error_rate_pct REAL, packet_loss_pct REAL, incident INTEGER)')
        c.execute('DELETE FROM telemetry')
        c.executemany('INSERT INTO telemetry VALUES (?,?,?,?,?,?,?,?)', [(int(i),*map(float,row),int(label)) for i,row,label in zip(t,X,y)])
        rows = c.execute('SELECT '+','.join(FEATURES)+',incident FROM telemetry ORDER BY sample_id').fetchall()
    return np.array(rows)[:,:-1], np.array(rows)[:,-1].astype(int)

def evaluate(model,X,y,threshold=.5):
    p=model.predict_proba(X)[:,1]; pred=p>=threshold
    return dict(roc_auc=float(roc_auc_score(y,p)), pr_auc=float(average_precision_score(y,p)),
        precision=float(precision_score(y,pred,zero_division=0)), recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)), confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())

def train(track=False):
    X,y=generate(); a=int(len(X)*.6); b=int(len(X)*.8)
    candidates={'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),
      'random_forest':RandomForestClassifier(n_estimators=100,max_depth=7,random_state=42,n_jobs=2),
      'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=100,max_depth=4,random_state=42)}
    scores={}
    for name,m in candidates.items():
        m.fit(X[:a],y[:a]); scores[name]=evaluate(m,X[a:b],y[a:b])
    winner=max(scores,key=lambda k:scores[k]['pr_auc']); model=candidates[winner]
    # Tune threshold on validation only, evaluate untouched test once.
    v=model.predict_proba(X[a:b])[:,1]
    threshold=float(max(np.arange(.15,.81,.05),key=lambda z:f1_score(y[a:b],v>=z,zero_division=0)))
    metrics=evaluate(model,X[b:],y[b:],threshold)
    version=time.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:6]
    report={'version':version,'algorithm':winner,'features':FEATURES,'threshold':threshold,'metrics':metrics,'validation_candidates':scores,
      'train_rows':a,'validation_rows':b-a,'test_rows':len(X)-b,'synthetic':True,'baseline_mean':X[:a].mean(axis=0).tolist(),
      'baseline_std':X[:a].std(axis=0).tolist(),'data_sha256':hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()}
    if metrics['roc_auc']<.60: raise RuntimeError('Quality gate failed; current version unchanged.')
    ART.mkdir(parents=True,exist_ok=True); dest=ART/version; dest.mkdir()
    joblib.dump(model,dest/'model.joblib')
    report['model_sha256']=hashlib.sha256((dest/'model.joblib').read_bytes()).hexdigest()
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    if track:
        import mlflow
        mlflow.set_experiment('AVITECHNO-incident-risk')
        with mlflow.start_run():
            mlflow.log_params({'algorithm':winner,'threshold':threshold,'version':version})
            mlflow.log_metrics({k:v for k,v in metrics.items() if isinstance(v,float)})
            mlflow.log_artifact(str(dest/'report.json'))
            mlflow.log_artifact(str(dest/'model.joblib'))
    tmp=ART/('current-'+version+'.tmp'); tmp.write_text(version); tmp.replace(ART/'current.txt')
    print(json.dumps(report,indent=2)); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mlflow',action='store_true'); args=p.parse_args(); train(args.mlflow)
