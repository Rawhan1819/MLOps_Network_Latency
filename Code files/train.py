from pathlib import Path
import json, os, tempfile
import numpy as np, pandas as pd
import mlflow
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV
from .generate_data import generate_all, FEATURE_COLUMNS
from .validate_data import validate_all
from .feature_engineering import engineer_features, materialize_features
from .preprocessing import build_pipeline

ROOT = Path(__file__).resolve().parents[1]

def split_data(df, version):
    from sklearn.model_selection import train_test_split
    train, temp = train_test_split(df, test_size=.4, random_state=21, stratify=df.latency_breach)
    val, test = train_test_split(temp, test_size=.5, random_state=21, stratify=temp.latency_breach)
    for name, part in [('train',train),('validation',val),('test',test)]:
        (ROOT/'data/splits').mkdir(parents=True, exist_ok=True); part.to_csv(ROOT/'data/splits'/f'{version}_{name}.csv', index=False)
    return train,val,test

def metrics(y, pred):
    return {'macro_f1':f1_score(y,pred,average='macro'), 'macro_precision':precision_score(y,pred,average='macro',zero_division=0), 'macro_recall':recall_score(y,pred,average='macro',zero_division=0), 'accuracy':accuracy_score(y,pred), 'confusion_matrix':confusion_matrix(y,pred).tolist()}

def fit_candidates(train, val, versions):
    mlflow.set_tracking_uri(f"sqlite:///{ROOT/'mlflow.db'}"); mlflow.set_experiment('network-latency-breach')
    rows=[]; candidates=[]
    for model_name in ['logistic_regression','random_forest','hist_gradient_boosting']:
      for combo in ['raw','raw_plus_derived','selected']:
        pipe = build_pipeline(model_name, combo)
        params = None
        if model_name == 'random_forest':
            search = RandomizedSearchCV(pipe, {'model__max_depth':[None,6,10], 'model__min_samples_leaf':[1,2,4]}, n_iter=3, scoring='f1_macro', cv=3, random_state=21, n_jobs=-1)
            search.fit(train, train.latency_breach); pipe=search.best_estimator_; params=search.best_params_
        else: pipe.fit(train, train.latency_breach)
        pred = pipe.predict(val); m=metrics(val.latency_breach,pred)
        with mlflow.start_run(run_name=f'{model_name}_{combo}') as run:
            mlflow.log_params({'algorithm':model_name,'feature_combination':combo,'dataset_versions':'+'.join(versions),'random_state':21, **(params or {})})
            mlflow.log_metrics({k:v for k,v in m.items() if k != 'confusion_matrix'}); mlflow.log_dict({'confusion_matrix':m['confusion_matrix']}, 'confusion_matrix.json')
            artifact = Path(tempfile.gettempdir()) / f'{model_name}_{combo}.joblib'; import joblib; joblib.dump(pipe, artifact); mlflow.log_artifact(str(artifact), 'model')
            row={**{k:v for k,v in m.items() if k != 'confusion_matrix'},'algorithm':model_name,'feature_combination':combo,'dataset_versions':'+'.join(versions),'run_id':run.info.run_id,'params':json.dumps(params or {})}; rows.append(row)
        candidates.append((m['macro_f1'], pipe, row))
    best=max(candidates,key=lambda x:x[0]); return best, pd.DataFrame(rows)

def main():
    v1,v2=generate_all(ROOT); validate_all(ROOT)
    frames={}
    for v,df in [('v1',v1),('v2',v2)]:
        split_data(df,v); materialize_features(df,ROOT,v); frames[v]=[pd.read_csv(ROOT/'data/splits'/f'{v}_{s}.csv') for s in ['train','validation','test']]
    train=pd.concat([frames['v1'][0],frames['v2'][0]],ignore_index=True); val=pd.concat([frames['v1'][1],frames['v2'][1]],ignore_index=True)
    best, results=fit_candidates(train,val,['v1','v2']); score,pipe,row=best
    (ROOT/'reports').mkdir(exist_ok=True); results.to_csv(ROOT/'reports/validation_results.csv',index=False)
    import joblib
    (ROOT/'models').mkdir(exist_ok=True); joblib.dump(pipe,ROOT/'models/best_model.joblib')
    meta={'selected_model':row,'validation_macro_f1':score,'dataset_versions':['v1','v2'],'random_state':21,'feature_columns':FEATURE_COLUMNS,'model_path':'models/best_model.joblib'}
    (ROOT/'models/model_metadata.json').write_text(json.dumps(meta,indent=2,default=str))
    return meta
if __name__=='__main__': print(json.dumps(main(),indent=2,default=str))
