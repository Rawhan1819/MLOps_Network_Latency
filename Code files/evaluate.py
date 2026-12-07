from pathlib import Path
import json, joblib, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
from .preprocessing import build_pipeline
ROOT=Path(__file__).resolve().parents[1]
def evaluate_one(model, df, label, model_name):
    y=df.latency_breach; p=model.predict(df); return {'evaluation':label,'model':model_name,'macro_f1':f1_score(y,p,average='macro'),'macro_precision':precision_score(y,p,average='macro',zero_division=0),'macro_recall':recall_score(y,p,average='macro',zero_division=0),'accuracy':accuracy_score(y,p),'confusion_matrix':json.dumps(confusion_matrix(y,p).tolist())}
def main():
    model=joblib.load(ROOT/'models/best_model.joblib'); train=pd.concat([pd.read_csv(ROOT/'data/splits'/f'{x}_train.csv') for x in ['v1','v2']],ignore_index=True); baseline=build_pipeline('logistic_regression','raw'); baseline.fit(train,train.latency_breach); rows=[]
    for label, files in [('v1_test',['v1_test']),('v2_test',['v2_test']),('pooled_test',['v1_test','v2_test'])]:
        df=pd.concat([pd.read_csv(ROOT/'data/splits'/f'{x}.csv') for x in files],ignore_index=True); rows.extend([evaluate_one(model,df,label,'selected'), evaluate_one(baseline,df,label,'logistic_baseline')])
    out=pd.DataFrame(rows); old=ROOT/'reports/experiment_results.csv'; out.to_csv(old,index=False); return out
if __name__=='__main__': print(main().to_string(index=False))
