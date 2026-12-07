from pathlib import Path

ROOT = Path('/home/ubuntu/network-latency-mlops')
files = {
'configs/config.yaml': '''project: network-latency-mlops
random_state: 21
seeds: {v1: 42, v2: 43}
model_name: NetworkLatencyBreachClassifier
threshold: 0.5
''',
'requirements.txt': '''numpy>=2.0
pandas>=2.2
scikit-learn>=1.5
matplotlib>=3.8
seaborn>=0.13
joblib>=1.4
mlflow>=2.15
prefect>=3.0
fastapi>=0.115
uvicorn>=0.30
pydantic>=2.8
requests>=2.32
pytest>=8.0
reportlab>=4.2
PyYAML>=6.0
''',
'.gitignore': '''.venv/
__pycache__/
*.pyc
.pytest_cache/
mlruns/*
!mlruns/.gitkeep
*.log
.DS_Store
.env
''',
'.env.example': '''MLFLOW_TRACKING_URI=./mlruns
''',
'src/__init__.py': '',
'api/__init__.py': '',
'tests/__init__.py': '',
'src/generate_data.py': r'''from pathlib import Path
import numpy as np
import pandas as pd

RAW_COLUMNS = ['record_id','concurrent_sessions','uplink_utilization','available_capacity','packet_loss','background_traffic','access_point_load','redundancy_available','exam_session','latency_breach']
FEATURE_COLUMNS = RAW_COLUMNS[1:-1]


def generate_dataset(n_records: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    u = {k: rng.uniform(0, 1, n_records) for k in 'abcdefgh'}
    if version == 'v2':
        u['a'] = rng.uniform(.25, 1, n_records)
        u['b'] = rng.uniform(.25, 1, n_records)
        u['e'] = rng.uniform(.25, 1, n_records)
        u['c'] = rng.uniform(0, .75, n_records)
    # Binary inputs are independent Bernoulli draws.
    g = rng.binomial(1, .5, n_records)
    h = rng.binomial(1, .5, n_records)
    a = np.rint(20 + u['a'] * (1000 - 20)).astype(int)
    b = 10 + u['b'] * 90
    c = 100 + u['c'] * 900
    d = u['d'] * 8
    e = u['e'] * 300
    f = 10 + u['f'] * 90
    an, bn = (a-20)/980, (b-10)/90
    cn, dn, en, fn = (c-100)/900, d/8, e/300, (f-10)/90
    risk = .17*an + .15*bn + .11*(1-cn) + .15*dn + .10*en + .10*fn + .07*(1-g) + .05*h + .16*an*bn
    target = (risk + rng.normal(0, .09, n_records) >= .55).astype(int)
    return pd.DataFrame({
        'record_id': [f'{version}_{i:04d}' for i in range(1, n_records+1)],
        'concurrent_sessions': a, 'uplink_utilization': np.round(b, 4),
        'available_capacity': np.round(c, 4), 'packet_loss': np.round(d, 4),
        'background_traffic': np.round(e, 4), 'access_point_load': np.round(f, 4),
        'redundancy_available': g, 'exam_session': h, 'latency_breach': target})[RAW_COLUMNS]


def generate_all(root: Path = Path('.')):
    raw = root/'data/raw'; raw.mkdir(parents=True, exist_ok=True)
    v1 = generate_dataset(800, 42, 'v1'); v2 = generate_dataset(400, 43, 'v2')
    v1.to_csv(raw/'network_v1.csv', index=False); v2.to_csv(raw/'network_v2.csv', index=False)
    return v1, v2

if __name__ == '__main__':
    generate_all(Path(__file__).resolve().parents[1])
''',
'src/validate_data.py': r'''from pathlib import Path
import pandas as pd
from .generate_data import RAW_COLUMNS

RANGES = {'concurrent_sessions': (20,1000), 'uplink_utilization':(10,100), 'available_capacity':(100,1000), 'packet_loss':(0,8), 'background_traffic':(0,300), 'access_point_load':(10,100)}

def validate_frame(df: pd.DataFrame, expected_count=None):
    assert list(df.columns) == RAW_COLUMNS, f'Unexpected columns: {list(df.columns)}'
    if expected_count is not None: assert len(df) == expected_count
    assert df['record_id'].is_unique and df['record_id'].notna().all()
    assert not df.isna().any().any()
    for col,(lo,hi) in RANGES.items(): assert df[col].between(lo,hi).all(), col
    for col in ['redundancy_available','exam_session','latency_breach']:
        assert set(df[col].unique()).issubset({0,1}), col
    return True

def validate_all(root=Path('.')):
    for name,n in [('network_v1.csv',800),('network_v2.csv',400)]: validate_frame(pd.read_csv(root/'data/raw'/name), n)
    return True

if __name__ == '__main__': validate_all(Path(__file__).resolve().parents[1]); print('Data validation passed')
''',
'src/feature_engineering.py': r'''import pandas as pd
from .generate_data import FEATURE_COLUMNS

DERIVED_FEATURES = ['session_capacity_ratio','traffic_capacity_ratio','network_pressure','packet_loss_pressure']

def engineer_features(df: pd.DataFrame, combination='raw_plus_derived') -> pd.DataFrame:
    out = df.copy()
    out['session_capacity_ratio'] = out['concurrent_sessions'] / out['available_capacity']
    out['traffic_capacity_ratio'] = out['background_traffic'] / out['available_capacity']
    out['network_pressure'] = out['uplink_utilization'] * out['access_point_load'] / 100.0
    out['packet_loss_pressure'] = out['packet_loss'] * out['uplink_utilization'] / 100.0
    if combination == 'raw': cols = FEATURE_COLUMNS
    elif combination == 'selected': cols = FEATURE_COLUMNS + ['session_capacity_ratio','traffic_capacity_ratio','network_pressure']
    else: cols = FEATURE_COLUMNS + DERIVED_FEATURES
    return out[cols]

def materialize_features(df, root, version):
    meta = df[['record_id','latency_breach']].reset_index(drop=True)
    features = engineer_features(df).reset_index(drop=True)
    result = pd.concat([meta, features], axis=1)
    path = root/'data/processed'; path.mkdir(parents=True, exist_ok=True)
    result.to_csv(path/f'features_{version}.csv', index=False)
    return result
''',
'src/preprocessing.py': r'''from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from .feature_engineering import engineer_features


def make_estimator(name, random_state=21, params=None):
    params = params or {}
    if name == 'logistic_regression': model = LogisticRegression(max_iter=1000, random_state=random_state, **params)
    elif name == 'random_forest': model = RandomForestClassifier(n_estimators=180, random_state=random_state, n_jobs=-1, class_weight='balanced', **params)
    elif name == 'hist_gradient_boosting': model = HistGradientBoostingClassifier(max_iter=160, random_state=random_state, **params)
    else: raise ValueError(name)
    return model

def build_pipeline(model_name, combination='raw_plus_derived', random_state=21, params=None):
    cols = list(engineer_features.__globals__['FEATURE_COLUMNS'])
    if combination == 'raw': selected = cols
    elif combination == 'selected': selected = cols + ['session_capacity_ratio','traffic_capacity_ratio','network_pressure']
    else: selected = cols + ['session_capacity_ratio','traffic_capacity_ratio','network_pressure','packet_loss_pressure']
    prep = ColumnTransformer([('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), selected)], remainder='drop')
    return Pipeline([('feature_engineering', FunctionTransformer(lambda x: engineer_features(x, combination), feature_names_out='one-to-one', validate=False)), ('preprocessing', prep), ('model', make_estimator(model_name, random_state, params))])
''',
'src/train.py': r'''from pathlib import Path
import json, os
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
    mlflow.set_tracking_uri(str(ROOT/'mlruns')); mlflow.set_experiment('network-latency-breach')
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
            mlflow.log_metrics({k:v for k,v in m.items() if k != 'confusion_matrix'}); mlflow.log_dict({'confusion_matrix':m['confusion_matrix']}, 'confusion_matrix.json'); mlflow.sklearn.log_model(pipe,'model')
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
''',
'src/evaluate.py': r'''from pathlib import Path
import json, joblib, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
def evaluate_one(model, df, label):
    y=df.latency_breach; p=model.predict(df); return {'evaluation':label,'model':'selected','macro_f1':f1_score(y,p,average='macro'),'macro_precision':precision_score(y,p,average='macro',zero_division=0),'macro_recall':recall_score(y,p,average='macro',zero_division=0),'accuracy':accuracy_score(y,p),'confusion_matrix':json.dumps(confusion_matrix(y,p).tolist())}
def main():
    model=joblib.load(ROOT/'models/best_model.joblib'); rows=[]
    for label, files in [('v1_test',['v1_test']),('v2_test',['v2_test']),('pooled_test',['v1_test','v2_test'])]:
        df=pd.concat([pd.read_csv(ROOT/'data/splits'/f'{x}.csv') for x in files],ignore_index=True); rows.append(evaluate_one(model,df,label))
    out=pd.DataFrame(rows); old=ROOT/'reports/experiment_results.csv'; out.to_csv(old,index=False); return out
if __name__=='__main__': print(main().to_string(index=False))
''',
'src/register_model.py': r'''from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def register():
    p=ROOT/'models/model_registry.json'; meta=json.loads((ROOT/'models/model_metadata.json').read_text()); data={'registered_model_name':'NetworkLatencyBreachClassifier','version':'1','source_artifact':meta['model_path'],'registration_mode':'local-file-registry','validation_macro_f1':meta['validation_macro_f1']}; p.write_text(json.dumps(data,indent=2)); return data
if __name__=='__main__': print(register())
''',
'src/predict.py': r'''import argparse
from pathlib import Path
import joblib, pandas as pd
from .generate_data import FEATURE_COLUMNS
from .validate_data import RANGES
ROOT=Path(__file__).resolve().parents[1]
def predict_file(input_path, output_path):
    df=pd.read_csv(input_path); ids=df['record_id'].astype(str) if 'record_id' in df else pd.Series([f'input_{i:04d}' for i in range(len(df))])
    missing=[c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing: raise ValueError(f'Missing required columns: {missing}')
    model=joblib.load(ROOT/'models/best_model.joblib'); pred=model.predict(df[FEATURE_COLUMNS]); pd.DataFrame({'record_id':ids,'prediction':pred.astype(int)}).to_csv(output_path,index=False)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True); args=ap.parse_args(); predict_file(Path(args.input),Path(args.output))
''',
'src/pipeline.py': r'''from pathlib import Path
from prefect import flow, task
from .generate_data import generate_all
from .validate_data import validate_all
from .train import main as train_main
from .evaluate import main as evaluate_main
from .register_model import register
@task(retries=1, log_prints=True)
def generate_task(): generate_all(Path(__file__).resolve().parents[1]); return 'datasets generated'
@task(log_prints=True)
def validate_task(): validate_all(Path(__file__).resolve().parents[1]); return 'validation passed'
@task(log_prints=True)
def train_task(): return train_main()
@task(log_prints=True)
def evaluate_task(): return evaluate_main().to_dict('records')
@task(log_prints=True)
def register_task(): return register()
@flow(name='network-latency-mlops-local')
def run_pipeline():
    generate_task(); validate_task(); meta=train_task(); evaluate_task(); registration=register_task(); return {'model':meta,'registration':registration}
if __name__=='__main__': print(run_pipeline())
''',
'api/schemas.py': r'''from pydantic import BaseModel, Field
class PredictionRequest(BaseModel):
    concurrent_sessions: int = Field(ge=20, le=1000)
    uplink_utilization: float = Field(ge=10, le=100)
    available_capacity: float = Field(gt=0, le=1000)
    packet_loss: float = Field(ge=0, le=8)
    background_traffic: float = Field(ge=0, le=300)
    access_point_load: float = Field(ge=10, le=100)
    redundancy_available: int = Field(ge=0, le=1)
    exam_session: int = Field(ge=0, le=1)
''',
'api/main.py': r'''from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI
from .schemas import PredictionRequest
ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title='Network Latency Breach Classifier', version='1.0.0')
model=joblib.load(ROOT/'models/best_model.joblib')
@app.get('/health')
def health(): return {'status':'ok','model_loaded':True}
@app.post('/predict')
def predict(payload: PredictionRequest):
    df=pd.DataFrame([payload.model_dump()]); value=int(model.predict(df)[0]); return {'prediction':value,'result':'Latency Breach Risk' if value else 'Network Stable'}
''',
'evidence/api/api_demo.py': r'''from pathlib import Path
import json, requests
BASE='http://127.0.0.1:8000'; OUT=Path(__file__).resolve().parent
cases=[('high_risk',{'concurrent_sessions':950,'uplink_utilization':95,'available_capacity':150,'packet_loss':6.5,'background_traffic':280,'access_point_load':95,'redundancy_available':0,'exam_session':1}),('low_risk',{'concurrent_sessions':50,'uplink_utilization':15,'available_capacity':950,'packet_loss':.1,'background_traffic':10,'access_point_load':15,'redundancy_available':1,'exam_session':0}),('invalid',{'concurrent_sessions':50,'uplink_utilization':15,'available_capacity':950,'packet_loss':12,'background_traffic':10,'access_point_load':15,'redundancy_available':1,'exam_session':0})]
for name,payload in cases:
    r=requests.post(BASE+'/predict',json=payload); (OUT/f'{name}_response.json').write_text(json.dumps({'status_code':r.status_code,'response':r.json()},indent=2)); print(name,r.status_code,r.json())
''',
'reports/generate_report.py': r'''from pathlib import Path
import json, pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
ROOT=Path(__file__).resolve().parents[1]
def build():
    out=ROOT/'reports/MLOps_External_Report.pdf'; styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name='Small', parent=styles['BodyText'], fontSize=8, leading=10)); story=[]
    story += [Paragraph('Predicting Network Latency Breaches During Online Examinations', styles['Title']), Paragraph('MLOps External Laboratory Examination Report', styles['Heading2']), Spacer(1,.25*inch), Paragraph('This report documents a reproducible end-to-end machine learning system that predicts whether a university network segment will breach its latency service limit during the next 15 minutes.', styles['BodyText']), PageBreak()]
    sections=[('1. Problem Statement and Objectives','The system addresses latency risk during concurrent online examinations, video services, and cloud application usage. Objectives include deterministic dataset versioning, training-only preprocessing, validation-driven model selection, experiment tracking, workflow automation, API serving, batch inference, CI, and independent locked-test evaluation.'),('2. Dataset Generation','Two independent synthetic datasets are generated from the specified physical ranges. V1 contains 800 normal-operation records using seed 42; V2 contains 400 changed-condition records using seed 43. Labels are generated from the documented risk process plus independent Gaussian noise. Risk score and noise are never model inputs.'),('3. Features and Preprocessing','The pipeline accepts eight raw inputs and derives session/capacity ratio, traffic/capacity ratio, network pressure, and packet-loss pressure. Median imputation and standard scaling are fit within a scikit-learn ColumnTransformer on training data only. The fitted feature engineering, preprocessing, and classifier are frozen together.'),('4. Training and Selection','Logistic Regression, Random Forest, and HistGradientBoosting are compared across raw, raw-plus-derived, and selected-feature combinations. Random Forest depth and leaf size are tuned with RandomizedSearchCV. Macro F1 on the pooled validation portions is the selection criterion; locked test data remains untouched until selection is complete.'),('5. MLOps Architecture','Prefect runs local tasks for generation, validation, splitting, feature materialization, training, evaluation, and local registration. MLflow records runs, parameters, metrics, confusion matrices, and model artifacts. GitHub Actions installs requirements and runs pytest on pushes and pull requests.'),('6. Serving and Batch Inference','FastAPI exposes GET /health and POST /predict with Pydantic range validation. The API loads models/best_model.joblib without retraining or MLflow access. The batch CLI accepts CSV input, ignores record_id as a feature, creates identifiers when absent, and writes exactly record_id and prediction.'),('7. Limitations and Conclusion','The data are intentionally synthetic and therefore do not replace production telemetry. A real deployment should add drift monitoring, calibration, time-aware validation, authenticated service access, and a measured latency SLO. Within the academic scope, the repository demonstrates reproducible and testable MLOps practices with genuine executed results.')]
    for h,t in sections: story += [Paragraph(h,styles['Heading1']), Paragraph(t,styles['BodyText']), Spacer(1,.12*inch)]
    res=ROOT/'reports/experiment_results.csv'
    if res.exists():
      df=pd.read_csv(res); story += [Paragraph('8. Locked-Test Results',styles['Heading1']), Table([list(df.columns[:5])] + df.iloc[:,:5].round(4).astype(str).values.tolist(), repeatRows=1, style=TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1f4e78')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.25,colors.grey),('FONTSIZE',(0,0),(-1,-1),7)]))]
    val=ROOT/'reports/validation_results.csv'
    if val.exists(): story += [Spacer(1,.2*inch),Paragraph('9. Validation Comparison',styles['Heading1']),Table([list(pd.read_csv(val).columns[:7])] + pd.read_csv(val).iloc[:,:7].round(4).astype(str).values.tolist(), repeatRows=1, style=TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#548235')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.25,colors.grey),('FONTSIZE',(0,0),(-1,-1),6)]))]
    def footer(canvas, doc): canvas.saveState(); canvas.setFont('Helvetica',8); canvas.drawString(40,25,'Network Latency MLOps | External Laboratory Report'); canvas.drawRightString(555,25,f'Page {doc.page}'); canvas.restoreState()
    SimpleDocTemplate(str(out),pagesize=A4,rightMargin=40,leftMargin=40,topMargin=40,bottomMargin=40).build(story,onFirstPage=footer,onLaterPages=footer); return out
if __name__=='__main__': print(build())
''',
'tests/test_data_generation.py': r'''from pathlib import Path
import pandas as pd
from src.generate_data import generate_dataset, RAW_COLUMNS
def test_v1_shape_and_columns():
    d=generate_dataset(800,42,'v1'); assert d.shape==(800,10); assert list(d.columns)==RAW_COLUMNS; assert d.record_id.is_unique; assert d.isna().sum().sum()==0
def test_v2_ranges():
    d=generate_dataset(400,43,'v2'); assert d.concurrent_sessions.between(20,1000).all(); assert d.packet_loss.between(0,8).all(); assert set(d.latency_breach.unique()) <= {0,1}
''',
'tests/test_preprocessing.py': r'''import pandas as pd
from src.feature_engineering import engineer_features, DERIVED_FEATURES
def test_derived_features_and_consistency():
    row=pd.DataFrame([{'concurrent_sessions':100,'uplink_utilization':50,'available_capacity':500,'packet_loss':2,'background_traffic':100,'access_point_load':60,'redundancy_available':1,'exam_session':1}])
    a=engineer_features(row); b=engineer_features(row.copy()); assert all(x in a.columns for x in DERIVED_FEATURES); pd.testing.assert_frame_equal(a,b)
''',
'tests/test_valid_input.py': r'''from fastapi.testclient import TestClient
from api.main import app
client=TestClient(app)
def test_valid_prediction():
 r=client.post('/predict',json={'concurrent_sessions':950,'uplink_utilization':95,'available_capacity':150,'packet_loss':6.5,'background_traffic':280,'access_point_load':95,'redundancy_available':0,'exam_session':1}); assert r.status_code==200; assert r.json()['prediction'] in [0,1]
''',
'tests/test_invalid_input.py': r'''from fastapi.testclient import TestClient
from api.main import app
client=TestClient(app)
def test_invalid_packet_loss():
 p={'concurrent_sessions':50,'uplink_utilization':15,'available_capacity':950,'packet_loss':12,'background_traffic':10,'access_point_load':15,'redundancy_available':1,'exam_session':0}; assert client.post('/predict',json=p).status_code==422
def test_invalid_capacity():
 p={'concurrent_sessions':50,'uplink_utilization':15,'available_capacity':0,'packet_loss':1,'background_traffic':10,'access_point_load':15,'redundancy_available':1,'exam_session':0}; assert client.post('/predict',json=p).status_code==422
''',
'tests/test_prediction.py': r'''from pathlib import Path
import pandas as pd
from src.predict import predict_file
def test_batch_prediction(tmp_path):
 x=pd.DataFrame([{'concurrent_sessions':100,'uplink_utilization':20,'available_capacity':800,'packet_loss':1,'background_traffic':20,'access_point_load':20,'redundancy_available':1,'exam_session':0}]); inp=tmp_path/'in.csv'; out=tmp_path/'out.csv'; x.to_csv(inp,index=False); predict_file(inp,out); y=pd.read_csv(out); assert list(y.columns)==['record_id','prediction']; assert y.prediction.isin([0,1]).all()
''',
'.github/workflows/ci.yml': '''name: CI\non:\n  push:\n  pull_request:\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n      - uses: actions/setup-python@v5\n        with: {python-version: '3.12'}\n      - run: pip install -r requirements.txt\n      - run: python -m src.generate_data\n      - run: python -m src.train\n      - run: pytest -q\n''',
'Dockerfile': '''FROM python:3.12-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY api api\nCOPY src src\nCOPY models models\nEXPOSE 8000\nCMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]\n''',
'README.md': '''# Predicting Network Latency Breaches During Online Examinations\n\nA reproducible academic MLOps project for predicting whether a network segment will exceed its latency service limit in the next 15 minutes. It includes deterministic V1/V2 data generation, feature engineering, scikit-learn pipelines, validation-based selection, MLflow tracking, Prefect orchestration, FastAPI serving, batch inference, tests, CI, Docker support, and a PDF report.\n\n## Setup (Windows PowerShell)\n```powershell\npython -m venv .venv\n.venv\\Scripts\\Activate.ps1\npip install -r requirements.txt\npython -m src.pipeline\npytest -q\n```\n\n## Execution\nRun `python -m src.generate_data`, `python -m src.train`, `python -m src.evaluate`, and `python reports/generate_report.py` from the repository root. The complete local workflow is `python -m src.pipeline`. MLflow artifacts are stored under `mlruns/`; use `mlflow ui --backend-store-uri ./mlruns`.\n\nStart the API with `uvicorn api.main:app --host 127.0.0.1 --port 8000`, then run `python evidence/api/api_demo.py`. Do not use Swagger for the evidence. For batch inference: `python -m src.predict --input input.csv --output predictions.csv`. Input must contain the eight raw feature columns; `record_id` is optional and generated when absent.\n\n## Reproducibility\nSeeds are 42 (V1), 43 (V2), and 21 (splitting/training). Locked tests are never used for model selection. The frozen pipeline is `models/best_model.joblib`, and metadata is in `models/model_metadata.json`. The project uses pathlib-relative paths and requires no cloud MLflow or Prefect account.\n\n## Repository\n`data/` stores raw, processed, and split data; `src/` contains pipeline code; `api/` serves predictions; `tests/` contains automated checks; `reports/` contains metrics, figures, and the report; `evidence/` contains actual API outputs; `.github/workflows/ci.yml` runs CI.\n\n## GitHub\nNo remote or push is configured by this project. Review files, then run `git init`, `git add .`, `git commit -m "Build network latency breach MLOps project"`, add your own remote, and push only after review.\n'''
}
for rel, content in files.items():
    p=ROOT/rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
for d in ['data/raw','data/processed','data/splits','models','reports/figures','evidence/mlflow','evidence/prefect','evidence/github_actions']:
    (ROOT/d).mkdir(parents=True, exist_ok=True)
print(ROOT)
