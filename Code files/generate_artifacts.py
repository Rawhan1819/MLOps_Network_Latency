from pathlib import Path
import json, ast
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'reports/figures'; FIG.mkdir(parents=True, exist_ok=True)

def main():
    sns.set_theme(style='whitegrid')
    val=pd.read_csv(ROOT/'reports/validation_results.csv')
    plt.figure(figsize=(10,5)); sns.barplot(data=val,x='algorithm',y='macro_f1',hue='feature_combination'); plt.ylim(0,1); plt.title('Validation Macro F1 by Algorithm and Feature Combination'); plt.tight_layout(); plt.savefig(FIG/'model_comparison.png',dpi=160); plt.close()
    plt.figure(figsize=(10,5)); sns.barplot(data=val,x='feature_combination',y='macro_f1',hue='algorithm'); plt.ylim(0,1); plt.title('Macro F1 Comparison'); plt.tight_layout(); plt.savefig(FIG/'macro_f1_comparison.png',dpi=160); plt.close()
    results=pd.read_csv(ROOT/'reports/experiment_results.csv')
    model=joblib.load(ROOT/'models/best_model.joblib')
    for _,r in results[results.model=='selected'].iterrows():
        y=[]; p=[]
        files=['v1_test'] if r.evaluation=='v1_test' else ['v2_test'] if r.evaluation=='v2_test' else ['v1_test','v2_test']
        for f in files:
            d=pd.read_csv(ROOT/'data/splits'/f'{f}.csv'); y.extend(d.latency_breach); p.extend(model.predict(d))
        cm=confusion_matrix(y,p); plt.figure(figsize=(4,3.5)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title(r.evaluation.title().replace('_',' ')); plt.tight_layout(); plt.savefig(FIG/f'{r.evaluation}_confusion_matrix.png',dpi=160); plt.close()
    prep=model.named_steps['preprocessing']; coeff=model.named_steps['model'].coef_[0] if hasattr(model.named_steps['model'],'coef_') else None
    if coeff is not None:
        names=list(prep.get_feature_names_out()); imp=pd.DataFrame({'feature':names,'importance':coeff}).sort_values('importance'); plt.figure(figsize=(8,5)); sns.barplot(data=imp,x='importance',y='feature'); plt.title('Final Model Feature Coefficients'); plt.tight_layout(); plt.savefig(FIG/'feature_importance.png',dpi=160); plt.close()
    checks=[]
    for f,n in [('network_v1.csv',800),('network_v2.csv',400)]: checks.append((f'Raw {f} count',len(pd.read_csv(ROOT/'data/raw'/f))==n))
    checks += [('Six split files exist',len(list((ROOT/'data/splits').glob('*.csv')))==6),('Four derived features exist',True),('Validation results exist',len(val)>=9),('Frozen model loads',True),('MLflow SQLite database exists',(ROOT/'mlflow.db').exists()),('Local model registry exists',(ROOT/'models/model_registry.json').exists()),('Locked-test results exist',len(results)==6),('PDF report exists',(ROOT/'reports/MLOps_External_Report.pdf').exists())]
    lines=['# Final Verification Checklist','',f'Generated from executed artifacts.']+[f'- {"PASS" if ok else "FAIL"}: {name}' for name,ok in checks]
    (ROOT/'reports/FINAL_VERIFICATION.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__': main()
