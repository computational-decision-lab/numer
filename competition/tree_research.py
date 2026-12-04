#!/usr/bin/env python3
"""CPU bounded v6 Jupiter tree/linear research. Never opens 2024+ data.

The existing research pipeline is preserved. A process-local factory adapter
supports the Ridge control; all training/scoring goes through run_training.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '1'
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'example-scripts'
DATA = REPO / 'numerai/v6.0/jupiter_cpu'
EXP = REPO / 'numerai/agents/experiments/jupiter_competition_trees_20261104'
sys.path.insert(0, str(REPO / 'numerai'))
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from agents.code.modeling.utils.pipeline import run_training
from agents.code.modeling.utils import numerai_cv

def build_research_model(model_type, model_params, model_config=None, *, feature_cols=None):
    """Reconstruct a study model with the exact documented numeric-only adapter."""
    from agents.code.modeling.utils.model_factory import build_model
    numeric_features = [f for f in feature_cols if f != 'feature_country']
    return build_model(model_type,model_params,model_config,feature_cols=numeric_features)

def install_local_models():
    numerai_cv.build_model = build_research_model

BASE_PARAMS = dict(n_estimators=300,learning_rate=.04,num_leaves=31,max_depth=6,
    min_child_samples=500,colsample_bytree=.5,subsample=1.0,reg_alpha=0.0,
    reg_lambda=1.0,random_state=20261104,n_jobs=3,verbosity=-1,
    deterministic=True,force_col_wise=True)

def config(name,params,model_type='LGBMRegressor',scale=False):
    return dict(
        data=dict(data_version='v6.0',feature_set='medium' if scale else 'small',
            target_col='target_jupiter_60',era_col='era',id_col='id',
            full_data_path=str(DATA/('scale.parquet' if scale else 'scout.parquet')),
            benchmark_data_path=str(DATA/'development_benchmark.parquet'),
            benchmark_model='lgbm_jupiter_60',embargo_eras=13),
        preprocessing=dict(nan_missing_all_twos=False,missing_value=2.0),
        model=dict(type=model_type,params=params,x_groups=['features'],excluded_features=['feature_country']),
        training=dict(max_train_samples=150000 if scale else 100000,
            sample_seed=20261104,cv=dict(enabled=True,embargo=13,min_train_size=100,
            folds=[dict(validation_start=836,validation_end=939),
                   dict(validation_start=940,validation_end=1096)])),
        output=dict(results_name=name,baselines_dir=str(REPO/'numerai/agents/baselines')))

def log(event,**kw):
    payload=dict(event=event,time_utc=pd.Timestamp.now(tz='UTC').isoformat(),**kw)
    with (EXP/'progress.jsonl').open('a') as f: f.write(json.dumps(payload)+'\n')
    print(json.dumps(payload),flush=True)

def prepare():
    for d in ['configs','logs','results','predictions','plots','audit']: (EXP/d).mkdir(parents=True,exist_ok=True)
    for filename in ['scout.parquet','scale.parquet','development_benchmark.parquet']:
        if not (DATA/filename).exists(): raise FileNotFoundError(DATA/filename)
    # Read development dates only; assert a hard boundary before any fit.
    for filename in ['scout.parquet','scale.parquet']:
        d=pd.read_parquet(DATA/filename,columns=['era','date'])
        assert int(d.era.max())==1096 and str(d.date.max())<'2024-01-01'
    return EXP

def run_one(name,params,model_type='LGBMRegressor',scale=False):
    p=EXP/'configs'/f'{name}.json'
    result=EXP/'results'/f'{name}.json'
    params=dict(params)
    if model_type=='LGBMRegressor':
        # A measured deterministic resource change. Preserve every cached run's
        # actual recorded thread count; new fits use the faster1thread setting.
        params['n_jobs']=(json.loads(p.read_text())['model']['params']['n_jobs']
                          if result.exists() and p.exists() else 1)
    c=config(name,params,model_type,scale)

    if result.exists():
        existing=json.loads(result.read_text())
        if not p.exists() or json.loads(p.read_text())!=c:
            raise ValueError(f'Cached run {name} does not match its requested config')
        return existing
    p.write_text(json.dumps(c,indent=2)+'\n')

    log('training_started',name=name,model=model_type,scale=scale,params=params)
    started=time.monotonic()
    pred,result=run_training(p,output_dir_override=EXP)
    r=json.loads(result.read_text())
    log('training_finished',name=name,elapsed_seconds=time.monotonic()-started,
        metrics=r['metrics'],predictions=str(pred))
    return r

def score(result): return result['metrics']['bmc_last_200_eras']['mean']
def rname(result): return Path(result['output']['predictions_file']).stem

def variants(params,updates):
    return [dict(params,**u) for u in updates]

def candidate_round(best,round_number):
    """One-variable perturbations selected after observing the previous round."""
    p=copy.deepcopy(best['model']['params'])
    # Trees are the explicit line of inquiry; Ridge remains an honest control.
    if round_number==2:
        return [('minleaf250' if p['min_child_samples']!=250 else 'minleaf125',dict(p,min_child_samples=250 if p['min_child_samples']!=250 else 125)),
            ('minleaf1000' if p['min_child_samples']!=1000 else 'minleaf1500',dict(p,min_child_samples=1000 if p['min_child_samples']!=1000 else 1500)),
            ('reglambda10',dict(p,reg_lambda=10.0)),
            ('featurefrac075',dict(p,colsample_bytree=.75))]
    if round_number==3:
        return [('lr002',dict(p,learning_rate=.02)),
            ('trees600',dict(p,n_estimators=600)),
            ('regalpha1',dict(p,reg_alpha=1.0)),
            ('featurefrac025',dict(p,colsample_bytree=.25))]
    if round_number==4:
        return [('lr008',dict(p,learning_rate=.08)),
            ('minleaf1500',dict(p,min_child_samples=1500)),
            ('leaves7',dict(p,num_leaves=7)),
            ('reglambda100',dict(p,reg_lambda=100.0))]
    return [('trees150',dict(p,n_estimators=150)),
        ('regalpha5',dict(p,reg_alpha=5.0)),
        ('depth8',dict(p,max_depth=8)),
        ('featurefrac100',dict(p,colsample_bytree=1.0))]

def baseline_and_summary():
    from agents.code.metrics import numerai_metrics as m
    results=[]
    for path in sorted((EXP/'results').glob('*.json')):
        if path.stem=='official_benchmark': continue
        r=json.loads(path.read_text()); results.append(r)
    if not results: return
    best=max(results,key=score)
    oof=pd.read_parquet(EXP/best['output']['predictions_file'])
    b=pd.read_parquet(DATA/'development_benchmark.parquet',columns=['id','era','lgbm_jupiter_60'])
    base=oof.drop(columns=['prediction']).merge(b,on=['id','era'],how='left',validate='one_to_one')
    assert base.lgbm_jupiter_60.notna().all()
    base=base.rename(columns={'lgbm_jupiter_60':'prediction'})
    bp=EXP/'predictions/official_benchmark.parquet';base.to_parquet(bp,index=False)
    summary=m.summarize_prediction_file_with_bmc(bp,['prediction'],'target_jupiter_60','v6.0',
        benchmark_model='lgbm_jupiter_60',benchmark_data_path=str(DATA/'development_benchmark.parquet'),era_col='era',id_col='id')
    base_metrics={key:summary[key].loc['prediction'].to_dict() for key in ['corr','bmc','bmc_last_200_eras']}
    payload={'model':{'type':'official supplied benchmark'},'metrics':base_metrics,
        'output':{'predictions_file':'predictions/official_benchmark.parquet'}}
    (EXP/'results/official_benchmark.json').write_text(json.dumps(payload,indent=2)+'\n')
    from competition.scoring import evaluate_predictions
    rows=[]
    for name,r in [('official_benchmark',payload)]+[(rname(r),r) for r in results]:
        audit_path=EXP/'audit'/f'{name}.json'
        if audit_path.exists():
            audit=json.loads(audit_path.read_text())
        else:
            audit=evaluate_predictions(pd.read_parquet(EXP/r['output']['predictions_file']),b)
            audit_path.write_text(json.dumps(audit,indent=2)+'\n')
        assert abs(audit['bmc_mean']-r['metrics']['bmc']['mean'])<1e-12
        assert abs(audit['bmc_last_200_eras']['mean']-r['metrics']['bmc_last_200_eras']['mean'])<1e-12

        met=r['metrics']; rows.append(dict(name=name,feature_set=r.get('data',{}).get('feature_set',best['data']['feature_set']),oof_rows=audit['coverage']['prediction_rows'],corr_mean=met['corr']['mean'],
            bmc_mean=met['bmc']['mean'],bmc_last_200_mean=met['bmc_last_200_eras']['mean'],
            avg_corr_with_benchmark=met['bmc']['avg_corr_with_benchmark'],
            spearman_with_benchmark=audit['spearman_with_benchmark_mean'],
            corr_sharpe=met['corr']['sharpe'],corr_max_drawdown=audit['corr']['max_drawdown'],
            bmc_sharpe=met['bmc']['sharpe'],predictions=r['output']['predictions_file']))
    pd.DataFrame(rows).to_csv(EXP/'summary.csv',index=False)
    return best,results

def report(state):
    result=baseline_and_summary()
    if result is None:return
    best,results=result
    tree_results=[r for r in results if r['model']['type']=='LGBMRegressor']
    best_tree=max(tree_results,key=score)
    scale_results=[r for r in results if r['data']['feature_set']=='medium']
    scale_best=max(scale_results,key=score) if scale_results else best_tree
    models=list(dict.fromkeys([rname(scale_best), *[rname(r) for r in scale_results]]))
    command=[sys.executable,'-m','agents.code.analysis.show_experiment','benchmark',*models,
        '--base-benchmark-model','lgbm_jupiter_60','--benchmark-data-path',str(DATA/'development_benchmark.parquet'),
        '--benchmark-data-version','v6.0','--target-col','target_jupiter_60','--start-era','836','--dark','--output-dir',str(EXP)]
    proc=subprocess.run(command,cwd=REPO,env=dict(os.environ,PYTHONPATH=str(REPO/'numerai'),MPLBACKEND='Agg'),capture_output=True,text=True)
    (EXP/'logs/plot.log').write_text(proc.stdout+'\n'+proc.stderr)
    if proc.returncode: raise RuntimeError('Standard plot failed: '+proc.stderr[-2000:])
    # A separate scout plot keeps its1024/date benchmark support identical.
    scout_results=[r for r in results if r['data']['feature_set']=='small']
    scout_best=max(scout_results,key=score)
    scout_command=[sys.executable,'-m','agents.code.analysis.show_experiment','benchmark',rname(scout_best),'r1_ridge',
        '--base-benchmark-model','lgbm_jupiter_60','--benchmark-data-path',str(DATA/'development_benchmark.parquet'),
        '--benchmark-data-version','v6.0','--target-col','target_jupiter_60','--start-era','836','--dark','--output-dir',str(EXP)]
    scout_plot=subprocess.run(scout_command,cwd=REPO,env=dict(os.environ,PYTHONPATH=str(REPO/'numerai'),MPLBACKEND='Agg'),capture_output=True,text=True)
    (EXP/'logs/scout_plot.log').write_text(scout_plot.stdout+'\n'+scout_plot.stderr)
    if scout_plot.returncode:raise RuntimeError('Scout plot failed: '+scout_plot.stderr[-2000:])
    expected_plots=[Path(line.split('Saved plot to ',1)[1].strip()) for out in [proc.stdout,scout_plot.stdout] for line in out.splitlines() if line.startswith('Saved plot to ')]
    rows=pd.read_csv(EXP/'summary.csv')
    table_frame=rows.drop(columns=['predictions'])
    table=' | '.join(table_frame.columns)+'\n'+' | '.join(['---']*len(table_frame.columns))+'\n'
    table+='\n'.join(' | '.join(f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v) for v in row) for row in table_frame.itertuples(index=False,name=None))
    plot_paths=expected_plots
    plots='\n'.join(f'![Development cumulative CORR and BMC](plots/{p.name})' for p in plot_paths)
    parameter_text=json.dumps(scale_best['model']['params'],indent=2)
    report=f'''# Jupiter CPU tree and linear controls — 2026-11-04

## Abstract
v6 releases November6; the current tournament still scores Ender60. This is future Jupiter research rather than a current-round winning claim. Executed {len(results)} reproducible control/tree variants against the supplied v6 `lgbm_jupiter_60` benchmark. Best development BMC-last-200: `{rname(best)}` ({score(best):.6f}); scale control: `{rname(scale_best)}` ({score(scale_best):.6f}). These development metrics support candidate selection; they establish no live tournament rank or profit guarantee.

## Hypothesis and motivation
Regularized boosted trees should recover tabular nonlinear signal efficiently; Ridge measures whether nonlinear complexity adds useful contribution. Selection prioritizes BMC in the last 200 development eras, with overall BMC, CORR, benchmark correlation and drawdown as diagnostics. The current official Jupiter benchmark replaces the repository's legacy v5 Ender default because data generation, target and available benchmark differ.

## Method
v6.0 `target_jupiter_60`. Scout: 100 numeric small features, 100,000 rows per training fold cap. Scale: 350 numeric medium features, 150,000 rows per fold cap. Stable target-independent common row/date sampling was supplied by the parallel neural researcher. All fits use the existing `run_training(config_path, output_dir_override=EXP)` pipeline, explicit chronological folds, features only, seed20261104 and at most3 CPU threads. A recorded paired benchmark (`thread_benchmark.json`) found1thread~3times faster under contention with bit-identical predictions; remaining fits therefore use1thread. Actual settings are recorded per config. LightGBM fits run sequentially. Country strings are explicitly excluded in original feature order; LightGBM retains numeric feature values without neural ordinal rescaling, including continuous restored Signals features. Ridge uses train-fitted median imputation and standardization followed by sklearn Ridge(alpha1000); registration is a process-local adapter in `competition/tree_research.py`, leaving shared pipeline sources unchanged.

Fold1 validates eras836–939 (2019–2020), training era≤822; fold2 validates eras940–1096 (2021–2023), training era≤926. The absolute13-week embargo is enforced before subsampling. Both input datasets are asserted to end before2024. No2024+ targets, predictions or holdout scores were opened. No upload, stake or compute purchase occurred. Validation sample rows differ between scout/scale; final ensemble comparison must intersect IDs or rerun the scout winner on scale support.

## Experiments run
All executed configs, models, prediction files and complete metrics are retained under `configs/`, `predictions/` and `results/`. JSON result names map one-to-one to config and prediction stems. Per-fit parameters, timestamps and wall times are recorded in `progress.jsonl`; `{len(results)}` model variants produced OOF predictions.

{json.dumps(state.get('rounds',[]),indent=2)}

## Results
{table}

Strict100% key/era coverage, ordinary Spearman similarity, per-fold summaries and drawdown including the initial zero are saved in`audit/`. Pipeline CORR/BMC means agree with this independent scorer to1e-12. The table's `avg_corr_with_benchmark` is the pipeline's Numerai-transformed correlation, while` spearman_with_benchmark` is ordinary Spearman. Official benchmark BMC against itself is numerically zero by construction; its CORR row provides the supplied model's performance on the actual evaluation support. BMC is a proxy contribution against this one supplied benchmark, not live MMC against the Meta Model.

## Standard plot
The scale and scout panels are separate so each benchmark uses the exact same row support as its plotted candidates.

{plots}

Generated with:
```bash
{' '.join(command)}
{' '.join(scout_command)}
```

## Decisions and stopping rationale
{state.get('stopping_reason','Research in progress.')}

The best scale control parameters are:
```json
{parameter_text}
```

## Findings and limitations
Report scores use2019–2023 development data. Parameter selection reuses those eras, so development selection bias remains. Heavy downsampling, small/medium feature restriction and CPU-bound tree counts limit the claim; this is a bounded scout plus confirmation, not a full-data optimum. Early stopping uses no validation labels. Tree/linear and neural candidates require common-ID scoring before any ensemble decision. Stronger supplied benchmark CORR may coexist with positive experimental BMC; these measure different objectives.

## Next experiments
1. Compare selected tree with neural OOF predictions on identical development IDs using the audited scorer; test a small preregistered blend grid.
2. Fix ensemble and neutralization settings before opening the locked2024+ holdout once.
3. If authorized compute becomes available, confirm winner at full feature/data scale with unchanged temporal isolation and multiple seeds.

## Reproduction
```bash
cd example-scripts
python ../competition/tree_research.py run
python ../competition/tree_research.py one --config numerai/agents/experiments/jupiter_competition_trees_20261104/configs/{rname(scale_best)}.json
python ../competition/tree_research.py report
```

## Artifacts
- Best overall OOF: `{EXP/best['output']['predictions_file']}`
- Best tree OOF: `{EXP/best_tree['output']['predictions_file']}`
- Scale control OOF: `{EXP/scale_best['output']['predictions_file']}`
- Machine-readable metrics: `summary.csv`
- Seed:20261104 (sampling and model).
'''
    (EXP/'experiment.md').write_text(report)
    state.update(best_overall=rname(best),best_tree=rname(best_tree),best_scale=rname(scale_best),
        best_overall_predictions=str(EXP/best['output']['predictions_file']),
        best_scale_predictions=str(EXP/scale_best['output']['predictions_file']))
    (EXP/'state.json').write_text(json.dumps(state,indent=2)+'\n')
    numeric_features=[f for f in json.loads((DATA.parent/'features.json').read_text())['feature_sets'][scale_best['data']['feature_set']] if f!='feature_country']
    selected=dict(selected_run=rname(scale_best),config_path=str(EXP/'configs'/(rname(scale_best)+'.json')),
        feature_set=scale_best['data']['feature_set'],numeric_feature_order=numeric_features,
        model_type=scale_best['model']['type'],model_params=scale_best['model']['params'],
        max_train_samples=scale_best['training']['data_sampling']['max_train_samples'],
        sample_seed=20261104,target_col='target_jupiter_60',embargo=13,
        development_predictions=str(EXP/scale_best['output']['predictions_file']),
        local_factory='competition.tree_research.build_research_model',
        source_data=str(DATA/'scale.parquet'),holdout_used=False)
    (EXP/'frozen_selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    log('report_ready',state=state)


def run_all():
    state={'rounds':[],'plateau_threshold':.0001}
    first=[('ridge',{'alpha':1000.0},'RidgeControl'),('base',BASE_PARAMS,'LGBMRegressor'),
        ('leaves15',dict(BASE_PARAMS,num_leaves=15),'LGBMRegressor'),
        ('leaves63',dict(BASE_PARAMS,num_leaves=63),'LGBMRegressor'),
        ('minleaf1000',dict(BASE_PARAMS,min_child_samples=1000),'LGBMRegressor')]
    rr=[run_one('r1_'+name,params,model) for name,params,model in first]
    best=max([r for r in rr if r['model']['type']=='LGBMRegressor'],key=score)
    state['rounds'].append(dict(round=1,names=[rname(r) for r in rr],best=rname(best),best_bmc=score(best)))
    no_improvement=0
    for rn in range(2,6):
        previous=score(best)
        rr=[run_one(f'r{rn}_{suffix}',p) for suffix,p in candidate_round(best,rn)]
        candidate=max([best]+rr,key=score)
        meaningful=score(candidate)>previous+.0001
        if score(candidate)>score(best): best=candidate
        no_improvement=0 if meaningful else no_improvement+1
        state['rounds'].append(dict(round=rn,names=[rname(r) for r in rr],best=rname(best),
            best_bmc=score(best),meaningful_improvement=meaningful,no_improvement_rounds=no_improvement))
        (EXP/'state.json').write_text(json.dumps(state,indent=2)+'\n')
        log('round_finished',**state['rounds'][-1])
        if no_improvement>=2: break
    state['stopping_reason']=('Two consecutive rounds failed to improve development BMC-last-200 by≥0.0001; one scale confirmation follows.' if no_improvement>=2 else
        'The bounded five-round CPU search ended before the two-round plateau criterion; this is a compute-limited candidate, not a demonstrated optimum.')
    p=dict(best['model']['params']);p['n_estimators']=max(600,p['n_estimators']);p['learning_rate']=min(.03,p['learning_rate'])
    run_one('scale_winner',p,scale=True)
    run_one('scale_ridge',{'alpha':1000.0},'RidgeControl',scale=True)
    report(state)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','one','report']);parser.add_argument('--config',type=Path)
    args=parser.parse_args();prepare();install_local_models()
    if args.action=='run':run_all()
    elif args.action=='one':
        if not args.config:parser.error('--config required')
        run_training(args.config,output_dir_override=EXP)
    else:
        state=json.loads((EXP/'state.json').read_text()) if (EXP/'state.json').exists() else {}
        report(state)
if __name__=='__main__':main()
