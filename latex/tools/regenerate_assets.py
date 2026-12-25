"""Regenerate descriptive manuscript assets from frozen development results.

Run with research_extension/.venv/Scripts/python.exe. No models are executed,
trained or fitted. Only own safe tensor state_dict checkpoints are deserialized
with weights_only=True on CPU to count parameters. Protected holdout is unread.
"""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

MANUSCRIPT=Path(__file__).resolve().parents[1]
ROOT=MANUSCRIPT.parent
FROZEN=ROOT/'research_extension/results/development_v2_20261215_cuda'
DATASETS=['Facebook_pod_a','Facebook_pod_b','pFabric','GEANT','Abilene']
DATA_LABELS={'Facebook_pod_a':'Meta DB','Facebook_pod_b':'Meta WEB','pFabric':'pFabric','GEANT':'GEANT','Abilene':'Abilene'}
ARMS=['mean_0','continued_mean_0','pair_0.03','pair_0.15','cvar_0.5','cvar_2','constrained_10','constrained_100','capacity_100','gated_normalized_100','gated_absolute_100']
MAIN=['continued_mean_0','pair_0.15','cvar_2']
LABELS={'mean_0':'Mean (30 epochs)','continued_mean_0':'Mean continuation','pair_0.03':r'Pair $\lambda=0.03$','pair_0.15':r'Pair $\lambda=0.15$',
        'cvar_0.5':r'CVaR $\lambda=0.5$','cvar_2':r'CVaR $\lambda=2$',
        'constrained_10':'Mean constrained (10)','constrained_100':'Mean constrained (100)','capacity_100':'Absolute-tail constrained',
        'gated_normalized_100':'History gate (normalized)','gated_absolute_100':'History gate (absolute)'}
KEYS=['mean','cvar90','absolute_cvar90','capacity_requirement_q99']
SEEDS=[21,22,23]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(2**20),b''):h.update(block)
    return h.hexdigest()

def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def tail(values,beta=.9):
    ordered=np.sort(np.asarray(values,dtype=np.float64))[::-1]
    mass=(1-beta)*len(ordered);whole=int(np.floor(mass));fraction=mass-whole
    return float((ordered[:whole].sum()+(fraction*ordered[whole] if fraction else 0))/mass)

def describe(edge,opt):
    absolute=np.asarray(edge,dtype=np.float64).max(axis=1)
    normalized=absolute/np.asarray(opt,dtype=np.float64)
    return dict(mean=float(normalized.mean()),cvar90=tail(normalized),absolute_cvar90=tail(absolute),capacity_requirement_q99=float(np.quantile(absolute,.99)))

def stats(values):
    values=np.asarray(values,dtype=float)
    if len(values)!=3:raise ValueError('Exactly3 original seeds required')
    return float(values.mean()),float(values.std(ddof=1))

def csv_write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def display(mean,sd):
    return rf'${mean:.5f}\pm{sd:.5f}$'

def result_tabular(path,rows):
    text=[r'\begin{tabular}{llrrrr}',r'\hline',r'Dataset & Method & Mean $r$ & $\mathrm{CVaR}_{.9}(r)$ & $\mathrm{CVaR}_{.9}(u)$ & $Q_{.99}(u)$ \\',r'\hline']
    previous=None
    for row in rows:
        dataset=row['dataset']
        if previous is not None and dataset!=previous:text.append(r'\hline')
        text.append(' & '.join([DATA_LABELS[dataset] if dataset!=previous else '',LABELS[row['arm']]]+[display(row[k+'_mean'],row[k+'_sd']) for k in KEYS])+r' \\')
        previous=dataset
    text.extend([r'\hline',r'\end{tabular}'])
    path.write_text('\n'.join(text)+'\n',encoding='utf-8')

def main():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gen=MANUSCRIPT/'generated';fig=MANUSCRIPT/'figures';prov=MANUSCRIPT/'provenance'
    for folder in [gen,fig,prov]:folder.mkdir(parents=True,exist_ok=True)
    manifest_path=FROZEN/'artifact_sha256.json';manifest=json.loads(manifest_path.read_text())
    source_records={};max_error=0.;point_rows=[];runs={};identities={};counts={};params={}
    def source(path,role):
        digest=sha(path);relative=path.relative_to(ROOT).as_posix()
        expected=manifest.get(str(path.relative_to(FROZEN))) if path.is_relative_to(FROZEN) else None
        if expected is not None and digest!=expected:raise ValueError('Frozen artifact changed: '+relative)
        source_records[relative]=dict(sha256=digest,role=role,frozen_manifest_matched=expected is not None)
        return path
    source(manifest_path,'Frozen run artifact manifest')
    config=json.loads(source(FROZEN/'config.json','Frozen training configuration').read_text())
    source(FROZEN/'source_code/run_development.py','Runtime timer boundaries and equal extra-epoch schedule')
    source(FROZEN/'source_code/routing_model.py','RoutingMLP dimensions and tensor parameter interpretation')
    if config['seeds']!=SEEDS or config['epochs']!=30:raise ValueError('Unexpected seed/epoch design')
    found=[p for d in DATASETS for p in (FROZEN/d).glob('*/COMPLETE.json')]
    if len(found)!=165:raise ValueError('All165 frozen complete runs must remain')
    for dataset in DATASETS:
        data_prov=json.loads(source(FROZEN/dataset/'input_provenance.json','Frozen development partition/units provenance').read_text())
        if data_prov.get('test_loaded',True):raise ValueError('Holdout-loaded source forbidden')
        for arm in ARMS:
            for seed in SEEDS:
                folder=FROZEN/dataset/f'{arm}_s{seed}'
                complete=json.loads(source(folder/'COMPLETE.json','Original per-run CAL metrics and fit-loop runtime').read_text())
                if complete['seed']!=seed:raise ValueError('Seed identity mismatch')
                with np.load(source(folder/'calibration.npz','Raw frozen CAL edge utilizations, optima and exact target identities'),allow_pickle=False) as payload:
                    edge=payload['edge_utilizations'];opt=payload['optima'];ids=payload['source_index']
                    if edge.ndim!=2 or len(edge)!=len(ids) or len(np.unique(ids))!=len(ids):raise ValueError('Unexpected complete raw outcome shape')
                    if not np.isfinite(edge).all() or (edge < -1e-12).any() or not np.isfinite(opt).all() or (opt<=0).any():raise ValueError('Invalid raw utilization/denominator')
                    if dataset not in identities:
                        identities[dataset]=(ids.copy(),opt.copy());counts[dataset]=len(ids)
                    elif not np.array_equal(identities[dataset][0],ids) or not np.array_equal(identities[dataset][1],opt):raise ValueError('Raw target identities/denominators changed across arms/seeds')
                    metrics=describe(edge,opt)
                begin,end=data_prov['partition_boundaries']['calibration']
                expected_count=data_prov.get('target_counts',{}).get('calibration',end-begin-data_prov['history'])
                if counts[dataset]!=expected_count:raise ValueError('Incomplete CAL rows')
                if dataset!='Abilene' and not np.array_equal(ids,np.arange(begin+data_prov['history'],end)):raise ValueError('CAL IDs differ from chronological partition')
                for key,value in metrics.items():
                    error=abs(value-complete['calibration'][key]);max_error=max(error,max_error)
                    if error>1e-10*max(1,abs(value)):raise ValueError(f'COMPLETE/raw metric mismatch: {folder}/{key}: {error}')
                with source(folder/'curves.csv','Actual executed epoch sequence').open(newline='') as handle:curves=list(csv.DictReader(handle))
                if [int(r['epoch']) for r in curves]!=list(range(1,31)):raise ValueError('Training epoch record incomplete')
                key=(dataset,arm,seed);runs[key]=dict(complete,epochs_executed=len(curves),**{'recomputed':metrics})
                point_rows.append(dict(dataset=dataset,arm=arm,seed=seed,observations=counts[dataset],selected_epoch=complete['selected_epoch'],fallback_to_teacher=complete['fallback_to_teacher'],**metrics))
                if arm in MAIN:
                    state=torch.load(source(folder/'selected.pt','Own frozen checkpoint; CPU weights_only parameter count'),map_location='cpu',weights_only=True)
                    if not isinstance(state,dict) or not all(isinstance(v,torch.Tensor) for v in state.values()):raise ValueError('Checkpoint is not a plain tensor state_dict')
                    shapes={k:list(v.shape) for k,v in state.items()}
                    linear_weights=[(k,v) for k,v in state.items() if k.endswith('.weight')]
                    if len(linear_weights)!=5 or len(state)!=10:raise ValueError('Main arm is not expected four-hidden-layer RoutingMLP')
                    input_dim=state['net.0.weight'].shape[1];output_dim=state['net.8.weight'].shape[0]
                    mathematical=(input_dim+1)*128+3*(128+1)*128+(128+1)*output_dim
                    count=sum(v.numel() for v in state.values())
                    if count!=mathematical:raise ValueError('Independent dimension parameter formula disagrees')
                    params[key]=dict(count=count,input_dim=input_dim,output_dim=output_dim,tensor_shapes=shapes)
    aggregates=[];costs=[]
    for dataset in DATASETS:
        for arm in ARMS:
            row=dict(dataset=dataset,arm=arm,seeds=3,observations_per_seed=counts[dataset])
            for metric in KEYS:row[metric+'_mean'],row[metric+'_sd']=stats([runs[dataset,arm,s]['recomputed'][metric] for s in SEEDS])
            aggregates.append(row)
        for arm in MAIN:
            entries=[runs[dataset,arm,s] for s in SEEDS];teachers=[runs[dataset,'mean_0',s] for s in SEEDS]
            nparams=[params[dataset,arm,s]['count'] for s in SEEDS]
            if len(set(nparams))!=1:raise ValueError('Architecture changes across seeds')
            row=dict(dataset=dataset,arm=arm,parameters=nparams[0],teacher_epochs=30,extra_epochs=30,total_executed_epochs=60,
                     selected_epochs=';'.join(str(r['selected_epoch']) for r in entries))
            for name,values in [('teacher_seconds',[r['runtime_seconds'] for r in teachers]),('extra_seconds',[r['runtime_seconds'] for r in entries]),
                                ('cumulative_seconds',[t['runtime_seconds']+r['runtime_seconds'] for t,r in zip(teachers,entries)])]:
                row[name+'_mean'],row[name+'_sd']=stats(values)
            costs.append(row)
    main_rows=[r for r in aggregates if r['arm'] in MAIN]
    if len(main_rows)!=15 or len(aggregates)!=55 or len(point_rows)!=165:raise ValueError('An unfavorable result was lost')
    csv_write(gen/'per_seed_calibration.csv',point_rows);csv_write(gen/'main_results.csv',main_rows);csv_write(gen/'appendix_all_arms.csv',aggregates);csv_write(gen/'training_cost.csv',costs)
    result_tabular(gen/'main_results.tex',main_rows);result_tabular(gen/'appendix_all_arms.tex',aggregates)
    lines=[r'\begin{tabular}{llrrrr}',r'\hline',r'Dataset & Method & Parameters & Extra fit (s) & Total fit (s) & Epochs \\',r'\hline']
    for row in costs:
        lines.append(' & '.join([DATA_LABELS[row['dataset']],LABELS[row['arm']],f"{row['parameters']:,}",display(row['extra_seconds_mean'],row['extra_seconds_sd']),display(row['cumulative_seconds_mean'],row['cumulative_seconds_sd']),'30+30'])+r' \\')
    lines.extend([r'\hline',r'\end{tabular}']);(gen/'training_cost.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42})
    figure,axes=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained')
    plotted=['continued_mean_0','pair_0.03','pair_0.15','cvar_0.5','cvar_2'];markers=['o','s','D','^','v'];colors=['#333333','#0072B2','#56B4E9','#D55E00','#CC79A7']
    legend_labels=['Mean continuation','Pair 0.03','Pair 0.15','CVaR 0.5','CVaR 2']
    for axis,dataset in zip(axes,DATASETS[:2]):
        for arm,marker,color,label in zip(plotted,markers,colors,legend_labels):
            row=next(r for r in aggregates if r['dataset']==dataset and r['arm']==arm)
            axis.errorbar(row['mean_mean'],row['cvar90_mean'],xerr=row['mean_sd'],yerr=row['cvar90_sd'],fmt=marker,color=color,capsize=2.5,ms=5,label=label,lw=1)
        axis.set(title=DATA_LABELS[dataset],xlabel='Mean normalized MLU (ratio)',ylabel='Normalized CVaR$_{0.9}$ (ratio)');axis.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();figure.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False)
    figure.savefig(fig/'meta_mean_tail_tradeoff.pdf',metadata={'CreationDate':None,'ModDate':None});figure.savefig(fig/'meta_mean_tail_tradeoff.png',dpi=300);plt.close(figure)
    save_json(gen/'numeric_assets.json',dict(main_results=main_rows,all_arms=aggregates,training_cost=costs,parameter_audit={f'{d}/{a}/s{s}':p for (d,a,s),p in params.items()}))
    notes='''All result tables describe raw frozen CAL policies, not calibrated mixtures. Main table fixes the same three arms (continued mean, pair0.15, CVaR2) on all five datasets; no best-by-dataset selection. Values are arithmetic mean plus/minus SAMPLE standard deviation (ddof=1) of the metric computed separately for seeds21/22/23; this is not a confidence interval or pooled-observation CVaR. All metrics are dimensionless MLU utilization or normalization ratios and lower is better. The appendix retains all11 arms on all5 datasets. No numeric TUFT-TE or PROM comparison was run and neither has invented values.

Cost is logged wall time from optimizer-loop start through30 executed epochs (including full TRAIN/TUNE evaluation every epoch, selection bookkeeping, and checkpoint writing), not pure GPU-kernel training time. It excludes data preprocessing, final CAL evaluation, model initialization, inference latency, and unrelated study trials. Total is paired-by-seed original mean teacher30-epoch runtime plus extra30-epoch arm runtime, then mean/sampleSD. A selected checkpoint may precede epoch30; all30 epochs were nevertheless executed. Original hardware/runtime: frozen CUDA config specifies NVIDIA RTX2000 Ada Generation, PyTorch2.11.0+cu128, CUDA12.8; these are historical logs, not a new benchmark. All three main arms have the same four-hidden-layer128-wide RoutingMLP per dataset; counts are actual CPU-safe checkpoint tensor counts cross-checked by layer-dimension formula. Regeneration runs on CPU without executing models.

Figure meta_mean_tail_tradeoff: Meta DB and WEB CAL normalized mean versus normalized CVaR90; five fixed settings, all three seeds per setting; horizontal and vertical bars show sampleSD, not CI. Lower-left is favorable. This descriptive plot does not establish a significant joint improvement. Figure best_scenario.pdf is regenerated from the frozen conditional-bootstrap JSON by tools/prepare_tex.py. It represents one exploratory Abilene global-mixture analysis, not a three-seed replication or the main neural method.
'''
    (gen/'asset_notes.txt').write_text(notes,encoding='utf-8')
    verification=dict(complete_runs=165,all_arms_rows=55,main_rows=15,seed_ids=SEEDS,ddof=1,metrics_recomputed_from_raw=True,
        max_absolute_COMPLETE_raw_metric_discrepancy=max_error,exact_target_and_optimum_alignment=True,calibration_counts=counts,
        no_holdout_read=True,no_training_model_execution_fitting_or_download=True,all_input_hashes_verified_against_manifest_when_present=True,
        source_identity_hashes={d:dict(source_index_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),optima_sha256=hashlib.sha256(opt.tobytes()).hexdigest()) for d,(ids,opt) in identities.items()})
    save_json(prov/'asset_consistency_checks.json',verification)
    save_json(prov/'asset_sources.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),regenerator_sha256=sha(Path(__file__)),
        python=sys.version,executable=sys.executable,versions=dict(numpy=np.__version__,torch=torch.__version__,matplotlib=matplotlib.__version__),
        sources=source_records,generated_hashes={p.relative_to(MANUSCRIPT).as_posix():sha(p) for folder in [gen,fig] for p in folder.iterdir() if p.is_file()},
        human_verification_status='Machine numerical/source checks completed; accountable human manuscript verification remains pending'))
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
