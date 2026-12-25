"""Exploratory matched FIGRET mean/tail experiment. Never loads legacy test data.

Results are development evidence, not confirmation. Every arm and failed
calibration is retained. Resume skips complete arms and restarts partial arms
deterministically, preserving the previous partial arm in interrupted/.
"""
from __future__ import annotations

import argparse
import atexit
import copy
import csv
from datetime import datetime,timezone
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from routing_data import load_dataset,sha256
from routing_model import RoutingMLP,GatedRoutingPolicy,normalize_splits,edge_utilizations,fractional_cvar,pair_penalty
from scenario_lp import empirical_cvar,calibrate_mixture

BASE=Path(__file__).resolve().parents[1]


def json_write(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n',encoding='utf-8')


def csv_write(path,records):
    if not records:
        return
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


class Experiment:
    def __init__(self,data,device='cpu'):
        self.data=data
        self.device=torch.device(device)
        self.pc=torch.from_numpy(data.path_commodity).to(self.device)
        self.inc=torch.from_numpy(data.incidence).to(self.device)
        self.cap=torch.from_numpy(data.capacities).to(self.device)
        self.std=torch.from_numpy(data.training_std).to(self.device)
        self.c=len(data.training_std)
        self.tensors={name:{k:torch.from_numpy(v).to(self.device) for k,v in part.items()} for name,part in data.splits.items()}

    def model(self):
        return RoutingMLP(self.tensors['train']['X'].shape[1],len(self.pc)).to(self.device)

    def batch(self,model,part,indices):
        p=self.tensors[part]
        splits=normalize_splits(model(p['X'][indices]),self.pc,self.c)
        edges=edge_utilizations(splits,p['demand'][indices],self.inc,self.pc,self.cap)
        ratios=edges.amax(dim=1)/p['optimum'][indices]
        return splits,edges,ratios

    def evaluate(self,model,part):
        model.eval();outputs=[]
        with torch.no_grad():
            for start in range(0,len(self.tensors[part]['X']),1024):
                _,edges,_=self.batch(model,part,slice(start,start+1024))
                outputs.append(edges.cpu().numpy().astype(np.float64))
        return np.concatenate(outputs)


def describe(edges,opt):
    absolute=edges.max(axis=1);ratios=absolute/opt
    return dict(mean=float(ratios.mean()),cvar90=empirical_cvar(ratios),p99=float(np.percentile(ratios,99)),
                absolute_mean=float(absolute.mean()),absolute_cvar90=empirical_cvar(absolute),
                capacity_requirement_q99=float(np.percentile(absolute,99)))


def train_arm(experiment,out,name,weight,seed,args,initial,teacher=None,fallback_state=None,model_factory=None):
    directory=out/f'{name}_{weight:g}_s{seed}'
    if directory.exists():
        if (directory/'COMPLETE.json').exists():
            model=model_factory() if model_factory else experiment.model()
            model.load_state_dict(torch.load(directory/'selected.pt',weights_only=True,map_location=experiment.device))
            return model,json.loads((directory/'COMPLETE.json').read_text())
        archive=out/'interrupted'/f'{directory.name}_{datetime.now():%Y%m%dT%H%M%S%f}'
        archive.parent.mkdir(exist_ok=True);directory.rename(archive)
    directory.mkdir()
    seed_all(seed)
    model=model_factory() if model_factory else experiment.model();model.load_state_dict(initial)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001)
    generator=torch.Generator().manual_seed(seed)
    teacher_mean=None;teacher_tune=None
    if teacher is not None:
        teacher_mean=float(teacher['train_mean']);teacher_tune=teacher['tune']
    is_constrained=name in {'constrained','capacity','gated_normalized','gated_absolute'}
    absolute_tail=name in {'capacity','gated_absolute'}
    tail_metric='absolute_cvar90' if absolute_tail else 'cvar90'
    if is_constrained or name=='continued_mean':
        # Feasible epoch-zero teacher is an explicit, preserved fallback.
        best_key=teacher_tune['mean'] if name=='continued_mean' else teacher_tune[tail_metric]
        best_state=copy.deepcopy(fallback_state if fallback_state is not None else initial);best_epoch=0
    else:
        best_key=float('inf');best_state=None;best_epoch=None
    dual=1.;curves=[];began=time.perf_counter()
    count=len(experiment.tensors['train']['X'])
    for epoch in range(1,args.epochs+1):
        model.train()
        for batch in torch.randperm(count,generator=generator).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            batch=batch.to(experiment.device)
            splits,edges,ratios=experiment.batch(model,'train',batch)
            if name in {'mean','continued_mean'}:
                loss=ratios.mean()
            elif name=='pair':
                loss=ratios.mean()+weight*pair_penalty(splits,experiment.pc,experiment.c,experiment.std)
            elif name=='cvar':
                loss=ratios.mean()+weight*fractional_cvar(ratios)
            elif is_constrained:
                risk=fractional_cvar(edges.amax(dim=1))/teacher['train_absolute_mean'] if absolute_tail else fractional_cvar(ratios)
                loss=risk+dual*(ratios.mean()/teacher_mean-1)
            else:
                raise ValueError(name)
            if not bool(torch.isfinite(loss)):
                raise ValueError('Nonfinite training objective')
            loss.backward();optimizer.step()
            if hasattr(model,'project_parameters'):
                model.project_parameters()
        train_edges=experiment.evaluate(model,'train');tune_edges=experiment.evaluate(model,'tune')
        tr=describe(train_edges,experiment.data.splits['train']['optimum'])
        va=describe(tune_edges,experiment.data.splits['tune']['optimum'])
        if is_constrained:
            dual=max(0.,dual+weight*(tr['mean']/teacher_mean-1))
        eligible=not is_constrained or va['mean']<=teacher_tune['mean']+1e-7
        key=va['mean'] if name in {'mean','continued_mean'} else va[tail_metric]
        if eligible and key<best_key:
            best_key=key;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        row=dict(epoch=epoch,train_mean=tr['mean'],train_cvar90=tr['cvar90'],tune_mean=va['mean'],
                 tune_cvar90=va['cvar90'],tune_p99=va['p99'],dual=dual,eligible=eligible,
                 elapsed_seconds=time.perf_counter()-began)
        curves.append(row);csv_write(directory/'curves.csv',curves)
        logging.info('%s seed=%s epoch=%s train=%.6f tune=%.6f cvar=%.6f dual=%.3f selected=%s elapsed=%.1fs',
                     name,seed,epoch,tr['mean'],va['mean'],va['cvar90'],dual,best_epoch,row['elapsed_seconds'])
    model.load_state_dict(best_state)
    torch.save(best_state,directory/'selected.pt')
    result=dict(family=name,weight=weight,seed=seed,selected_epoch=best_epoch,
                fallback_to_teacher=bool((is_constrained or name=='continued_mean') and best_epoch==0),
                runtime_seconds=time.perf_counter()-began,
                train_mean=describe(experiment.evaluate(model,'train'),experiment.data.splits['train']['optimum'])['mean'],
                train_absolute_mean=describe(experiment.evaluate(model,'train'),experiment.data.splits['train']['optimum'])['absolute_mean'])
    for part in ['tune','calibration']:
        edges=experiment.evaluate(model,part)
        result[part]=describe(edges,experiment.data.splits[part]['optimum'])
        np.savez_compressed(directory/f'{part}.npz',edge_utilizations=edges,
                            optima=experiment.data.splits[part]['optimum'],source_index=experiment.data.splits[part]['source_index'])
    json_write(directory/'COMPLETE.json',result)
    return model,result


def run(args):
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.resume)
    lock_path=out/'WRITER.lock'
    with lock_path.open('x',encoding='utf-8') as handle:
        handle.write(json.dumps(dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat())))
    def release_lock():
        if lock_path.exists() and json.loads(lock_path.read_text()).get('pid')==os.getpid():
            lock_path.unlink()
    atexit.register(release_lock)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(out/'run.log',mode='a',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    config=vars(args).copy();config.pop('resume');config['output']=str(out)
    config['inferential_status']='exploratory_development_no_test_loaded'
    config['versions']={name:importlib.metadata.version(name) for name in ['torch','numpy','scipy']}
    config['runtime']=dict(python=sys.version,executable=sys.executable,device=args.device,
        gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,cuda=torch.version.cuda)
    config['code_sha256']={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py') if p.name in ['run_development.py','routing_data.py','routing_model.py','scenario_lp.py']}
    saved=out/'config.json'
    if saved.exists():
        if json.loads(saved.read_text())!=config:
            raise ValueError('Resume configuration/code/environment changed; use a new output directory')
    else:
        json_write(saved,config)
    source_dir=out/'source_code';source_dir.mkdir(exist_ok=True)
    for filename,digest in config['code_sha256'].items():
        source=Path(__file__).parent/filename;target=source_dir/filename
        if target.exists() and sha256(target)!=digest:
            raise ValueError('Saved source snapshot differs')
        if not target.exists():
            shutil.copyfile(source,target)
    all_records=[]
    for topology in args.topos:
        data=load_dataset(topology);experiment=Experiment(data,args.device)
        top=out/topology;top.mkdir(exist_ok=True)
        provenance=top/'input_provenance.json'
        if provenance.exists() and json.loads(provenance.read_text())!=json.loads(json.dumps(data.provenance)):
            raise ValueError('Input provenance changed')
        json_write(provenance,data.provenance)
        for seed in args.seeds:
            seed_all(seed);initial=copy.deepcopy(experiment.model().state_dict())
            first_mean,first_teacher=train_arm(experiment,top,'mean',0,seed,args,initial)
            mean_model,teacher=train_arm(experiment,top,'continued_mean',0,seed,args,first_mean.state_dict(),first_teacher)
            endpoints=[('mean',0,first_mean,first_teacher),('continued_mean',0,mean_model,teacher)]
            for family,values in [('pair',[.03,.15]),('cvar',[.5,2.]),('constrained',[10.,100.]),('capacity',[100.])]:
                for weight in values:
                    # Every post-teacher neural arm gets the same extra epoch
                    # budget; the continued mean arm is an explicit control.
                    start=first_mean.state_dict()
                    model,result=train_arm(experiment,top,family,weight,seed,args,start,teacher,mean_model.state_dict())
                    endpoints.append((family,weight,model,result))
            for gate_name,risk_family in [('gated_normalized','cvar'),('gated_absolute','capacity')]:
                key='cvar90' if risk_family=='cvar' else 'absolute_cvar90'
                risk_endpoint=min((item for item in endpoints if item[0]==risk_family),key=lambda item:item[3]['tune'][key])
                def factory(risk=risk_endpoint[2]):
                    return GatedRoutingPolicy(copy.deepcopy(mean_model),copy.deepcopy(risk),experiment.pc,experiment.c,
                        experiment.tensors['train']['X'].shape[1]).to(experiment.device)
                gate_initial=copy.deepcopy(factory().state_dict())
                gate_model,gate_result=train_arm(experiment,top,gate_name,100.,seed,args,gate_initial,teacher,
                    gate_initial,model_factory=factory)
                endpoints.append((gate_name,100.,gate_model,gate_result))
            teacher_edges={part:experiment.evaluate(mean_model,part) for part in ['tune','calibration']}
            for family,weight,model,result in endpoints:
                for part in ['tune','calibration']:
                    all_records.append(dict(topology=topology,seed=seed,family=family,weight=weight,variant='raw',
                        split=part,alpha=1.,**result[part],selected_epoch=result['selected_epoch']))
                if family in {'mean','continued_mean'}:
                    continue
                risk={part:experiment.evaluate(model,part) for part in ['tune','calibration']}
                fit=calibrate_mixture(teacher_edges['calibration'],risk['calibration'],
                    data.splits['calibration']['optimum'].astype(float),relative_mean_budget=0.,
                    tail_mode='absolute' if family in {'capacity','gated_absolute'} else 'normalized')
                json_write(top/f'{family}_{weight:g}_s{seed}'/'mixture_calibration.json',fit)
                if not fit['success']:
                    logging.error('Mixture calibration failed: %s %s %s',topology,family,fit)
                    continue
                alpha=float(fit['alpha'])
                for part in ['tune','calibration']:
                    edges=(1-alpha)*teacher_edges[part]+alpha*risk[part]
                    record=dict(topology=topology,seed=seed,family=family,weight=weight,variant='calibrated_mixture',
                        split=part,alpha=alpha,**describe(edges,data.splits[part]['optimum']),selected_epoch=result['selected_epoch'])
                    all_records.append(record)
                    np.savez_compressed(top/f'{family}_{weight:g}_s{seed}'/f'{part}_mixture.npz',edge_utilizations=edges,
                        optima=data.splits[part]['optimum'],source_index=data.splits[part]['source_index'])
                logging.info('CALIBRATED %s seed=%s %s weight=%s alpha=%.6f mean=%.6f cvar=%.6f',
                             topology,seed,family,weight,alpha,fit['mean'],fit['cvar'])
            csv_write(out/'development_metrics.csv',all_records)
    json_write(out/'COMPLETE.json',dict(time_utc=datetime.now(timezone.utc).isoformat(),records=len(all_records),
        inferential_status='exploratory; original test files never loaded',success_of_scientific_goal=False))
    json_write(out/'artifact_sha256.json',{str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name not in {'artifact_sha256.json','run.log','WRITER.lock'}})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--topos',nargs='+',default=['Facebook_pod_a','Facebook_pod_b'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[21])
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    try:
        run(args)
    except Exception:
        logging.exception('Development run failed')
        raise
