"""Immutable FIGRET-format data reader for isolated extension experiments.

No original project modules are imported and no source data are changed. The
test partition is not loaded unless explicitly requested by a later protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]


@dataclass
class RoutingData:
    name: str
    incidence: np.ndarray
    path_commodity: np.ndarray
    capacities: np.ndarray
    n_nodes: int
    splits: dict
    training_std: np.ndarray
    input_scale: np.ndarray
    provenance: dict


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def _traffic(paths, nodes):
    demands, optima = [], []
    mask = ~np.eye(nodes,dtype=bool).ravel()
    for path in paths:
        raw = np.loadtxt(path,ndmin=2)
        if raw.shape[1] != nodes*nodes:
            raise ValueError(f'Unexpected demand dimensions: {path}, {raw.shape}')
        optimum = np.loadtxt(path.with_suffix('.opt'),ndmin=1)
        if len(optimum) != len(raw):
            raise ValueError(f'Input and optimum lengths differ: {path}')
        demands.append(raw[:,mask])
        optima.append(optimum)
    demand = np.concatenate(demands)
    optimum = np.concatenate(optima)
    if not np.isfinite(demand).all() or (demand<0).any() or not np.isfinite(optimum).all() or (optimum<=0).any():
        raise ValueError('Finite nonnegative demands and positive optima required')
    return demand,optimum


def _windows(demand,optimum,scale,history):
    if len(demand)<=history:
        raise ValueError('Partition too short to form histories')
    transformed = np.log1p(demand/scale)
    # sliding_window_view appends the history axis; restore [time,history,pair].
    windows = np.lib.stride_tricks.sliding_window_view(transformed,history,axis=0)[:-1].transpose(0,2,1)
    return dict(X=np.ascontiguousarray(windows.reshape(len(windows),-1),dtype=np.float32),
                demand=np.ascontiguousarray(demand[history:],dtype=np.float32),
                optimum=np.ascontiguousarray(optimum[history:],dtype=np.float32),
                source_index=np.arange(history,len(demand),dtype=np.int64))


def load_dataset(name,data_root=None,history=12,load_test=False):
    if name=='Abilene' and data_root is None:
        if load_test:
            raise ValueError('Abilene holdout is sealed; an independent frozen protocol/reader is required')
        return load_abilene_development(history)
    directory = Path(data_root or PROJECT/'figret-main/Data')/name
    topology = directory/f'{name}.json'
    graph = json.loads(topology.read_text())
    nodes = sorted(int(n['id']) for n in graph['nodes'])
    if nodes != list(range(len(nodes))):
        raise ValueError('FIGRET format requires contiguous integer node ids')
    links = sorted(graph.get('links',graph.get('edges',[])),key=lambda e:(int(e['source']),int(e['target'])))
    if not graph.get('directed',False):
        raise ValueError('Explicit directed capacities required')
    edge_index = {(int(e['source']),int(e['target'])):k for k,e in enumerate(links)}
    capacity = np.asarray([float(e['capacity']) for e in links],dtype=np.float64)
    if not np.isfinite(capacity).all() or (capacity<=0).any():
        raise ValueError('Positive capacities required')
    tunnel_file = directory/'tunnels.txt'
    tunnels = {}
    for line in tunnel_file.read_text().splitlines():
        if not line.strip():
            continue
        pair,paths=line.split(':',1)
        tunnels[tuple(map(int,pair.split()))] = [list(map(int,p.split('-'))) for p in paths.split(',')]
    path_rows,commodity = [],[]
    pairs=[(s,t) for s in nodes for t in nodes if s!=t]
    for c,pair in enumerate(pairs):
        for path in tunnels[pair]:
            if (path[0],path[-1])!=pair or len(set(path))!=len(path):
                raise ValueError('Invalid candidate path')
            row=np.zeros(len(links))
            for edge in zip(path[:-1],path[1:]):
                row[edge_index[edge]]=1
            path_rows.append(row); commodity.append(c)
    train_files=sorted((directory/'train').glob('*.hist'))
    if not train_files:
        raise ValueError(f'No training demand files in {directory}')
    raw,opt=_traffic(train_files,len(nodes))
    # Exactly the historical 85% train prefix; remaining 15% split into tuning
    # and separate empirical mean-budget calibration halves, in time order.
    n_train=int(round(len(raw)*.85)); n_tune=(len(raw)-n_train)//2
    ranges={'train':(0,n_train),'tune':(n_train,n_train+n_tune),'calibration':(n_train+n_tune,len(raw))}
    scale=np.maximum(raw[:n_train].mean(axis=0),max(float(raw[:n_train].mean())*1e-4,1e-12))
    # Keep physical load ratios numerically moderate while preserving MLU.
    unit=float(np.median(capacity)); capacity=capacity/unit; raw=raw/unit; scale=scale/unit
    output={}
    for split,(start,end) in ranges.items():
        output[split]=_windows(raw[start:end],opt[start:end],scale,history)
        output[split]['source_index']+=start
    files=[topology,tunnel_file,*train_files,*[p.with_suffix('.opt') for p in train_files]]
    if load_test:
        test_files=sorted((directory/'test').glob('*.hist'))
        test,opt_test=_traffic(test_files,len(nodes))
        output['test']=_windows(test/unit,opt_test,scale,history)
        files.extend([*test_files,*[p.with_suffix('.opt') for p in test_files]])
    provenance=dict(dataset=name,history=history,topology_nodes=len(nodes),topology_edges=len(links),
                    paths=len(path_rows),raw_train_snapshots=len(raw),partition_boundaries=ranges,
                    scaling='log1p(demand / training-prefix commodity mean); demands/capacities scaled together',
                    capacity_numeric_unit=unit,test_loaded=load_test,
                    hashes={str(p.relative_to(PROJECT)):sha256(p) for p in files})
    return RoutingData(name,np.stack(path_rows).astype(np.float32),np.array(commodity,dtype=np.int64),
                       capacity.astype(np.float32),len(nodes),output,raw[:n_train].std(axis=0).astype(np.float32),
                       scale.astype(np.float32),provenance)


def load_abilene_development(history=12):
    if history!=12:
        raise ValueError('Abilene prepared history targets are fixed at12 in this version')
    source=PROJECT/'research_extension/data/prepared/Abilene/development.npz'
    labels=PROJECT/'research_extension/data/derived/Abilene/optima_development.npz'
    if not labels.exists():
        raise FileNotFoundError('Abilene development optima must finish and verify before loading')
    with np.load(source,allow_pickle=False) as file:
        raw=file['demands'].astype(np.float64);capacity=file['capacities'].astype(np.float64)
        incidence=file['incidence'].astype(np.float32);pc=file['path_commodity'].astype(np.int64)
        source_ids=file['source_index'].copy();timestamps=file['timestamps'].copy()
        targets={part:file[key].copy() for part,key in [('train','train_target_index'),('tune','tune_target_index'),('calibration','calibration_target_index')]}
        n_nodes=len(file['node_names'])
    with np.load(labels,allow_pickle=False) as file:
        optimum=file['optima'].copy()
        if not np.array_equal(file['source_index'],source_ids):
            raise ValueError('Abilene oracle/source identities differ')
    if optimum.shape!=(len(raw),) or not np.isfinite(optimum).all() or (optimum<=0).any():
        raise ValueError('Invalid or incomplete development oracle labels')
    n_train=28857
    scale=np.maximum(raw[:n_train].mean(axis=0),max(float(raw[:n_train].mean())*1e-4,1e-12))
    unit=float(np.median(capacity));scaled=raw/unit;capacity=capacity/unit;scale=scale/unit
    transformed=np.log1p(scaled/scale)
    parts={}
    for part,indices in targets.items():
        histories=indices[:,None]+np.arange(-history,0)[None,:]
        # Verify chronological continuity and strict pre-target information.
        time_windows=timestamps[np.column_stack([histories,indices])]
        if not np.all(np.diff(time_windows,axis=1)==300):
            raise ValueError('Abilene history crosses an observation gap')
        parts[part]=dict(X=np.ascontiguousarray(transformed[histories].reshape(len(indices),-1),dtype=np.float32),
            demand=np.ascontiguousarray(scaled[indices],dtype=np.float32),
            optimum=np.ascontiguousarray(optimum[indices],dtype=np.float32),source_index=source_ids[indices],
            timestamp=timestamps[indices])
    provenance=dict(dataset='Abilene',history=history,topology_nodes=n_nodes,topology_edges=len(capacity),paths=len(pc),
        raw_development_snapshots=len(raw),partition_boundaries={'train':[0,28857],'tune':[28857,33667],'calibration':[33667,38476]},
        target_counts={k:len(v) for k,v in targets.items()},units='Mbps; capacities and demand scaled together',
        capacity_numeric_unit=unit,scaling='log1p(training-prefix commodity mean normalized input)',
        oracle='offline per-snapshot optimum over the same up-to-three loopless candidate paths',
        test_loaded=False,holdout_members_unread=9620,
        hashes={str(p.relative_to(PROJECT)):sha256(p) for p in [source,labels]})
    return RoutingData('Abilene',incidence,pc,capacity.astype(np.float32),n_nodes,parts,
        scaled[:n_train].std(axis=0).astype(np.float32),scale.astype(np.float32),provenance)
