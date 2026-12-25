"""Presentation-only preparation after regeneration; no analysis or new fits."""
from pathlib import Path
import re
import hashlib
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def bib_entries(text):
    out={}
    for match in re.finditer(r'@\w+\{([\w-]+),',text):
        i=match.end();fields={}
        while i<len(text):
            token=re.match(r'\s*(\w+)\s*=\s*\{',text[i:])
            if not token:break
            field=token[1];i+=token.end();start=i;depth=1
            while depth:
                if text[i]=='{' and text[i-1]!='\\':depth+=1
                if text[i]=='}' and text[i-1]!='\\':depth-=1
                i+=1
            fields[field]=text[start:i-1]
            while i<len(text) and (text[i].isspace() or text[i]==','):i+=1
        out[match[1]]=fields
    return out


def main():
    gen=ROOT/'generated'
    for name in ['main_results.tex','appendix_all_arms.tex']:
        p=gen/name;s=p.read_text(encoding='utf-8')
        s=s.replace('Mean $r$','Mean $R$').replace('(.9)(r)','(.9)(R)')
        s=s.replace('_{.9}(r)','_{.9}(R)').replace('_{.9}(u)','_{.9}(U)').replace('_{.99}(u)','_{.99}(U)')
        p.write_text(s,encoding='utf-8')
    raw=(gen/'appendix_all_arms.tex').read_text(encoding='utf-8').splitlines()
    caption=r'\caption{All eleven neural arms on all five workloads: calibration mean $\pm$ sample standard deviation across three seeds. $R$ and $U$ denote normalized and absolute congestion. All metrics are dimensionless and lower-is-better; teacher fallbacks are retained.}\label{tab:all-arms}\\'
    header=raw[2]
    body=[];dataset=''
    for line in raw[4:-1]:
        if '&' in line:
            first=line.split('&',1)[0].strip()
            if first:dataset=first
            else:line=dataset+' '+line
        body.append(line)
    lines=[r'\begin{longtable}{llrrrr}',caption,r'\hline',header,r'\hline',r'\endfirsthead',
           r'\multicolumn{6}{l}{\textit{Table \thetable\ continued}}\\',r'\hline',header,r'\hline',r'\endhead',
           *body,r'\end{longtable}']
    (gen/'appendix_all_arms_longtable.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    entries=bib_entries((ROOT/'references.bib').read_text(encoding='utf-8'))
    order=['figret2024','rockafellar2000','deboeck2023','prom2025','tuftte2026','mandi2026','sndlib2010']
    rows=[r'\begin{thebibliography}{99}']
    for key in order:
        e=entries[key];authors=[]
        for author in e['author'].split(' and '):
            last,given=author.split(',',1)
            initials=''.join(re.search(r'[A-Za-z]',part).group(0) for part in given.strip().split() if re.search(r'[A-Za-z]',part))
            authors.append(last+' '+initials)
        venue=e.get('journal',e.get('booktitle',e.get('howpublished','')))
        details=e['year']
        if e.get('volume'):details+=';'+e['volume']
        if e.get('number'):details+='('+e['number']+')'
        if e.get('pages'):details+=':'+e['pages']
        rows.append(r'\bibitem{'+key+'} '+', '.join(authors)+'. '+e['title']+r'. \emph{'+venue+'}. '+details+r'. \url{https://doi.org/'+e['doi']+'}.')
    rows.append(r'\end{thebibliography}')
    (gen/'references.tex').write_text('\n\n'.join(rows)+'\n',encoding='utf-8')
    project=ROOT.parent
    inference=project/'research_extension/results/best_scenario_exploratory_inference_20261215/initial_pool/block288_rounds5000.json'
    ledger=project/'research_extension/results/headroom_ledger_v3_20261215/ledger.json'
    geant=project/'research_extension/results/geant_headroom_verification_20261215/summary.json'
    inputs=[inference,ledger,geant]
    effects=json.loads(inference.read_text(encoding='utf-8'))['effects']
    metric_labels={'mean_normalized':r'Mean $R$','cvar_normalized':r'CVaR90($R$)',
                   'cvar_absolute':r'CVaR90($U$)','q99_absolute':r'$q_{0.99}(U)$'}
    selected=[min((r for r in effects if r['metric']==k),key=lambda r:(r['baseline_point'],r['baseline'])) for k in metric_labels]
    lines=[r'\begin{tabular}{lrrr}',r'\toprule',r'Endpoint & Mixture & Change (\%) & Conditional interval (\%)\\',r'\midrule']
    for r in selected:
        lines.append(f"{metric_labels[r['metric']]} & {r['candidate_point']:.6f} & ${r['point_relative_pct']:+.2f}$ & [${r['ci_low_pct']:+.2f}$, ${r['ci_high_pct']:+.2f}$]"+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (gen/'ensemble_results.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (gen/'ensemble_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    records=json.loads(ledger.read_text(encoding='utf-8'))['records']
    names={'Facebook_pod_a':'Meta DB','Facebook_pod_b':'Meta WEB','pFabric':'pFabric','GEANT':'GEANT','Abilene':'Abilene'}
    headroom=[]
    for name,label in names.items():
        record=next(r for r in records if r['dataset']==name and r['partition']=='calibration')
        bound=100*record['optimistic_max_further_capacity_reduction_fraction']
        scope='Candidate paths'
        if name=='pFabric':scope+='; IID synthetic traffic'
        if name=='GEANT':
            bound=100*json.loads(geant.read_text(encoding='utf-8'))['maximum_uniform_capacity_saving_fraction_any_routing_vs_best']
            scope='Physical cut, observed trace'
        if name=='Abilene':scope='Candidate paths, observed trace'
        headroom.append(dict(workload=label,bound_percent=bound,scope=scope))
    for case,label in [('A_all_1Gbps','BRAIN: all links 1 Gbps'),('B_access_1Gbps_backbone_10Gbps','BRAIN: access 1/core 10 Gbps')]:
        path=project/f'research_extension/results/brain_fixed_headroom_20261215/{case}.npz';inputs.append(path)
        with np.load(path,allow_pickle=False) as z:
            positions=np.searchsorted(z['source_index'],z['calibration_valid_targets_source_index'])
            bound=100*(1-np.quantile(z['physical_cut_lower_bound'][positions],.99)/np.quantile(z['edge_utilizations'][0,positions].max(axis=1),.99))
        headroom.append(dict(workload=label,bound_percent=float(bound),scope='Modeled capacities, physical cut'))
    lines=[r'\begin{tabular}{lrl}',r'\toprule',r'Workload & Bound (\%) & Scope\\',r'\midrule']
    for r in headroom:
        value=0. if abs(r['bound_percent'])<1e-10 else r['bound_percent']
        formatted=f'{value:.4f}' if r['workload'] in ['GEANT','Abilene'] else f'{value:.2f}'
        lines.append(f"{r['workload']} & {formatted} & {r['scope']}"+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (gen/'headroom.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (gen/'headroom.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(headroom[0]));writer.writeheader();writer.writerows(headroom)

    # Figure 1: regenerate from the frozen conditional-bootstrap JSON.
    point=np.array([r['point_relative_pct'] for r in selected],dtype=float)
    low=np.array([r['ci_low_pct'] for r in selected],dtype=float)
    high=np.array([r['ci_high_pct'] for r in selected],dtype=float)
    if not np.isfinite(np.r_[point,low,high]).all() or (low>point).any() or (point>high).any():
        raise ValueError('Invalid figure intervals; do not repair for display')
    labels=['Mean normalized congestion','CVaR90 normalized congestion',
            'CVaR90 absolute congestion','q99 capacity proxy']
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white'}):
        fig,ax=plt.subplots(figsize=(8.4,4.6),layout='constrained')
        y=np.arange(4)
        ax.axvline(0,color='#333333',linewidth=1)
        ax.errorbar(point,y,xerr=np.vstack([point-low,high-point]),fmt='o',markersize=6,
                    color='#155A85',ecolor='#155A85',capsize=4,elinewidth=1.5)
        ax.scatter([-5],[3],marker='|',s=230,color='#9A4B00',linewidths=2,zorder=4,
                   label='5% study target (capacity only)')
        ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.set_xlabel('Change vs strongest named comparator for each endpoint (%)\nLower is better; 0 = equal')
        ax.set_title('Best exploratory Abilene scenario: uncertainty remains',loc='left',fontsize=12,pad=12)
        ax.grid(axis='x',alpha=.18)
        ax.set_xlim(min(float(low.min()),-5)-3,max(float(high.max()),0)+3)
        ax.legend(loc='upper right',frameon=False,fontsize=8)
        fig.supxlabel('95% conditional simultaneous intervals; 16 frozen comparators x 4 endpoints\n'
                      '4,797 five-minute frames; 288-frame moving blocks; 5,000 resamples\n'
                      'Prior development selection and training uncertainty are not covered.',fontsize=8)
        figures=ROOT/'figures';figures.mkdir(exist_ok=True)
        for fmt in ['png','svg','pdf']:
            fig.savefig(figures/f'best_scenario.{fmt}',dpi=300,facecolor='white')
        plt.close(fig)
    files=['generated/main_results.tex','generated/appendix_all_arms.tex',
           'generated/appendix_all_arms_longtable.tex','generated/references.tex',
           'generated/ensemble_results.tex','generated/headroom.tex',
           'generated/ensemble_results.csv','generated/headroom.csv',
           'figures/best_scenario.pdf','figures/best_scenario.png','figures/best_scenario.svg']
    (ROOT/'provenance/tex_preparation.json').write_text(json.dumps(dict(
        transformations=['R/U notation in result headers','Page-breakable appendix with repeated dataset identities','Numbered references from unchanged metadata, standard author initials'],
        new_estimates_computed=False,upstream='provenance/asset_sources.json',
        display_source_sha256={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        output_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}),indent=2)+'\n',encoding='utf-8')
    print('Prepared report tables, references, and Figure 1 from frozen numerical inputs; no estimates changed.')


if __name__=='__main__':main()
