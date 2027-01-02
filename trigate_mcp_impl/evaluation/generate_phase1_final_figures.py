#!/usr/bin/env python3
"""TriGate-MCP Phase 1 V2 reporting. Offline; no LLM or embedding calls.

Import a complete run with --import-run LABEL=RUN_DIRECTORY. The default
source folder contains only V2 results. Reports never pool different runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'results' / 'phase1' / 'analysis'
ARMS = ['TriGate-W-Key', 'TriGate-R', 'TriGate-W', 'Mem0', 'Full-history', 'No-memory']
TRI = ARMS[:3]
BASES = ['Mem0', 'Full-history', 'TriGate-R']
KEY = ['task_id', 'query_index']
SUCCESS = 'strict_task_success'
ERRORS = ['unnecessary_clarification', 'stale_argument_query', 'unsupported_for_task_query',
          'wrong_tool_call', 'malformed_response', 'unsafe_call_with_missing_facts']
METRICS = [SUCCESS, 'task_success', 'parameter_exact_match', 'parameter_accuracy',
           'parameter_precision', 'parameter_f1', 'tool_selection_correct',
           'strict_clarification_correct', 'clarification_correct', 'schema_valid_call', *ERRORS,
           'reader_memory_context_bytes', 'serialized_records_bytes', 'stored_records',
           'reader_input_tokens', 'reader_output_tokens', 'known_llm_input_tokens_since_query',
           'known_llm_output_tokens_since_query', 'internal_input_tokens_since_query',
           'internal_output_tokens_since_query', 'internal_calls_since_query',
           'review_model_calls_since_query', 'embedding_calls_since_query',
           'embedding_tokens_since_query', 'embedding_logical_calls_since_query',
           'embedding_cache_hits_since_query', 'embedding_cache_misses_since_query',
           'embedding_cache_payload_bytes', 'query_ms', 'cycle_ms']
SHORT = dict(zip(ARMS, ['W-Key', 'R', 'W', 'Mem0', 'Full history', 'No memory']))
PALETTE = dict(zip(ARMS, plt.get_cmap('tab10')(np.arange(6))))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_manifest(folder):
    m = json.loads((folder / 'manifest.json').read_text(encoding='utf-8-sig'))
    if m.get('protocol') != 'phase1_unified_v2' or m.get('status') != 'complete':
        raise ValueError(f'{folder}: only completed Unified V2 runs are accepted')
    if m.get('reader_protocol') != 'strict_envelope_pairs_v2' or m.get('extraction_protocol') != 'candidate_v2_explicit_supersession_review':
        raise ValueError(f'{folder}: unexpected extraction/reader protocol')
    actual = hashlib.sha256(json.dumps(m['tasks'], sort_keys=True, ensure_ascii=False,
                          separators=(',', ':')).encode()).hexdigest()
    if actual != m['task_digest']:
        raise ValueError(f'{folder}: manifest task digest mismatch')
    return m


def expected_keys(m):
    expected = set()
    for r in range(m['settings']['repeats']):
        for task in m['tasks']:
            case = task['case']; n = len(task['registry'])
            tid = f"{task['group']}__{case['case_id']}__n{n}__r{r}"
            expected.update((tid, i) for i in range(1, case['query_count']+1))
    return expected


def audit_counts(folder):
    cached = folder / 'gate_decision_counts.csv'
    if cached.exists():
        return pd.read_csv(cached, keep_default_na=False)
    counts = Counter()
    if (folder / 'audit.jsonl').exists():
        with (folder / 'audit.jsonl').open(encoding='utf-8-sig') as f:
            for line in f:
                e = json.loads(line)
                ds = e.get('audit', {}).get('decisions', []) if e.get('kind') == 'message' else e.get('gate_decisions', [])
                for d in ds:
                    counts[(e['arm'], d['gate'], d['action'], d.get('reason', ''))] += 1
    return pd.DataFrame([(*k, v) for k, v in counts.items()], columns=['arm', 'gate', 'action', 'reason', 'decision_count'])


def read_run(label, folder):
    m = read_manifest(folder)
    source = folder / 'queries.csv'; qhash = sha(source)
    supplied = m.get('source_file_sha256', {}).get('queries.csv')
    if supplied and supplied != qhash:
        raise ValueError(f'{label}: query file SHA-256 mismatch')
    d = pd.read_csv(source)
    required = {'arm', *KEY, 'case_id', 'family', 'group', 'tool_count', 'repeat',
                'history_messages', 'history_messages_seen', 'expected_action', 'expected_tool',
                'gold_arguments', 'predicted_action', 'predicted_arguments', *METRICS}
    if missing := required - set(d.columns):
        raise ValueError(f'{label}: missing fields: {sorted(missing)}')
    if set(d.arm) != set(ARMS) or d.duplicated(['arm', *KEY]).any():
        raise ValueError(f'{label}: missing arms or duplicate query keys')
    expected = expected_keys(m)
    for arm, g in d.groupby('arm'):
        if set(map(tuple, g[KEY].to_numpy())) != expected:
            raise ValueError(f'{label}/{arm}: incomplete or extra checkpoints')
    for col in METRICS:
        d[col] = pd.to_numeric(d[col], errors='raise').astype(float)
    if not d[SUCCESS].isin([0, 1]).all():
        raise ValueError(f'{label}: invalid strict success score')
    # Each arm must have the same ground truth at each matched checkpoint.
    for c in ['expected_action', 'expected_tool', 'gold_arguments', 'family', 'tool_count']:
        if d.groupby(KEY)[c].nunique(dropna=False).max() != 1:
            raise ValueError(f'{label}: inconsistent {c} across arms')
    # The evaluator's parameter_accuracy is correct gold fields / number of gold fields.
    # It is exactly the recall used by its F1 computation on expected-call checkpoints.
    d['parameter_recall'] = d['parameter_accuracy']
    d.insert(0, 'run', label)
    d['suite'] = m['settings']['suite']; d['ig_threshold'] = m['settings']['ig_threshold']
    trace = folder / 'extractions.jsonl'
    trace_hash = sha(trace) if trace.exists() else m.get('source_file_sha256', {}).get('extractions.jsonl')
    if m.get('replay_sha256') and trace_hash != m['replay_sha256']:
        raise ValueError(f'{label}: replay trace hash mismatch or unavailable')
    provenance = dict(run=label, protocol=m['protocol'], suite=m['settings']['suite'],
        threshold=m['settings']['ig_threshold'], seed=m['settings']['seed'], repeats=m['settings']['repeats'],
        limit=m['settings'].get('limit'), model=m['settings']['model'], embedding_model=m['settings']['embedding_model'],
        mem0_version=m['mem0_version'], task_digest=m['task_digest'], extraction_sha256=trace_hash,
        replay_sha256=m.get('replay_sha256'), queries_sha256=qhash,
        original_manifest_sha256=m.get('source_manifest_sha256', sha(folder/'manifest.json')),
        configurations_per_arm=d.task_id.nunique(), checkpoints_per_arm=len(expected), scored_rows=len(d),
        observed_tools=','.join(map(str, sorted(d.tool_count.unique()))),
        observed_history_lengths=','.join(map(str, sorted(d.history_messages.unique()))))
    audit = audit_counts(folder); audit.insert(0, 'run', label)
    return d, provenance, audit


def import_run(label, source, dest):
    """Commit-ready snapshot: copy query data and compact audit counts, not native state.
    Original large audit and replay logs remain in the original local results folder.
    """
    if not label or label in ('.', '..') or not all(c.isalnum() or c in '_-' for c in label):
        raise ValueError('Run label must be alphanumeric, underscore or hyphen')
    d, prov, audit = read_run(label, source)
    target = dest / label
    if target.exists():
        if sha(target/'queries.csv') != prov['queries_sha256']:
            raise ValueError(f'{target}: different run already imported; use a new label')
        return
    target.mkdir(parents=True)
    m = read_manifest(source)
    names = ['queries.csv', 'queries.jsonl', 'audit.jsonl', 'extractions.jsonl', 'summary.csv',
             'paired_efficiency.csv', 'native_storage.jsonl']
    m['source_file_sha256'] = {name: sha(source/name) for name in names if (source/name).is_file()}
    m['source_manifest_sha256'] = sha(source/'manifest.json')
    m['replay_source'] = '[machine-local path omitted]' if m.get('replay_source') else None
    for entry in m.get('resume_history', []):
        if entry.get('backup'):
            entry['backup'] = '[machine-local path omitted]'
    for name in ('output', 'replay_extractions', 'registry_json'):
        if m['settings'].get(name) is not None:
            m['settings'][name] = '[machine-local path omitted]'
    (target/'manifest.json').write_text(json.dumps(m, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    for name in ('queries.csv', 'summary.csv', 'paired_efficiency.csv', 'native_storage.jsonl'):
        if (source/name).is_file(): shutil.copyfile(source/name, target/name)
    audit.drop(columns='run').to_csv(target/'gate_decision_counts.csv', index=False)
    print(f'Imported {label}: {len(d)} scored rows')


def aggregate(d, by):
    rows = []
    for k, g in d.groupby(by, sort=False, dropna=False):
        if not isinstance(k, tuple): k = (k,)
        r = dict(zip(by, k)); r['n_queries'] = len(g); r['n_configs'] = g.task_id.nunique()
        r['strict_success_count'] = int(g[SUCCESS].sum())
        r['macro_strict_success'] = g.groupby('task_id')[SUCCESS].mean().mean()
        for c in [*METRICS, 'parameter_recall']:
            r[c+'_mean'] = g[c].mean(); r[c+'_n'] = int(g[c].count())
            if c in ERRORS: r[c+'_count'] = g[c].sum(min_count=1)
        n = g.embedding_logical_calls_since_query.sum(min_count=1)
        hits = g.embedding_cache_hits_since_query.sum(min_count=1)
        r['cache_hit_rate'] = hits/n if pd.notna(n) and n > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def paired(d):
    rows = []
    for run, g in d.groupby('run', sort=False):
        for arm in TRI:
            for base in BASES:
                if arm == base: continue
                p = g[g.arm==arm].merge(g[g.arm==base], on=KEY, suffixes=('_a','_b'), validate='one_to_one')
                for sub, q in [('all_matched', p), ('joint_strict_success', p[(p[SUCCESS+'_a']==1)&(p[SUCCESS+'_b']==1)])]:
                    r: dict[str, object] = dict(run=run, arm=arm, baseline=base, subset=sub, matched_checkpoints=len(q))
                    metrics = ['reader_memory_context_bytes', 'reader_input_tokens', 'cycle_ms', 'known_llm_input_tokens_since_query']
                    # Full-history payloads and TriGate serialized records are not the same representation;
                    # native Mem0 disk footprint is not directly comparable to either.
                    if base in TRI: metrics.append('serialized_records_bytes')
                    for c in metrics:
                        z=q[[c+'_a',c+'_b']].dropna(); a=z[c+'_a'].mean(); b=z[c+'_b'].mean()
                        r.update({c+'_n':len(z),c+'_arm_mean':a,c+'_baseline_mean':b,
                                  c+'_reduction_pct':100*(1-a/b) if pd.notna(b) and b>0 else np.nan})
                    rows.append(r)
    return pd.DataFrame(rows)


def csv(d, p): d.to_csv(p,index=False,float_format='%.9g')
def fmt(x,n=1): return '--' if pd.isna(x) else f'{x:.{n}f}'
def pct(x): return '--' if pd.isna(x) else f'{100*x:.1f}%'


def md_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def latex_table(caption,label,headers,rows):
    def esc(v): return str(v).replace('%',r'\%').replace('_',r'\_').replace('&',r'\&')
    return '\n'.join([r'\begin{table*}[t]',r'\centering',r'\small',r'\caption{'+esc(caption)+'}',
       r'\label{'+label+'}',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\toprule',
       ' & '.join(map(esc,headers))+r' \\',r'\midrule', *[' & '.join(map(esc,r))+r' \\' for r in rows],
       r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])


plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,
    'axes.titleweight':'bold','axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.18,'pdf.fonttype':42,'savefig.dpi':300})


def finish(fig, ax, path, stem, title, note):
    import textwrap
    ax.set_title(title, loc='left', pad=12)
    fig.text(.02,.012,'\n'.join(textwrap.wrap(note, width=115)),fontsize=8,va='bottom',ha='left')
    fig.tight_layout(rect=[0,.10,1,1]);
    for ext in ('png','pdf'): fig.savefig(path/f'{stem}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)


def grouped(ax, table, xcol, xvalues, arms, metric, percent=False):
    x=np.arange(len(xvalues)); width=.82/len(arms)
    for i, arm in enumerate(arms):
        vals=[]
        for k in xvalues:
            v=table[(table[xcol]==k)&(table.arm==arm)][metric]
            vals.append(v.iloc[0] if len(v)==1 else np.nan)
        ax.bar(x+(i-(len(arms)-1)/2)*width,vals,width*.93,label=SHORT[arm],color=PALETTE[arm])
    ax.set_xticks(x,[str(v).replace('_',' ') for v in xvalues]); ax.set_ylim(bottom=0)
    if percent: ax.set_ylim(0,1.08); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,ncol=min(6,len(arms)),loc='upper center',bbox_to_anchor=(.5,-.14),fontsize=8)


def figures(d, a, p, meta, out, focus):
    out.mkdir(parents=True,exist_ok=True)
    # Clear only this script's numbered figure outputs; avoid stale results after regenerating.
    for f in out.iterdir():
        if f.is_file() and len(f.name)>3 and f.name[:2].isdigit() and f.name[2]=='_' and f.suffix in ('.png','.pdf'): f.unlink()
    def bar(stem,title,metric,ylabel,arms=ARMS,percent=False,divisor=1,note=None):
        fig,ax=plt.subplots(figsize=(8.7,4.7)); v=f.loc[arms,metric]/divisor
        bars=ax.bar(range(len(arms)),v,color=[PALETTE[k] for k in arms]);ax.set_xticks(range(len(arms)),[SHORT[k] for k in arms]);ax.set_ylabel(ylabel);ax.set_ylim(bottom=0)
        if percent: ax.set_ylim(0,1.12);ax.yaxis.set_major_formatter(PercentFormatter(1))
        for b,val in zip(bars,v):
            if pd.notna(val): ax.annotate(pct(val) if percent else fmt(val,2), (b.get_x()+b.get_width()/2,b.get_height()),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
            else: ax.text(b.get_x()+b.get_width()/2,0,'N/A',ha='center',va='bottom',fontsize=8)
        if not percent and v.notna().any() and v.max()>0: ax.set_ylim(0,v.max()*1.18)
        finish(fig,ax,out,stem,title,note or note_focus)
    f=a[a.run==focus].set_index('arm').reindex(ARMS); q=d[d.run==focus]
    n=int(f.n_queries.iloc[0]); note_focus=f'V2 {focus}: {n} checkpoints per method. Synthetic development evaluation; no real provider execution.'
    # 1. Strict success across separately reported experiments.
    runs=list(meta.run); fig,ax=plt.subplots(figsize=(max(8.8,len(runs)*2.3),5.2));grouped(ax,a,'run',runs,ARMS,SUCCESS+'_mean',True);ax.set_ylabel('Strict task success')
    finish(fig,ax,out,'01_task_success','Task success by V2 experiment','Each run is reported separately. Smoke thresholds reuse cases; stress and unified suites use different workloads. See run_manifest.csv for denominators.')
    # 2. Parameter metrics including exact match (recall is the runner's parameter accuracy).
    fig,ax=plt.subplots(figsize=(9.8,5.0));x=np.arange(len(ARMS));ms=['parameter_exact_match','parameter_precision','parameter_recall','parameter_f1'];w=.19
    for i,m in enumerate(ms): ax.bar(x+(i-1.5)*w,f[m+'_mean'],w*.92,label=m.replace('parameter_','').replace('_',' '))
    ax.set_xticks(x,[SHORT[k] for k in ARMS]);ax.set_ylim(0,1.08);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Mean score');ax.legend(frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,-.14))
    finish(fig,ax,out,'02_parameter_metrics',f'Parameter grounding — {focus}',f'Expected-call checkpoints only (n={int(f.parameter_accuracy_n.iloc[0])} per method). Recall equals the runner\'s parameter accuracy; correct partial arguments may still fail exact match.')
    # 3. Threshold sensitivity: display measured points only; baseline variability separately in CSV.
    sm=meta[meta.suite=='smoke'].sort_values('threshold'); sm=sm[sm.task_digest==sm.iloc[0].task_digest] if len(sm) else sm
    if len(sm):
        fig,ax=plt.subplots(figsize=(8.0,4.6))
        for k,marker in zip(TRI,['o','s','^']):
            vals=[a[(a.run==r)&(a.arm==k)][SUCCESS+'_mean'].iloc[0] for r in sm.run];ax.plot(sm.threshold,vals,marker=marker,ms=7,lw=1.8,label=k,color=PALETTE[k],linestyle='--' if k=='TriGate-R' else '-', markerfacecolor='none' if k=='TriGate-R' else PALETTE[k])
        ax.set_xticks(sorted(sm.threshold.unique()));ax.set_ylim(0,1.08);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Input Gate threshold');ax.set_ylabel('Strict task success');ax.legend(frameon=False,loc='lower left')
        note='Matched smoke workload; identical extraction trace.' if sm.extraction_sha256.notna().all() and sm.extraction_sha256.nunique()==1 else 'Matched smoke workload; extraction traces differ or are unavailable.'
        finish(fig,ax,out,'03_threshold_sensitivity','Input Gate threshold sensitivity',note+' W-Key and R may overlap. Reader and embedding service variability remains. Only observed thresholds are plotted.')
    bar('04_reader_memory_context',f'Final-reader memory context — {focus}','reader_memory_context_bytes_mean','Mean serialized context (bytes)',note=note_focus+' Not total memory or physical storage.')
    # 5. Logical record payload trajectory from within-length suite, per arm and checkpoint.
    length=q[q.group=='length']; z=length[length.arm.isin(TRI)]
    if not z.empty:
        fig,ax=plt.subplots(figsize=(8.6,4.7))
        for k in TRI:
            g=z[z.arm==k].groupby('history_messages_seen').serialized_records_bytes.mean().sort_index();ax.plot(g.index,g.values,marker='s' if k=='TriGate-R' else 'o',label=k,color=PALETTE[k],linestyle='--' if k=='TriGate-R' else '-',markerfacecolor='none' if k=='TriGate-R' else PALETTE[k])
        ax.set_xlabel('Historical messages seen at checkpoint');ax.set_ylabel('Mean serialized record payload (bytes)');ax.legend(frameon=False)
        finish(fig,ax,out,'05_serialized_memory_growth',f'Logical record payload by history seen — {focus}','Length group only; W-Key and R may overlap. Each point averages available checkpoints; different cases may contribute. Logical payload only; excludes embeddings and cache.')
    # 6. Length sweep: use planned conversation lengths; do not imply a sweep if only one length.
    ls=sorted(length.history_messages.unique())
    if len(ls)>1:
        fig,ax=plt.subplots(figsize=(9.1,4.9)); t=aggregate(length,['arm','history_messages']);grouped(ax,t,'history_messages',ls,ARMS,SUCCESS+'_mean',True);ax.set_xlabel('Planned historical messages');ax.set_ylabel('Strict task success')
        finish(fig,ax,out,'06_conversation_length','Conversation-length sweep — '+focus,'Length group only, one tool; query-micro means. Case counts and conversation-macro success are in history_length.csv.')
    # 7. Registry sweep: same cases at each tool count. Smoke fallback is one matched correction case.
    t=q[q.group=='tool_count']; ns=sorted(t.tool_count.unique())
    if len(ns)<2 and focus.startswith('smoke'):
        t=q[(q.family=='corrections')&q.group.isin(['length','tool_count'])];ns=sorted(t.tool_count.unique())
    if len(ns)>1:
        common=set.intersection(*[set(t[t.tool_count==k].case_id) for k in ns]);t=t[t.case_id.isin(common)]
        if not t.empty:
            fig,ax=plt.subplots(figsize=(8.8,4.9));z=aggregate(t,['arm','tool_count']);grouped(ax,z,'tool_count',ns,ARMS,SUCCESS+'_mean',True);ax.set_xlabel('Available tools');ax.set_ylabel('Strict task success')
            finish(fig,ax,out,'07_tool_count','Matched tool-count comparison — '+focus,f'{len(common)} common conversation(s) at each tool count; excludes cross-tool family. Smoke diagnostic is not a general scalability curve.')
    # 8. Errors use each metric's applicable denominator. They may overlap.
    fig,ax=plt.subplots(figsize=(10.6,5.4));x=np.arange(len(ERRORS));w=.82/len(ARMS)
    for i,k in enumerate(ARMS):
        vals=[f.loc[k,c+'_mean'] for c in ERRORS];ax.bar(x+(i-2.5)*w,vals,w*.92,label=SHORT[k],color=PALETTE[k])
    ax.set_xticks(x,['Extra\nclarification','Stale\nargument','Unsupported\nfor task','Wrong\ntool call','Malformed\nresponse','Unsafe call:\nmissing fact']);ax.set_ylim(0,1.08);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Rate among applicable queries');ax.legend(frameon=False,ncol=6,loc='upper center',bbox_to_anchor=(.5,-.15),fontsize=8)
    finish(fig,ax,out,'08_error_rates',f'Failure diagnostics — {focus}','Errors can overlap. Unsupported/stale denominators require the target tool; missing-fact errors require expected clarification. N/A bars omitted; consult error_counts.csv.')
    bar('09_processing_latency',f'Processing-cycle latency — {focus}','cycle_ms_mean','Mean seconds per checkpoint',divisor=1000,note=note_focus+' Includes attributed ingestion/review costs during replay; excludes setup.')
    # 10. Reader vs measured pipeline token use. Missing Mem0 total explicitly not zero.
    fig,ax=plt.subplots(figsize=(9.0,4.9));x=np.arange(6);ax.bar(x-.18,f.reader_input_tokens_mean,.34,label='Final reader');ax.bar(x+.18,f.known_llm_input_tokens_since_query_mean,.34,label='Measured pipeline');ax.set_xticks(x,[SHORT[k] for k in ARMS]);ax.set_ylabel('Mean LLM input tokens');ax.legend(frameon=False)
    for i,k in enumerate(ARMS):
        if pd.isna(f.loc[k,'known_llm_input_tokens_since_query_mean']):ax.text(i+.18,0,'N/A',fontsize=8,ha='center',va='bottom')
    finish(fig,ax,out,'10_input_tokens',f'LLM input-token consumption — {focus}','Pipeline includes measured extraction, verification and reader input. Mem0 internals unmeasured; embedding tokens excluded. No total-cost claim.')
    bar('11_embedding_cache',f'Embedding cache hit rate — {focus}','cache_hit_rate','Hits / logical embedding calls',arms=TRI,percent=True,note='Ratios of summed hits to summed logical calls. Cache is bounded per arm per conversation. Mem0 cache behavior is not measured.')
    # 12. Accuracy–context trade-off, labels avoid overlap for coincident points.
    fig,ax=plt.subplots(figsize=(8.8,5.0)); groups={}
    for k in ARMS:
        xv=f.loc[k,'reader_memory_context_bytes_mean'];yv=f.loc[k,SUCCESS+'_mean'];groups.setdefault((round(xv,8),round(yv,8)),[]).append(k)
    for (xv,yv),ks in groups.items():
        ax.scatter(xv,yv,s=70,color=PALETTE[ks[0]],zorder=3); ax.annotate(' / '.join(SHORT[k] for k in ks),(xv,yv),xytext=(-5 if xv>f.reader_memory_context_bytes_mean.max()*.75 else 6,9 if yv<.93 else -13),textcoords='offset points',ha='right' if xv>f.reader_memory_context_bytes_mean.max()*.75 else 'left',fontsize=8)
    ax.set_ylim(-.05,1.12);ax.set_xlim(left=0,right=max(f.reader_memory_context_bytes_mean)*1.18);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Mean reader memory context (bytes)');ax.set_ylabel('Strict task success')
    finish(fig,ax,out,'12_accuracy_context_tradeoff',f'Accuracy and context trade-off — {focus}',note_focus+' Small context with low accuracy is not an efficiency improvement.')
    # 13. Separate scenario plot for stress when available, otherwise focus families.
    sr=meta[meta.suite=='stress']; chosen=sr.iloc[-1].run if len(sr) else focus; t=d[d.run==chosen];fam=sorted(t.family.unique());fig,ax=plt.subplots(figsize=(max(9.3,len(fam)*1.45),5.0));g=aggregate(t,['arm','family']);grouped(ax,g,'family',fam,ARMS,SUCCESS+'_mean',True);ax.set_ylabel('Strict task success');ax.tick_params(axis='x',labelrotation=15)
    finish(fig,ax,out,'13_scenario_performance',f'Scenario-level performance — {chosen}','Separate scenario groups. See scenario_results.csv for query and conversation counts.')
    # Additional figures for final reporting; all refer to the focused run only.
    cross=q[q.group=='cross_tool']
    if not cross.empty:
        fig,ax=plt.subplots(figsize=(8.8,4.9)); z=aggregate(cross,['arm','tool_count'])
        grouped(ax,z,'tool_count',sorted(cross.tool_count.unique()),ARMS,SUCCESS+'_mean',True)
        ax.set_xlabel('Available tools');ax.set_ylabel('Strict task success')
        finish(fig,ax,out,'15_cross_tool_success',f'Cross-tool performance — {focus}','Cross-tool group only; observed checkpoints. See cross_tool_results.csv for per-method counts. No actual provider execution.')
    t=q[q.group=='tool_count']; ns=sorted(t.tool_count.unique())
    if len(ns)>1:
        common=set.intersection(*[set(t[t.tool_count==k].case_id) for k in ns]);t=t[t.case_id.isin(common)]
        if not t.empty:
            for metric,stem,title in [('query_ms','16_query_latency_tools','Query latency'),('cycle_ms','17_cycle_latency_tools','Processing-cycle latency')]:
                fig,ax=plt.subplots(figsize=(8.8,4.9))
                for k in ARMS:
                    g=t[t.arm==k].groupby('tool_count')[metric].mean()/1000
                    ax.plot(g.index,g.values,marker='o',label=SHORT[k],color=PALETTE[k],linestyle='--' if k=='TriGate-R' else '-')
                ax.set_xticks(ns);ax.set_ylim(bottom=0);ax.set_xlabel('Available tools');ax.set_ylabel('Mean seconds per checkpoint');ax.legend(frameon=False,ncol=3)
                finish(fig,ax,out,stem,f'{title} by tool count — {focus}',f'{len(common)} matched conversation(s) per tool count. Query and cycle timing are different measures. Cycle includes attributed processing between checkpoints; neither measures live MCP execution.')
    # 14. Paired successful-query reductions, compare W-Key with each baseline.
    t=p[(p.arm=='TriGate-W-Key')&(p.subset=='joint_strict_success')];fig,ax=plt.subplots(figsize=(max(9.0,len(runs)*2.1),5.0));x=np.arange(len(runs));w=.25
    for i,k in enumerate(BASES):
        v=[]
        for r in runs:
            row=t[(t.run==r)&(t.baseline==k)];v.append(row.reader_memory_context_bytes_reduction_pct.iloc[0]/100 if len(row) else np.nan)
        ax.bar(x+(i-1)*w,v,w*.9,label=k,color=PALETTE[k])
    ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,[r.replace('_',' ') for r in runs]);ax.set_ylabel('Reduction in paired mean context');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.14))
    finish(fig,ax,out,'14_joint_success_context','W-Key context reduction on jointly successful checkpoints','Ratio of mean serialized reader contexts on matched strict-success pairs. Joint subsets differ across baselines and runs; see paired_efficiency.csv for denominators.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sources',type=Path,default=ANALYSIS/'v2_sources');p.add_argument('--output',type=Path,default=ANALYSIS)
    p.add_argument('--import-run',action='append',default=[],metavar='LABEL=RUN_DIR');p.add_argument('--focus',default=None);p.add_argument('--require-full',action='store_true',help='Fail unless a complete untruncated all-suite run is imported.');args=p.parse_args()
    args.sources.mkdir(parents=True,exist_ok=True)
    for item in args.import_run:
        label,source=item.split('=',1);import_run(label,Path(source),args.sources)
    folders=sorted(x for x in args.sources.iterdir() if x.is_dir() and (x/'manifest.json').exists())
    if not folders: p.error('No V2 source runs available')
    ds=[];ms=[];au=[];seen=set()
    for folder in folders:
        d,m,a=read_run(folder.name,folder)
        if m['queries_sha256'] in seen: raise ValueError(f'Duplicate run: {folder.name}')
        seen.add(m['queries_sha256']);ds.append(d);ms.append(m);au.append(a)
    d=pd.concat(ds,ignore_index=True);meta=pd.DataFrame(ms)
    order={'smoke':0,'stress':1,'length':2,'tools':3,'all':4};meta=meta.assign(_order=meta.suite.map(order)).sort_values(['_order','threshold','run']).drop(columns='_order')
    full=meta[(meta.suite=='all')&meta['limit'].isna()];focus=args.focus or (full.iloc[-1].run if len(full) else 'smoke_060' if 'smoke_060' in set(meta.run) else meta.iloc[-1].run)
    if args.require_full and not len(full): p.error('No completed, untruncated all-suite run imported')
    if focus not in set(meta.run):p.error('Unknown focus run')
    out=args.output; tables=out/'tables';latex=out/'latex';figs=out/'figures'
    for x in (tables,latex,figs):x.mkdir(parents=True,exist_ok=True)
    a=aggregate(d,['run','suite','ig_threshold','arm']);p2=paired(d)
    csv(a,tables/'combined_results.csv');csv(meta,tables/'run_manifest.csv');csv(p2,tables/'paired_efficiency.csv')
    csv(aggregate(d,['run','arm','group','family','tool_count','history_messages']),tables/'scenario_results.csv')
    length=d[d.group=='length']; tool=d[d.group=='tool_count'];
    csv(aggregate(length,['run','arm','history_messages']),tables/'history_length.csv');csv(aggregate(tool,['run','arm','tool_count']),tables/'tool_count.csv')
    csv(aggregate(d[d.group=='cross_tool'],['run','arm','tool_count']),tables/'cross_tool_results.csv')
    latency_rows=[]
    latency_scopes: list[tuple[str, pd.DataFrame, list[str]]] = [('overall',d,['run','arm']),('tool_count',tool,['run','arm','tool_count']),('cross_tool',d[d.group=='cross_tool'],['run','arm','tool_count']),('length',length,['run','arm','history_messages'])]
    for scope, data, keys in latency_scopes:
        for _,g in data.groupby(keys,sort=False):
            key_values=tuple(g[k].iloc[0] for k in keys)
            for metric in ['query_ms','cycle_ms']:
                v=g[metric].dropna()
                latency_rows.append(dict(scope=scope,**dict(zip(keys,key_values)),metric=metric,n=len(v),mean_ms=v.mean(),p50_ms=v.quantile(.5),p95_ms=v.quantile(.95),p99_ms=v.quantile(.99)))
    csv(pd.DataFrame(latency_rows),tables/'latency_percentiles.csv')
    csv(a[a.suite=='smoke'].sort_values(['ig_threshold','arm']),tables/'threshold_comparison.csv')
    csv(a[['run','arm','n_queries',*[x for c in ERRORS for x in (c+'_count',c+'_n',c+'_mean')]]],tables/'error_counts.csv')
    cols=['run','arm','task_id','query_index','family','tool_count','query','expected_action','expected_tool','gold_arguments','predicted_action','predicted_tool','predicted_arguments',SUCCESS,*ERRORS]
    csv(d.loc[d[SUCCESS]==0,cols],tables/'failed_checkpoints.csv');csv(pd.concat(au,ignore_index=True),tables/'gate_decision_counts.csv')
    native=[]
    for folder in folders:
        if (folder/'native_storage.jsonl').exists():
            v=pd.read_json(folder/'native_storage.jsonl',lines=True)[['task_id','arm','mem0_file_bytes']];v.insert(0,'run',folder.name);native.append(v)
    if native:csv(pd.concat(native,ignore_index=True),tables/'mem0_native_storage.csv')
    meta.to_json(out/'provenance.json',orient='records',indent=2)
    figures(d,a,p2,meta,figs,focus)
    h=['Method','Strict success (n/N)','Param. recall','Param. F1','Context (B)','Reader tokens','Cycle (s)']; tex=[];md=[]
    for run in meta.run:
        g=a[a.run==run].set_index('arm').reindex(ARMS)
        rows=[[k,f'{int(r.strict_success_count)}/{int(r.n_queries)}',pct(r.parameter_accuracy_mean),fmt(r.parameter_f1_mean,3),fmt(r.reader_memory_context_bytes_mean,1),fmt(r.reader_input_tokens_mean,1),fmt(r.cycle_ms_mean/1000,2)] for k,r in g.iterrows()]
        tex.append(latex_table(f'V2 {run}: development results. Strict success includes exact calls and strict clarifications; parameter metrics use expected-call checkpoints. Context bytes refer to the final reader.',f'tab:phase1_{run}',h,rows));md.extend([f'### {run}',md_table(h,rows),''])
    sh=['Run',*ARMS];sr=[[run,*[pct(a[(a.run==run)&(a.arm==k)][SUCCESS+'_mean'].iloc[0]) for k in ARMS]] for run in meta.run]
    tex.insert(0,latex_table('Strict task success for separate V2 development experiments. Repeated smoke runs are not independent samples.','tab:phase1_v2_success',sh,sr))
    ph=['Run','Baseline','Joint n','W-Key (B)','Baseline (B)','Reduction'];pr=[]
    for _,r in p2[(p2.arm=='TriGate-W-Key')&(p2.subset=='joint_strict_success')].iterrows():pr.append([r.run,r.baseline,r.matched_checkpoints,fmt(r.reader_memory_context_bytes_arm_mean,2),fmt(r.reader_memory_context_bytes_baseline_mean,2),fmt(r.reader_memory_context_bytes_reduction_pct,2)+'%' if pd.notna(r.reader_memory_context_bytes_reduction_pct) else '--'])
    tex.append(latex_table('W-Key reader-context reduction on jointly successful matched checkpoints. Subsets differ across comparisons.','tab:phase1_joint_success',ph,pr))
    (latex/'paper_tables.tex').write_text('% Requires \\usepackage{booktabs}. Development results; not held-out evidence.\n\n'+'\n'.join(tex),encoding='utf-8')
    lines=['# TriGate-MCP | Phase 1 V2 results','','**Development evidence only. '+('Full all-suite data imported.' if len(full) else 'Full all-suite results not yet available; smoke/stress figures only.')+'**','',f'{len(meta)} unique completed V2 runs; {len(d)} method-checkpoints. No V1 or original pilot data included. No pooling across runs.','', '## Run inventory',md_table(['Run','Suite','Threshold','Configurations/arm','Checkpoints/arm','Observed tool counts'],[[r.run,r.suite,r.threshold,r.configurations_per_arm,r.checkpoints_per_arm,r.observed_tools] for _,r in meta.iterrows()]),'', '## Strict task success',md_table(sh,sr),'',*md,'## Joint-success context reductions',md_table(ph,pr),'', '## Interpretation and limitations','', '- All runs are author-generated development diagnostics, host-supplied scopes, and schema-valid mock calls. No verified provider state, real MCP execution, or held-out claims.', '- Strict success requires exact calls or strict clarification. Parameter recall is the runner\'s parameter accuracy; errors have metric-specific denominators and can overlap.', '- Smoke thresholds share cases; use trace hashes to verify replay. Live reader/embedding variability remains; changes in Mem0 or Full-history across thresholds cannot be attributed to IG.', '- Reader context, record payload, estimated cache bytes and native disk use are different quantities. Mem0 internal LLM tokens/calls are unmeasured. No total-memory or total-cost superiority claim.', '- Weighted gating must be compared to TriGate-R; a tie does not establish incremental benefit. Do not tune on a future held-out benchmark.', '- Each scenario is reported separately; the all suite repeats some conversations across registry configurations. Do not treat all query rows as independent. Query-micro and conversation-macro means are in CSV.', '- Missing scalability curves are deliberately omitted when the data do not include a relevant sweep.','', '## Figures','']
    for im in sorted(figs.glob('*.png')):lines += [f'![{im.stem}](figures/{im.name})','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'V2 report: {len(d)} rows; {len(list(figs.glob("*.png")))} figures (PNG + vector PDF); {len(list(tables.glob("*.csv")))} CSV tables. Focus: {focus}.')
    print('Full suite imported:',bool(len(full)))

if __name__=='__main__':main()
