"""Publish only verified aggregate before/after evidence, including regressions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .core import save_json
from .data import DATASETS
from .statistics import group_counts,paired_interval,paired_permutation,holm
from .storage import load_scores

DISPLAY={'sapienza_15S':'Sapienza15S','sd_stock':'SD-FMM股票','sd_crypto':'SD-FMM加密货币','tabformer':'IBM TabFormer'}
METRICS=('precision','recall','f1','average_precision','pr_auc_trapezoid','roc_auc','fpr')
PAIRS=[('kronos','base_pot','kronos','compact_boundary','primary'),
       ('kronos','base_validation_threshold','kronos','compact_boundary','vs_threshold_only'),
       ('kronos','score_boundary','kronos','compact_boundary','vs_score_boundary'),
       ('kronos','score_boundary','kronos','full_hidden_boundary','full_vs_score_boundary'),
       ('random','base_pot','random','compact_boundary','random_before_after'),
       ('random','compact_boundary','kronos','compact_boundary','pretraining_specificity')]


def report(inputs,output,document):
    roots={}
    for folder in inputs:
        folder=Path(folder);c=json.loads((folder/'complete.json').read_text())
        if c['phase']!='benchmark' or c['status']!='complete':raise ValueError('Qualification/incomplete output is not a benchmark')
        roots[c['dataset']]=folder
    if set(roots)!=set(DATASETS):raise ValueError('Need all four predeclared datasets')
    for name,root in roots.items():
        verification=json.loads((root/'verification.json').read_text())
        if verification['status']!='passed' or verification['records_verified']!=21:raise ValueError('Independent verification gate failed')
    output.mkdir(parents=True,exist_ok=False)
    records=[];flat=[];diagnostics=[];comparisons=[];executions={};all_checks={};cohorts={}
    for name in DATASETS:
        root=roots[name];rows=json.loads((root/'records.json').read_text());records.extend(rows)
        executions[name]={'runtime':json.loads((root/'runtime.json').read_text()),'complete':json.loads((root/'complete.json').read_text())}
        all_checks[name]=json.loads((root/'verification.json').read_text())
        cohorts[name]=json.loads((root/'input_manifest.json').read_text())
        with np.load(root/'test_reference.npz',allow_pickle=False) as f:y,groups=f['y'],f['groups']
        counts={}
        for r in rows:
            flat.append({'dataset':name,'seed':r['seed'],'backbone':r['backbone'],'method':r['method'],
                         'threshold':r['operating_point']['threshold'],**r['metrics']})
            folder=root/'runs'/f'seed{r["seed"]}'/r['backbone']
            with load_scores(folder/'test_scores.npz') as f:
                score=f['base' if r['method'].startswith('base_') else r['method']]
            _,c=group_counts(y,score,r['operating_point']['threshold'],groups)
            counts[r['backbone'],r['method'],r['seed']]=c
        for a,ma,b,mb,label in PAIRS:
            before=np.stack([counts[a,ma,s] for s in (42,43,44)])
            after=np.stack([counts[b,mb,s] for s in (42,43,44)])
            row={'dataset':name,'comparison':label,'before':a+'/'+ma,'after':b+'/'+mb,
                 **paired_interval(before,after)}
            if label=='primary':row.update(paired_permutation(before,after))
            comparisons.append(row)
        for seed in (42,43,44):
            for bone in ('kronos','random'):
                folder=root/'runs'/f'seed{seed}'/bone;r=json.loads((folder/'recipe.json').read_text())
                checkpoint=torch.load(folder/'compact_probe.pt',map_location='cpu',weights_only=True)
                state=checkpoint['state']
                alpha=torch.softmax(state['layer_logits'],0).tolist() if 'layer_logits' in state else None
                diagnostics.append({'dataset':name,'seed':seed,'backbone':bone,'selected_k':r['selected_k'],
                    'near_full_qualified':r['near_full_qualified'],'score_only_within_full_tolerance':r['score_only_within_full_tolerance'],
                    'full_validation_balanced_accuracy':r['validation_full_correctness']['balanced_accuracy'],
                    'score_validation_balanced_accuracy':r['validation_score_correctness']['balanced_accuracy'],
                    'compact_validation_balanced_accuracy':r['k_candidates'][-1]['validation_correctness']['balanced_accuracy'],
                    'selected_dimensions':r['selected_dimensions'],'layer_weights':alpha,
                    'meaning':'Predictive coordinates, not causal knobs; common score context retained.'})
    if len(records)!=84:raise ValueError('Expected84 full records')
    primary=[r for r in comparisons if r['comparison']=='primary']
    adjusted=holm([r['two_sided_p'] for r in primary])
    for row,p in zip(primary,adjusted):row['holm_adjusted_p']=p
    frame=pd.DataFrame(flat).sort_values(['dataset','backbone','method','seed']);frame.to_csv(output/'metrics.csv',index=False)
    summary=[]
    for (name,bone,method),group in frame.groupby(['dataset','backbone','method']):
        row={'dataset':name,'backbone':bone,'method':method,'seeds':len(group),
             'test_rows':int(group.evaluated.iloc[0]),'positives':int(group.positives.iloc[0])}
        for m in METRICS:row[m+'_mean']=float(group[m].mean());row[m+'_std']=float(group[m].std(ddof=0))
        summary.append(row)
    summary=pd.DataFrame(summary);summary.to_csv(output/'summary.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(output/'probe_diagnostics.csv',index=False)
    save_json(output/'runs.json',records);save_json(output/'paired_comparisons.json',comparisons)
    save_json(output/'probe_diagnostics.json',diagnostics);save_json(output/'verification.json',all_checks)
    save_json(output/'execution.json',executions);save_json(output/'cohorts.json',cohorts)
    primary_table=[]
    for name in DATASETS:
        def row(bone,method):return summary[(summary.dataset==name)&(summary.backbone==bone)&(summary.method==method)].iloc[0]
        before,after=row('kronos','base_pot'),row('kronos','compact_boundary')
        p=next(x for x in primary if x['dataset']==name)
        ap_delta=float(after.average_precision_mean-before.average_precision_mean)
        supported=p['delta_f1']>0 and p['ci_low']>0 and p['holm_adjusted_p']<.05
        finding=('F1增加且本轮组检验支持；AP同时增加' if ap_delta>=0 else '操作点F1增加且本轮组检验支持；AP下降') if supported else ('仅F1均值增加，稳定性证据不足' if p['delta_f1']>0 else 'F1退步' if p['delta_f1']<0 else 'F1未变')
        primary_table.append({'dataset':name,'before_f1':float(before.f1_mean),'after_f1':float(after.f1_mean),
             'before_ap':float(before.average_precision_mean),'after_ap':float(after.average_precision_mean),
             'delta_ap':ap_delta,'finding':finding,**{k:p[k] for k in ('delta_f1','ci_low','ci_high','two_sided_p','holm_adjusted_p','groups')}})
    pd.DataFrame(primary_table).to_csv(output/'before_after.csv',index=False);save_json(output/'primary_findings.json',primary_table)
    plot(summary,primary_table,output/'before_after.png')
    write_report(summary,primary_table,diagnostics,output,document,executions)
    print(pd.DataFrame(primary_table).to_string(index=False))


def plot(summary,primary,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5))
    methods=[('kronos','base_pot','Before: POT','#73899f'),('kronos','compact_boundary','After: compact KB','#2469a7'),
             ('kronos','score_boundary','Score-only control','#cc8f38')]
    for i,(bone,method,label,color) in enumerate(methods):
        s=summary[(summary.backbone==bone)&(summary.method==method)].set_index('dataset').loc[list(DATASETS)]
        ax.bar(np.arange(4)+(i-1)*.25,s.f1_mean*100,width=.24,yerr=s.f1_std*100,label=label,color=color,capsize=3)
    ax.set_xticks(np.arange(4),['Sapienza15S','SD stock','SD crypto','TabFormer'],rotation=15)
    ax.set_ylabel('Mean F1 (%) +/- seed population std');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    delta=np.array([r['delta_f1'] for r in primary])*100
    low=np.array([r['ci_low'] for r in primary])*100;high=np.array([r['ci_high'] for r in primary])*100
    bx.errorbar(np.arange(4),delta,yerr=[np.maximum(delta-low,0),np.maximum(high-delta,0)],fmt='o',capsize=4,color='#2469a7')
    bx.axhline(0,color='black',lw=.8);bx.set_xticks(np.arange(4),['Sapienza15S','SD stock','SD crypto','TabFormer'],rotation=15)
    bx.set_ylabel('After - before F1 (percentage points)');bx.set_title('Paired seed/group bootstrap 95% interval');bx.grid(axis='y',alpha=.2)
    fig.suptitle('KronosAD + supervised correctness boundary: retrospective paired comparison',fontsize=11)
    fig.tight_layout();fig.savefig(destination,dpi=180);plt.close(fig)


def write_report(summary,primary,diagnostics,output,document,executions):
    document.parent.mkdir(parents=True,exist_ok=True)
    link=Path(os.path.relpath(output.resolve(),document.parent.resolve())).as_posix()+'/'
    def get(name,bone,method):return summary[(summary.dataset==name)&(summary.backbone==bone)&(summary.method==method)].iloc[0]
    f=lambda v:f'{100*v:.2f}'
    lines=['# KronosAD 知识边界增强前后：配对实验结果','',
       '**本轮新增的是监督式正确性边界校正器；基础自编码器和POT仍不使用标签。结果不属于零标签增强，也不是原版OHLC预测器或激活旋钮的因果验证。**','',
       '四个用户指定任务，种子42/43/44，24次基础拟合、84条方法记录。所有方法均完整评价自然类别比例的历史留出测试集；全部配方、坐标、k和阈值先封存，再打开测试标签。测试集此前成绩已知，数据集也由历史对照选定，所以这是回顾性结果，不能声称全新前瞻验证。','',
       '## 增强前后','',
       '指标单位%；F1是三种子均值，括号为配对种子／整组bootstrap的增益95%区间，增益单位为百分点。p值对四个主比较作Holm修正。分组独立性仍是假设，尤其SD股票只有6条测试序列，不能用大量点数替代真实独立case。','',
       '| 数据 | 基础POT F1 | +紧凑KB F1 | F1增益 [95%区间] | 基础AP | +KB AP | Holm p | 判断 |',
       '| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |']
    for r in primary:
        lines.append(f'| {DISPLAY[r["dataset"]]} | {f(r["before_f1"])} | {f(r["after_f1"])} | {f(r["delta_f1"])} [{f(r["ci_low"])}, {f(r["ci_high"])}] | {f(r["before_ap"])} | {f(r["after_ap"])} | {r["holm_adjusted_p"]:.4g} | {r["finding"]} |')
    lines+=['','## 监督信息与隐藏表示的对照','','下表为F1 / AP（%，三种子均值）。验证集调阈值和分数边界也使用相同来源的验证／边界标签。若它们已取得同等改善，就不能把相对无监督POT的增益归因于隐藏表示或知识边界特异性。','',
        '| 数据 | 基础POT | 仅验证调阈值 | 分数边界 | 全隐藏CNN | 紧凑KAN主增强 | 随机骨干+紧凑KAN |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    variants=[('kronos','base_pot'),('kronos','base_validation_threshold'),('kronos','score_boundary'),('kronos','full_hidden_boundary'),('kronos','compact_boundary'),('random','compact_boundary')]
    for name in DATASETS:
        cells=[f'{f(get(name,b,m).f1_mean)} / {f(get(name,b,m).average_precision_mean)}' for b,m in variants]
        lines.append('| '+DISPLAY[name]+' | '+' | '.join(cells)+' |')
    lines+=['',f'![配对对照图]({link}before_after.png)','','## 主增强的详细指标','',
        '| 数据 | 测试数／正例 | Precision | Recall | F1 ± std | AP | ROC-AUC | FPR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in DATASETS:
        r=get(name,'kronos','compact_boundary')
        lines.append(f'| {DISPLAY[name]} | {int(r.test_rows):,} / {int(r.positives):,} | {f(r.precision_mean)} | {f(r.recall_mean)} | {f(r.f1_mean)} ± {f(r.f1_std)} | {f(r.average_precision_mean)} | {f(r.roc_auc_mean)} | {f(r.fpr_mean)} |')
    lines+=['','## 边界是否紧凑、是否具有特异性','',
       '| 数据 | 三种子的选定k | 满足近全维条件 | 分数对照已在同一容差内 |',
       '| --- | --- | --- | --- |']
    for name in DATASETS:
        d=sorted([r for r in diagnostics if r['dataset']==name and r['backbone']=='kronos'],key=lambda x:x['seed'])
        lines.append(f'| {DISPLAY[name]} | '+', '.join(str(r['selected_k']) for r in d)+' | '+', '.join(str(r['near_full_qualified']) for r in d)+' | '+', '.join(str(r['score_only_within_full_tolerance']) for r in d)+' |')
    lines+=['','k仅表示给定排序下、带公共分数上下文的预测坐标数量。输入本已有最多8维瓶颈；坐标编号和层权重不等于可解释金融概念，未做真实激活干预，不能称为因果knob。探针balanced accuracy/AP用于预测检测正确／错误，与异常类别AP不同。','',
       '## 协议、限制与证据','',
       '- [固定训练、分区与增强协议](knowledge_boundary_protocol_CN.md)。本轮从原校准集另划POT、边界训练和边界验证；POT只用专用子分区，所以新的before与2026-11-02数值可能不同。只比较本轮匹配的before/after。',
       '- 所有骨干、适配器、输入处理和POT在边界阶段冻结。监督用于预测c=1[基础判定==真值]及验证阈值；增强排序不是保证校准的异常后验概率，也不是LLM参考答案似然。',
       '- 小样本股票验证只有一条序列，阈值和坐标选择可能不稳定。SD原数据已经过出版者全段处理，真实case身份未知；TabFormer为合成交易，时间留出允许同一用户再次出现。Sapienza是作者起点块标签，不是完整操纵持续区间。',
       '- 区间来自2000次配对种子／整组bootstrap；主比较使用整组交换检验（组数<=17时穷举，其余4096次MonteCarlo），四个数据集作Holm修正。这依赖分组可交换／近似独立假设，不是对真实金融部署的保证。',
       '- 测试不平衡、不做point adjustment、不根据测试成绩重选方案。平均改善、排序AP改善、组检验支持、相对同监督对照的额外收益分别解释，保留所有退步和失败。',
       f'- [每种子全部指标与混淆矩阵]({link}metrics.csv) · [均值与标准差]({link}summary.csv) · [配对差异／区间／检验]({link}paired_comparisons.json)。',
       f'- [独立NumPy指标／阈值／检查点重放核验]({link}verification.json) · [数据分区与指纹]({link}cohorts.json) · [执行环境与源码版本]({link}execution.json) · [边界诊断]({link}probe_diagnostics.json)。',
       '- GitHub只发布聚合证据。完整行评分、标签、抽样索引和检查点保留在私有CQ下载结果中；旧数据、旧实验和其他项目任务不变。']
    document.write_text('\n'.join(lines)+'\n')
    english=['# Paired knowledge-boundary comparison','',
      'The frozen KronosAD autoencoder and POT are label-blind. The added correctness probes and validation operating points are supervised. This is retrospective evaluation on previously inspected historical test partitions, not prospective validation, native OHLC forecasting, or evidence of causal activation knobs.','',
      '| Task | Before F1 (%) | After F1 (%) | Delta (pp) | Before AP (%) | After AP (%) |',
      '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in primary:english.append(f'| {r["dataset"]} | {f(r["before_f1"])} | {f(r["after_f1"])} | {f(r["delta_f1"])} | {f(r["before_ap"])} | {f(r["after_ap"])} |')
    english+=['','All84 records and negative results are retained. Compare the compact correction against validation-only thresholding, the same-label score-only boundary, and the matched random backbone before attributing gains to hidden states or pretraining. Group uncertainty assumes approximate independent/exchangeable groups; the six-sequence stock test is particularly limited.']
    (output/'REPORT_EN.md').write_text('\n'.join(english)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--document',type=Path,required=True)
    a=p.parse_args();report(a.inputs,a.output,a.document)
