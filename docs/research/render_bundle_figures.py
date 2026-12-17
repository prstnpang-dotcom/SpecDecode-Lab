from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
P=Path(r'D:\AI-Projects\SpecDecode-Lab\output\research-bundle-20261128')
font=FontProperties(fname=r'C:\Windows\Fonts\simhei.ttf')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':200})
colors=['#346B8B','#CB8743','#4B8970']
def read(n):
 with (P/'evidence'/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(fig,n):
 fig.tight_layout(pad=1.5);fig.savefig(P/'figures'/f'fig{n}.png',facecolor='white');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3)); vals=[24,26,5]
ax.barh(['显示精度一致','另在预设容差内','超出容差'],vals,color=[colors[2],colors[0],colors[1]])
for i,v in enumerate(vals):ax.text(v+.3,i,str(v),va='center')
ax.set(xlabel='表格单元数（合计55）',xlim=(0,31));save(fig,1)
a=read('a_coverage.csv');g=['Overall','G1','G2','G3','G4','G5'];x=np.arange(6)
fig,ax=plt.subplots(figsize=(8,3.5))
for j,(co,label) in enumerate([('source','源端留出'),('external','外部队列')]):
 rr=[next(r for r in a if r['cohort']==co and r['method']=='GC-FCP-250' and r['group']==h) for h in g]
 ax.bar(x+(j-.5)*.36,[float(r['coverage'])*100 for r in rr],.36,label=label,color=colors[j])
ax.axhline(90,color='#777',ls='--',lw=1);ax.set(xticks=x,xticklabels=['总体']+g[1:],ylabel='覆盖率（%）',ylim=(0,105));ax.legend(frameon=False,ncol=2);save(fig,2)
methods=['local_split_cp','source_plus_correction','penalized']; labels=['本地CP','B统一修正','C分组修正']
t=read('table3_target_128.csv'); rr=[next(r for r in t if r['method']==m and r['group']=='Overall') for m in methods]
fig,axs=plt.subplots(1,3,figsize=(10,3.4))
for ax,key,mult,title in zip(axs,['coverage','set_size','mean_repeated_gap'],[100,1,100],['总体覆盖（%）','平均候选类别数','最弱组缺口（百分点）']):
 vals=[float(r[key])*mult for r in rr];ax.bar(range(3),vals,color=colors)
 ax.set(xticks=range(3),xticklabels=['本地','B','C'],title=title,ylim=(0,max(vals)*1.18))
 for i,v in enumerate(vals):ax.text(i,v+max(vals)*.02,f'{v:.2f}',ha='center',fontsize=9)
save(fig,3)
b=read('c_budget_summary.csv');fig,axs=plt.subplots(1,2,figsize=(9,3.5))
for m,label,col in zip(methods,labels,colors):
 rr=sorted([r for r in b if r['method']==m and r['group']=='Overall'],key=lambda r:int(r['budget']))
 for ax,key,mult in zip(axs,['set_size','mean_repeated_gap'],[1,100]):ax.plot([int(r['budget']) for r in rr],[float(r[key])*mult for r in rr],'-o',label=label,color=col)
for ax,title in zip(axs,['平均候选类别数','最弱组缺口（百分点）']):ax.set(xlabel='目标标签总预算',ylabel=title,xticks=[32,64,128,256]);ax.legend(frameon=False,fontsize=8)
save(fig,4)
s=read('s_mechanism_contrasts.csv');fig,ax=plt.subplots(figsize=(8,3.4));lab=[];v=[];e=[]
for co,me in [('balanced','rare_positive'),('imbalanced','rare_positive'),('balanced','rare_negative'),('imbalanced','rare_negative')]:
 r=next(r for r in s if r['composition']==co and r['mechanism']==me);lab.append(('均衡' if co=='balanced' else '稀有组5%')+' / '+('正向' if me=='rare_positive' else '反向'));v.append(float(r['mean_difference'])*100);e.append(float(r['mcse'])*100)
ax.bar(range(4),v,yerr=e,color=[colors[0],colors[2],colors[0],colors[2]],capsize=4);ax.axhline(0,color='#777',lw=.8);ax.set(xticks=range(4),xticklabels=lab,ylabel='相对参考的改善变化（百分点）');save(fig,5)
d=read('review_summary.csv');rr=[next(r for r in d if r['method']=='penalized' and r['policy']==p) for p in ['singleton','confidence','random_expected']]
fig,axs=plt.subplots(1,2,figsize=(9,3.4))
for ax,key,mult,title in zip(axs,['captured','missed_per1000'],[100,1],['原始错误捕获率（%）','每千图块未入队错误']):
 vals=[float(r[key])*mult for r in rr];ax.bar(range(3),vals,color=colors);ax.set(xticks=range(3),xticklabels=['集合规则','置信度','随机期望'],ylabel=title,ylim=(0,max(vals)*1.2))
 for i,v in enumerate(vals):ax.text(i,v+max(vals)*.025,f'{v:.2f}',ha='center',fontsize=9)
save(fig,6)
e=read('risk_summary.csv');rr=[next(r for r in e if r['method']==m) for m in methods];v=np.array([float(r['probability'])*100 for r in rr]);lo=v-np.array([float(r['MC_lower'])*100 for r in rr]);hi=np.array([float(r['MC_upper'])*100 for r in rr])-v
fig,ax=plt.subplots(figsize=(8,3.3));ax.bar(range(3),v,yerr=[lo,hi],color=colors,capsize=5)
for i,r in enumerate(rr):ax.text(i,float(r['MC_upper'])*100+2,f"{r['events']}/500",ha='center')
ax.set(xticks=range(3),xticklabels=labels,ylabel='至少一组低于88%的抽样比例（%）',ylim=(0,75));save(fig,7)
print('7 figures generated from retained CSVs and reproduction counts')
