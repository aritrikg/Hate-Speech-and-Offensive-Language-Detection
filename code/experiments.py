import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer as TV
from sklearn.linear_model import LogisticRegression as LR
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, recall_score, accuracy_score, precision_recall_curve, average_precision_score, confusion_matrix
d=pd.read_csv('labeled_data.csv')
MEN=r'@[A-Za-z0-9]+\s?'
d['t']=d.tweet.str.replace(MEN,'',regex=True)
full=d.tweet.str.replace(r'@\w+|https?://\S+|&#?\w+;|\bRT\b',' ',regex=True).str.lower()
votes=d[['hate_speech','offensive_language','neither']].values
d['un']=votes.max(1)==d['count'].values
print('AGREE',d.groupby('class').un.agg(['mean','sum','size']).to_dict('index'),d.un.mean())
d['len']=d.t.str.split().str.len()
print('LEN',d.groupby('class')['len'].describe().round(1).to_dict('index'))
def split(s):
    tr,rest=train_test_split(d,train_size=18587,random_state=s,stratify=d['class'])
    va,te=train_test_split(rest,test_size=1549,random_state=s,stratify=rest['class']); return tr,te
def run(text,vec,clf,frac=1.0,s=0):
    tr,te=split(s)
    if frac<1: tr,_=train_test_split(tr,train_size=frac,random_state=s,stratify=tr['class'])
    v=vec(); X=v.fit_transform(text.loc[tr.index]); Xt=v.transform(text.loc[te.index])
    m=clf().fit(X,tr['class']); return te,m.predict(Xt),m,Xt
def summ(text,vec,clf,frac=1.0):
    r=[]
    for s in range(5):
        te,p,_,_=run(text,vec,clf,frac,s)
        r.append([100*accuracy_score(te['class'],p),f1_score(te['class'],p,average='macro'),recall_score(te['class'],p,labels=[0],average=None)[0]])
    return np.mean(r,0),np.std(r,0)
word=lambda n: (lambda: TV(ngram_range=(1,n),min_df=2,sublinear_tf=True))
char=lambda: TV(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True)
bal=lambda: LR(max_iter=3000,class_weight='balanced'); svm=LinearSVC
for cn,c in [('LRbal',bal),('SVM',svm)]:
    for tn,t in [('raw',d.tweet),('mention',d.t),('full',full)]: print('PRE',cn,tn,*[a.round(3).tolist() for a in summ(t,word(2),c)])
    for vn,v in [('w1',word(1)),('w12',word(2)),('w13',word(3)),('c35',char)]: print('FEAT',cn,vn,*[a.round(3).tolist() for a in summ(d.t,v,c)])
fr=[.1,.25,.5,.75,1]; fig,ax=plt.subplots(figsize=(3.5,2.4))
for cn,c,mk in [('LR (balanced)',bal,'o'),('Linear SVM',svm,'s')]:
    r=[summ(d.t,word(2),c,f) for f in fr]; print('LC',cn,[x[0].round(3).tolist() for x in r])
    ax.errorbar([f*100 for f in fr],[x[0][1] for x in r],yerr=[x[1][1] for x in r],marker=mk,label=cn,capsize=2)
ax.set_xlabel('Training data used (%)');ax.set_ylabel('Test macro-F1');ax.legend(fontsize=7);fig.tight_layout();fig.savefig('../paper/figs/learning.pdf')
fig,ax=plt.subplots(figsize=(3.5,2.4))
ax.boxplot([d[d['class']==i]['len'] for i in range(3)],showfliers=False);ax.set_xticklabels(['Hate','Offensive','Neither']);ax.set_ylabel('Tokens per tweet');fig.tight_layout();fig.savefig('../paper/figs/length.pdf')
fig,axs=plt.subplots(1,2,figsize=(7,2.8))
pr,ax2=plt.subplots(figsize=(3.5,2.6))
for ax,(cn,c) in zip(axs,[('LR (balanced)',bal),('Linear SVM',svm)]):
    cm=0; ys=[];sc=[];ag={True:[[],[]],False:[[],[]]}
    for s in range(5):
        te,p,m,Xt=run(d.t,word(2),c,1,s); cm=cm+confusion_matrix(te['class'],p)
        ys+=list(te['class']==0); sc+=list(m.decision_function(Xt)[:,0])
        for u in ag: k=(te.un==u).values; ag[u][0]+=list(te['class'][k]); ag[u][1]+=list(p[k])
    for u,(y,p) in ag.items(): print('BYAG',cn,u,len(y),accuracy_score(y,p),f1_score(y,p,average='macro'),recall_score(y,p,labels=[0],average=None))
    n=cm/cm.sum(1,keepdims=True); ax.imshow(n,cmap='Blues',vmin=0,vmax=1);ax.set_title(cn,fontsize=9)
    L=['Hate','Off.','Neither'];ax.set_xticks(range(3),L);ax.set_yticks(range(3),L);ax.set_xlabel('Predicted');ax.set_ylabel('True')
    for i in range(3):
        for j in range(3): ax.text(j,i,f'{n[i,j]:.2f}',ha='center',va='center',color='white' if n[i,j]>.5 else 'black',fontsize=8)
    P,R,_=precision_recall_curve(ys,sc); apv=average_precision_score(ys,sc); print('AP',cn,apv); ax2.plot(R,P,label=f'{cn} (AP={apv:.2f})')
fig.tight_layout();fig.savefig('../paper/figs/cm.pdf')
ax2.set_xlabel('Recall (hate class)');ax2.set_ylabel('Precision');ax2.legend(fontsize=7);pr.tight_layout();pr.savefig('../paper/figs/pr.pdf')
