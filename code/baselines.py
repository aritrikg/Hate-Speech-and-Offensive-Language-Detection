import pandas as pd, numpy as np, json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support as prf, f1_score, confusion_matrix
d=pd.read_csv('labeled_data.csv')
d['t']=d.tweet.str.replace(r'@[A-Za-z0-9]+\s?','',regex=True)
res={}
for seed in range(5):
    tr,rest=train_test_split(d,train_size=18587,random_state=seed,stratify=d['class'])
    va,te=train_test_split(rest,test_size=1549,random_state=seed,stratify=rest['class'])
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    X=v.fit_transform(tr.t);Xt=v.transform(te.t)
    for n,m in [('Majority class',DummyClassifier()),('TF-IDF + LR',LogisticRegression(max_iter=3000)),
      ('TF-IDF + LR (balanced)',LogisticRegression(max_iter=3000,class_weight='balanced')),('TF-IDF + linear SVM',LinearSVC())]:
        p=m.fit(X,tr['class']).predict(Xt); y=te['class']
        P,R,F,S=prf(y,p,labels=[0,1,2],zero_division=0)
        res.setdefault(n,[]).append(dict(acc=accuracy_score(y,p),mf1=F.mean(),wf1=f1_score(y,p,average='weighted'),P=P,R=R,F=F,S=S,cm=confusion_matrix(y,p)))
for n,r in res.items():
    a=lambda k:(np.mean([x[k] for x in r],0),np.std([x[k] for x in r],0))
    print(n,{k:[np.round(z,4).tolist() for z in a(k)] for k in ['acc','mf1','wf1','P','R','F']}, r[0]['S'])
    print(sum(x['cm'] for x in r).tolist())
