from model import *

def melt_vectors(texts, ids, n, opts):
    v=TfidfVectorizer(sublinear_tf=True,min_df=3,dtype=np.float32,max_features=n,**opts)
    x=v.fit_transform([texts[i] for i in ids])
    return v,x

def text_models(B,G,Y,L,M,train):
    # All stacked scores for labeled training candidates are out of fold by conversation.
    rows=np.flatnonzero(train)
    n=len(G)
    group_recode={}
    ids=np.array([group_recode.setdefault((gi,j,h),len(group_recode)) for gi,(j,h,_,_,_) in zip(G,L)])
    pitch=np.bincount(ids,weights=Y)>0
    chat=np.bincount(G,weights=Y,minlength=len(M))>0
    # The longest full span gives one row per numeric anchor for message-level classification.
    glast=np.full(len(pitch),-1)
    for i, g in enumerate(ids):
        prev=glast[g]
        if prev==-1 or len(L[i][-1])>len(L[prev][-1]):
            glast[g]=i
    gfirst=np.full(len(chat),-1)
    gfirst[G]=np.arange(n)
    presets=[
        (0, {'analyzer':'char', 'ngram_range':(2,5)},170000,'exact',6),
        (0, {'token_pattern':r'(?u)[\w#@]+|[^\s\w]', 'ngram_range':(1,3)},90000,'exact',5),
        (1, {'analyzer':'char', 'ngram_range':(2,5)},150000,'exact',6),
        (2, {'analyzer':'char', 'ngram_range':(2,5)},175000,'anchor',8),
        (0, {'analyzer':'char', 'ngram_range':(2,5)},155000,'anchor',8),
        (3, {'analyzer':'char', 'ngram_range':(2,5)},130000,'anchor',5),
        (2, {'token_pattern':r'(?u)[\w#@]+|[^\s\w]', 'ngram_range':(1,3)},100000,'anchor',6),
        (4, {'analyzer':'char', 'ngram_range':(2,5)},120000,'chat',6),
        (5, {'analyzer':'char', 'ngram_range':(1,6)},100000,'exact',5),
        (6, {'analyzer':'char', 'ngram_range':(2,5)},120000,'anchor',5),
        (7, {'analyzer':'char', 'ngram_range':(1,6)},80000,'exact',5)
    ]
    outputs=[]
    # Build fold membership once across all candidate representations.
    folds=np.full(len(M),-1)
    uniq=np.unique(G[rows])
    rr=np.random.default_rng(411)
    folds[rr.permutation(uniq)]=np.arange(len(uniq))%5
    for col,opts,nf,objective,c in presets:
        if objective=='exact':
            base=np.arange(n)
            dest=np.arange(n)
            label=Y
        elif objective=='anchor':
            base=glast
            dest=ids
            label=pitch
        else:
            base=gfirst[gfirst>=0]
            idx=np.full(len(M),-1)
            idx[G[base]]=np.arange(len(base))
            dest=idx[G]
            label=chat[G[base]]
        cache=B[col]
        unique,index=np.unique(np.array([cache[i] for i in base],dtype=object),return_inverse=True)
        vectorizer=TfidfVectorizer(sublinear_tf=True,min_df=3,dtype=np.float32,max_features=nf,**opts)
        bag=vectorizer.fit_transform(unique)
        xf=bag[index]
        fx=folds[G[base]]
        oof=np.zeros(len(base),np.float32)
        for f in range(5):
            a=np.flatnonzero((fx>=0)&(fx!=f))
            b=np.flatnonzero(fx==f)
            mod=LogisticRegression(C=c,max_iter=200,tol=.0003)
            mod.fit(xf[a],label[a])
            oof[b]=mod.decision_function(xf[b])
        a=np.flatnonzero(fx>=0)
        b=np.flatnonzero(fx<0)
        mod=LogisticRegression(C=c,max_iter=200,tol=.0003)
        mod.fit(xf[a],label[a])
        oof[b]=mod.decision_function(xf[b])
        outputs.append(oof[dest])
        print('text',col,objective,xf.shape,flush=True)
    return np.column_stack(outputs),ids

def augment(X,P,G,ids):
    # Compare scores among alternative transcriptions of a span and across distinct offers.
    n=len(G)
    gc=np.bincount(ids)
    ps=[]
    for col in range(P.shape[1]):
        p=P[:,col]
        mx=np.full(len(gc),-np.inf)
        np.maximum.at(mx,ids,p)
        mean=np.bincount(ids,weights=p)/gc
        sx=np.full(G[-1]+1,-np.inf)
        np.maximum.at(sx,G,p)
        gg=np.zeros(len(gc),int);gg[ids]=G
        top=np.full(G[-1]+1,-np.inf)
        cnt=np.bincount(gg,weights=np.exp(np.clip(mx,-20,15)))
        mx2=np.full(G[-1]+1,-np.inf)
        nottop=mx<sx[gg]
        np.maximum.at(mx2,gg[nottop],mx[nottop])
        second=np.where(np.isfinite(mx2[G]),mx2[G],-14)
        ps.extend([mx[ids]-p,mean[ids]-p,sx[G]-p,p-second,np.log(np.maximum(cnt[G],1e-10))-p])
    return np.column_stack([X,P,*ps]).astype(np.float32)

def eval_model(scores, G, M, L, sel='val', th=None, quiet=False):
    idx=np.flatnonzero(np.asarray([m[0]==sel for m in M]))
    smax=np.full(len(M),-100.)
    np.maximum.at(smax,G,scores)
    best=np.full(len(M),-1)
    rank=np.flatnonzero(scores==smax[G])
    best[G[rank]]=rank
    pred={}; stats={}; thresholds={}
    for v in VERTS:
        vidx=[i for i in idx if M[i][2]==v]
        gold=np.array([M[i][3]!='NONE' for i in vidx])
        words=[L[best[i]][-1] if best[i]>=0 else 'NONE' for i in vidx]
        ok=np.array([p==M[i][3] and p!='NONE' for i,p in zip(vidx,words)])
        probs=smax[vidx]
        if th is None:
            out=[]
            for h in np.arange(.10,.651,.01):
                keep=probs>=h
                out.append((2*(ok&keep).sum()/max(1,gold.sum()+keep.sum()),h,(ok&keep).sum(),keep.sum(),gold.sum()))
            result=max(out,key=lambda a:(a[0],-abs(a[1]-.35)))
            a=result[1]
        else:
            a=th[v]
            keep=probs>=a
            result=(2*(ok&keep).sum()/max(1,gold.sum()+keep.sum()),a,(ok&keep).sum(),keep.sum(),gold.sum())
        stats[v]=result
        thresholds[v]=a
        for i,p in zip(vidx,words):pred[i]=p if smax[i]>=a else 'NONE'
    macro=np.mean([x[0] for x in stats.values()])
    if not quiet: print(f'{sel} F1 {macro:.6f}',stats,flush=True)
    return thresholds,pred,stats

def run(stage):
    X,D,B,G,M,Y,L,O=pickle.load(open('features.pkl','rb'))
    final=stage=='final'
    train_chat=np.array([m[0] in ('train','val') if final else m[0]=='train' for m in M])
    tr=train_chat[G]
    stem='final' if final else 'val'
    if os.path.exists(stem+'_linear.pkl'):
        P,ii=pickle.load(open(stem+'_linear.pkl','rb'))
    else:
        P,ii=text_models(B,G,Y,L,M,tr)
        pickle.dump((P,ii),open(stem+'_linear.pkl','wb'))
    Xp=augment(X,P,G,ii)
    import pandas as pd
    df=pd.DataFrame(Xp)
    for i in range(D.shape[1]):
        df[Xp.shape[1]+i]=D[:,i]
    catcols=list(range(Xp.shape[1],df.shape[1]))
    pred=[]
    # Distinct regularization/depth and a companion numerical-only model.
    settings=[(6,.060,1000,7,'cat'),(8,.052,1000,10,'cat'),(7,.052,1100,7,'num')]
    if final:
        chosen = json.load(open('selected_models.json', encoding='utf-8'))
        settings = [setting for setting in settings if f'{setting[0]}{setting[4]}' in chosen]
    val=np.array([m[0]=='val' for m in M])[G]
    for depth,lr,its,l2,mode in settings:
        key=f'{stem}_{depth}{mode}.npy'
        if os.path.exists(key):
            pred.append(np.load(key))
            continue
        model=CatBoostClassifier(iterations=its,depth=depth,learning_rate=lr,verbose=200,l2_leaf_reg=l2,
                                 thread_count=3,random_seed=233+depth,allow_writing_files=False,
                                 max_ctr_complexity=1,eval_metric='Logloss',one_hot_max_size=12)
        data=df if mode=='cat' else Xp
        kwargs={'cat_features':catcols} if mode=='cat' else {}
        if not final:kwargs['eval_set']=(data[val],Y[val]);kwargs['use_best_model']=False
        model.fit(data[tr],Y[tr],**kwargs)
        model.save_model(f'{stem}_{depth}{mode}.cbm')
        probability=model.predict_proba(data)[:,1]
        if not final:
            for stop in (400,700,its):
                ps=model.predict_proba(data,ntree_end=stop)[:,1]
                print(depth,mode,stop, end=' ',flush=True)
                eval_model(ps,G,M,L)
        np.save(key,probability)
        pred.append(probability)
        if not final:eval_model(np.mean(pred,axis=0),G,M,L)

if __name__=='__main__': run(sys.argv[1])
