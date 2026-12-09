from train import *
x,d,b,g,m,y,l,o=pickle.load(open('features.pkl','rb'))
configs=[
    ('depth-6',{'6cat':1.0}),
    ('numerical',{'7num':1.0}),
    ('depth-6 + numerical',{'6cat':0.65,'7num':0.35}),
    ('all models',{'6cat':0.55,'8cat':0.2,'7num':0.25}),
]
results=[]
for name,weights in configs:
    if not all(os.path.exists(f'val_{k}.npy') for k in weights):continue
    scores=sum(np.load(f'val_{k}.npy')*w for k,w in weights.items())
    t,p,stats=eval_model(scores,g,m,l,quiet=True)
    robust=np.zeros(len(VERTS))
    for delta in np.linspace(-.04,.04,9):
        _,_,st=eval_model(scores,g,m,l,th={v:t[v]+delta for v in VERTS},quiet=True)
        for i,v in enumerate(VERTS):robust[i]+=st[v][0]/9
    f=np.mean([v[0] for v in stats.values()])
    score=f*.45+robust.mean()*.55
    print(name,round(score,6),round(f,6),{v:(round(stats[v][0],5),round(float(t[v]),2)) for v in VERTS})
    results.append((score,name,weights,t,stats))
score,name,weights,t,stats=max(results,key=lambda r:r[0])
print('Preferred',name,weights,flush=True)
with open('selected_models.json', 'w', encoding='utf-8') as f:
    json.dump(weights, f, indent=2)
if len(sys.argv)>1 and sys.argv[1]=='write':
    if not all(os.path.exists(f'final_{k}.npy') for k in weights):sys.exit(2)
    scores=sum(np.load(f'final_{k}.npy')*w for k,w in weights.items())
    _,p,_=eval_model(scores,g,m,l,sel='test',th=t,quiet=True)
    temp='.answer.csv.tmp'
    with open(temp,'w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('chat_id','target_price'))
        writer.writerows((m[i][1],p[i]) for i in sorted(p))
    os.replace(temp,'answer.csv')
