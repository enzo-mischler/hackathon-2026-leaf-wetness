import sys,time,warnings,pandas as pd,numpy as np,lightgbm as lgb; warnings.filterwarnings('ignore'); sys.path.insert(0,'src'); import features as F
t0=time.time(); st=F.read_stations('data/train'); ht=F.hourly_table(F.read_hourly('data/train'),st); ht=ht[~ht.station_id.str.startswith('97')&(ht.date>='2017-07')].reset_index(drop=True)
base=F.hourly_feature_names(ht); ids=ht.station_id.unique(); sea=F.sea_distance(st.latitude,st.longitude); sea=dict(zip(st.station_id,sea))
# simulation vectorisee : toutes les stations en parallele sur le rang horaire, M jeux de reglages
L=[g.index.values for _,g in ht.groupby('station_id',sort=False)]; T=max(map(len,L)); S=len(L)
def mat(v,f):
    A=np.full((T,S),f,np.float32)
    for j,ix in enumerate(L): A[:len(ix),j]=v[ix]
    return A
rr=mat(ht.rr.fillna(0).values,0); le=mat(ht.le_pm.fillna(0).values*3600/2.45e6,0); tp=mat(ht.i5.fillna(ht.t).fillna(10).values,10); vx=mat(ht.vx.fillna(3).values,3); D=np.array([sea[ht.station_id.iloc[ix[0]]] for ix in L],np.float32)
rng=np.random.RandomState(0); M=96
lu=lambda a,b:np.exp(rng.uniform(np.log(a),np.log(b),M)).astype(np.float32)
# v1 = jeu 0
Pm=dict(dry=lu(.0003,.006),dsalt=lu(.5,12),scale=lu(20,150),rion=lu(.03,.6),rsalt=lu(.1,2.5),dec=rng.uniform(0,1.2,M).astype(np.float32),rinse=lu(.05,2),cap=lu(.1,1),dew=lu(.3,3),wind=rng.uniform(0,1.5,M).astype(np.float32),evap=lu(.3,2))
for k,v in dict(dry=.0012,dsalt=10,scale=60,rion=.0225,rsalt=13.33,dec=.5,rinse=.5,cap=.4,dew=1,wind=0,evap=1).items(): Pm[k][0]=v
def sim(P):
    P={k:v[:,None] for k,v in P.items()}; n=len(P['dry']); salt=np.exp(-D[None]/P['scale']); q=np.full((n,S),.5,np.float32); w=np.zeros((n,S),np.float32); ev=np.zeros(S,np.float32); I=np.empty((T,n,S),np.float32); W=np.empty_like(I)
    for k in range(T):
        r=rr[k]; e=le[k]; ev=np.where(r>0,ev+r,0)
        q=(q+P['dry']*(1+P['dsalt']*salt)*(vx[k]/3)**P['wind']+r*P['rion']*(1+P['rsalt']*salt)/(1+ev/2)**P['dec'])*np.exp(-P['rinse']*r)
        w=np.minimum(w+r+P['dew']*np.maximum(-e,0),P['cap']); I[k]=q; W[k]=w; w=np.maximum(w-P['evap']*np.maximum(e,0),0)
    return I,W
tf=np.clip(1+.02*(tp-25),.2,None)*np.where(tp<0,np.exp(np.maximum(tp,-6)),1)
def flat(A): 
    o=np.empty(len(ht),np.float32)
    for j,ix in enumerate(L): o[ix]=A[:len(ix),j]
    return o
h=ht.h.values; phys=((ht.rr.fillna(0)>=.2)|(ht.u>=90)).values&np.isfinite(h)&(ht.date>='2018').values
sub=phys&(np.random.RandomState(1).rand(len(ht))<.3); sid=ht.station_id.values; Yj=h[sub]; sj=pd.factorize(sid[sub])[0]; nm=pd.factorize(sid[sub])[1]
# score d'un jeu : entropie croisee d'une regression logistique isotone par tranches (apprise globalement par station exclue ensuite)
def score(x):
    b=np.searchsorted(np.quantile(x,np.linspace(0,1,26)[1:-1]),x); C=np.zeros((S,25,2)); np.add.at(C,(sj,b,0),Yj); np.add.at(C,(sj,b,1),1-Yj); tot=C.sum(0); o=np.zeros(S)
    for s in range(S): c=tot-C[s]; p=(c[:,0]+1)/(c.sum(1)+2); o[s]=-(C[s,:,0]*np.log(p)+C[s,:,1]*np.log(1-p)).sum()/C[s].sum()
    return o
Z=[]
for a in range(0,M,8):
    I,W=sim({k:v[a:a+8] for k,v in Pm.items()})
    for m in range(I.shape[1]): Z.append(score(flat(np.log(I[:,m]*W[:,m]*tf+1e-4))[sub]))
    print(a,round(time.time()-t0),'s',flush=True)
Z=np.array(Z); print('v1',Z[0].mean().round(4),'humidite seule',score(ht.u.fillna(50).values[sub]).mean().round(4),'meilleurs',np.sort(Z.mean(1))[:5].round(4)); best=np.argsort(Z.mean(1))[:5]
for b in best: print({k:round(float(v[b]),4) for k,v in Pm.items()})
x0=(ht.date>='2018').values&np.isfinite(h); tr=np.random.RandomState(0).rand(len(ht))<.35
PR=dict(objective='cross_entropy',learning_rate=.1,n_estimators=150,num_leaves=63,min_child_samples=200,colsample_bytree=.7,subsample=.5,subsample_freq=1,verbose=-1,n_jobs=6)
cols3=lambda I,W:pd.DataFrame({'ion':flat(I),'film':flat(W),'G':flat(np.log(I*W*tf+1e-4))})
def ev(fold,X,seed):     # X : liste de tables par pli
    p=np.full(len(ht),np.nan)
    for k in range(5):
        A=pd.concat([ht[base],X[k]],axis=1) if X else ht[base]; a=x0&tr&(fold!=k); b=x0&(fold==k); p[b]=lgb.LGBMRegressor(**PR,random_state=seed).fit(A[a],h[a]).predict(A[b])
    q=pd.DataFrame({'s':sid[x0],'d':ht.date.values[x0],'p':np.clip(p[x0],0,1),'y':h[x0]}).groupby(['s','d']).sum().reset_index(); return (q.p-q.y).abs().groupby(q.s).mean()
s2=pd.factorize(sid)[1]; assert list(s2)==list(nm)
cache={}
def tab(m):
    if m not in cache: I,W=sim({k:v[[m]] for k,v in Pm.items()}); cache[m]=cols3(I[:,0],W[:,0])
    return cache[m]
for sd in (3,11,12):
    f=dict(zip(np.random.RandomState(sd).permutation(s2),np.arange(99)%5)); fold=np.array([f[i] for i in s2])[pd.factorize(sid)[0]]; fs=np.array([f[i] for i in s2])
    R=ev(fold,None,sd); rk=[np.argsort(Z[:,fs!=k].mean(1)) for k in range(5)]
    for n,X in (('v1',[tab(0)]*5),('calibre (meilleur jeu)',[tab(rk[k][0]) for k in range(5)]),('3 simulateurs calibres',[pd.concat([tab(j).add_suffix(str(i)) for i,j in enumerate(rk[k][:3])],axis=1) for k in range(5)]),('v1 + calibre',[pd.concat([tab(0),tab(rk[k][0]).add_suffix('c')],axis=1) for k in range(5)])):
        e=ev(fold,X,sd)-R; print(f'decoupage {sd} {n:26s} {e.mean():+.4f} ± {e.std()/S**.5:.4f} ({(e<0).sum()}/35)',round(time.time()-t0),'s',flush=True)
