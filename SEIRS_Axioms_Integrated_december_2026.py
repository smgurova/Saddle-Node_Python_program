"""Unified Python edition of SEIRS_Axioms_Integrated.m, experiments 6.1–6.14.
Run: python SEIRS_Axioms_Integrated.py --profile quick
Exact SSA accelerated by Numba; no tau-leaping. All densities use original time units.
"""
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, replace, asdict
import json
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.io import savemat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numba import njit

@dataclass(frozen=True)
class Params:
    K:int=500
    r:float=.5
    sigma:float=.25
    gamma:float=.15
    zeta:float=.02
    d1:float=.030; d2:float=.025; d3:float=.030; d4:float=.030; d5:float=.100
    m1:float=.020; m2:float=.015; m3:float=.010; m4:float=.010; m5:float=.200
    c:float=.040
    q1bar:float=.50; q2bar:float=.40; q3bar:float=.80; q4bar:float=.30
    betaBar:float=2.
    def vector(self): return np.array(list(asdict(self).values()),float)

NU=np.array([[1,0,0,0,0],[-1,0,0,0,0],[-1,1,0,0,0],[0,-1,1,0,0],[0,0,-1,1,0],[1,0,0,-1,0],[-1,0,0,0,0],[0,-1,0,0,0],[0,0,-1,0,0],[0,0,0,-1,0],[0,0,0,0,-1],[-1,0,0,0,0],[0,-1,0,0,0],[0,0,-1,0,0],[0,0,0,-1,0],[0,0,0,0,-1],[0,0,-1,0,0],[-1,0,0,0,1],[0,-1,0,0,1],[0,0,-1,0,1],[0,0,0,-1,1]],dtype=np.int64)

@njit(cache=True)
def rates(v,x):
    K,r,sig,gam,z,d1,d2,d3,d4,d5,m1,m2,m3,m4,m5,c,q1,q2,q3,q4,beta=v
    S,E,I,R,P=x; N=S+E+I+R
    return np.array([r*S,r*S*N/K,beta*S*I/K,sig*E,gam*I,z*R,d1*S,d2*E,d3*I,d4*R,d5*P,m1*S,m2*E,m3*I,m4*R,m5*P,c*I,q1*S*P/K,q2*E*P/K,q3*I*P/K,q4*R*P/K])

@njit(cache=True)
def ssa(v,X,T,grid,B,seed,maxevents=2000000,stop_hit=False):
    """Exact direct method, right-continuous grid, event-wise peaks and hitting times."""
    np.random.seed(seed); x=X.copy(); t=0.; te=np.inf; hit=False; peak=x[2]; jg=0
    trajectory=np.empty((len(grid),5),np.int64)
    if x[1]+x[2]==0: te=0.
    hit=x[1]+x[2]>=B
    for j in range(maxevents):
        if stop_hit and (hit or np.isfinite(te)): break
        a=rates(v,x); total=a.sum()
        if not np.isfinite(total) or np.any(a<0): raise ValueError('Invalid propensity')
        if total<=0: break
        tn=t-np.log(max(np.random.random(),1e-300))/total
        if tn>T: break
        while jg<len(grid) and grid[jg]<tn:
            trajectory[jg]=x; jg+=1
        u=np.random.random()*total; cum=0.; idx=20
        for k in range(21):
            cum+=a[k]
            if u<cum: idx=k; break
        x=x+NU[idx]; t=tn
        if np.any(x<0): raise ValueError('Negative state')
        peak=max(peak,x[2]); hit=hit or x[1]+x[2]>=B
        if x[1]+x[2]==0 and not np.isfinite(te): te=t
    else: raise RuntimeError('Event cap reached; increase maxevents')
    while jg<len(grid): trajectory[jg]=x; jg+=1
    return trajectory,te,hit,peak,x

def dfe(p):
    s=(p.d5+p.m5)/p.q1bar; q=(p.r*(1-s)-p.d1-p.m1)/p.q1bar
    if not 0<s<1 or q<=0: raise ValueError('No positive DFE')
    a=p.sigma+p.d2+p.m2+p.q2bar*q; b=p.gamma+p.d3+p.m3+p.c+p.q3bar*q
    bc=a*b/(p.sigma*s); return s,q,p.betaBar/bc,bc

def rhs(t,x,p):
    s,e,i,r,q=x; n=s+e+i+r
    return np.array([p.r*s*(1-n)-p.betaBar*s*i-p.q1bar*s*q-(p.d1+p.m1)*s+p.zeta*r,p.betaBar*s*i-(p.q2bar*q+p.sigma+p.d2+p.m2)*e,p.sigma*e-(p.gamma+p.q3bar*q+p.d3+p.m3+p.c)*i,p.gamma*i-(p.q4bar*q+p.d4+p.m4+p.zeta)*r,q*(p.q1bar*s+p.q2bar*e+p.q3bar*i+p.q4bar*r-p.d5-p.m5)])

def jac(x,p):
    s,e,i,r,q=x; n=s+e+i+r; b=p.betaBar; a=p.r
    return np.array([[a*(1-n-s)-b*i-p.q1bar*q-p.d1-p.m1,-a*s,-(a+b)*s,-a*s+p.zeta,-p.q1bar*s],[b*i,-p.q2bar*q-p.sigma-p.d2-p.m2,b*s,0,-p.q2bar*e],[0,p.sigma,-p.gamma-p.q3bar*q-p.d3-p.m3-p.c,0,-p.q3bar*i],[0,0,p.gamma,-p.q4bar*q-p.d4-p.m4-p.zeta,-p.q4bar*r],[p.q1bar*q,p.q2bar*q,p.q3bar*q,p.q4bar*q,p.q1bar*s+p.q2bar*e+p.q3bar*i+p.q4bar*r-p.d5-p.m5]])

def lead(x,p): return np.linalg.eigvals(jac(x,p)).real.max()
def ode(p,X,grid):
    sol=solve_ivp(rhs,(0,float(grid[-1])),np.asarray(X)/p.K,args=(p,),t_eval=grid,rtol=1e-8,atol=1e-10,max_step=.5)
    if not sol.success or sol.y.min() < -1e-7: raise RuntimeError(sol.message)
    return sol.y.T

def rnd(x): return int(np.floor(x+.5))
def initial(p,f,rare=False):
    s,q,_,_=dfe(p); Y=max(2,rnd(f*p.K)); E=rnd(2*Y/3); I=Y-E
    if rare: E=max(1,E); I=max(1,I)
    return np.array([max(0,rnd(s*p.K)-E-I),E,I,0,rnd(q*p.K)],np.int64)
def threshold(X):
    Y=X[1]+X[2]; return int(max(np.ceil(2*Y),np.ceil(Y+3*np.sqrt(max(Y,1))),np.ceil(.1*X[:4].sum())))

def branch(p,np_):
    s0,p0,_,_=dfe(p); rows=[]
    for q in np.linspace(1e-7,1.05*p0,np_):
        AE=(p.gamma+p.q3bar*q+p.d3+p.m3+p.c)/p.sigma; AR=p.gamma/(p.q4bar*q+p.d4+p.m4+p.zeta)
        C=(p.q2bar*AE+p.q3bar+p.q4bar*AR)/p.q1bar; L0=1-s0; L1=C-AE-1-AR; M=p.q1bar*q+p.d1+p.m1; DE=p.q2bar*q+p.sigma+p.d2+p.m2
        coeff=[-p.r*C*L1,p.r*(s0*L1-C*L0)+M*C-DE*AE+p.zeta*AR,p.r*s0*L0-M*s0]
        if abs(coeff[0])<1e-12: coeff=coeff[1:]
        for root in np.roots(coeff):
            if abs(root.imag)>1e-9: continue
            i=float(root.real); x=np.array([s0-C*i,AE*i,i,AR*i,q])
            if i<=1e-10 or min(x)<=0: continue
            beta=DE*AE/x[0]; pb=replace(p,betaBar=beta); l=lead(x,pb)
            rows.append([beta,*x,l,l< -1e-7,np.linalg.norm(rhs(0,x,pb),np.inf)])
    return pd.DataFrame(rows,columns=['Beta','S','E','I','R','P','MaxRealEigenvalue','Stable','Residual']).sort_values(['Beta','I']).reset_index(drop=True)

def normal_form(p):
    s,q,_,bc=dfe(p); p=replace(p,betaBar=bc); a=p.sigma+p.d2+p.m2+p.q2bar*q; b=p.gamma+p.d3+p.m3+p.c+p.q3bar*q
    we=b/p.sigma; wr=p.gamma/(p.zeta+p.d4+p.m4+p.q4bar*q); ws=-(p.q2bar*we+p.q3bar+p.q4bar*wr)/p.q1bar; wp=(-p.r*(ws+we+1+wr)-bc+p.zeta*wr/s)/p.q1bar
    w=np.array([ws,we,1,wr,wp]); v=np.array([0,p.sigma/(a+b),a/(a+b),0,0]); J=jac([s,0,0,0,q],p)
    ew=np.linalg.norm(J@w,np.inf); ev=np.linalg.norm(v@J,np.inf); assert max(ew,ev,abs(v@w-1))<1e-8
    A=2*v[1]*(bc*ws-p.q2bar*we*wp)-2*v[2]*p.q3bar*wp; B=v[1]*s
    return A,B,ew,ev

def branching(p):
    _,q,R0,_=dfe(p); a=p.sigma+p.d2+p.m2+p.q2bar*q; qi=min(1,1/R0) if R0>0 else 1; return 1-p.sigma/a*(1-qi),qi

def wilson(x,n):
    z=1.95996398454005; p=x/n; d=1+z*z/n; m=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,m-h),min(1,m+h)

def km(tau,T):
    event=np.isfinite(tau)&(tau<=T); obs=np.where(event,tau,T); times=[0.]; surv=[1.]; lo=[1.]; hi=[1.]; S=1.; G=0.
    for t in np.unique(obs[event]):
        n=np.sum(obs>=t); d=np.sum(event&(obs==t)); S*=1-d/n
        if n>d: G+=d/(n*(n-d))
        if 0<S<1 and G>0:
            theta=np.log(-np.log(S)); se=np.sqrt(G)/abs(np.log(S)); l=np.exp(-np.exp(theta+1.95996398454*se)); u=np.exp(-np.exp(theta-1.95996398454*se))
        else: l=u=S
        times.append(t); surv.append(S); lo.append(l); hi.append(u)
    if times[-1]<T: times.append(T); surv.append(S); lo.append(lo[-1]); hi.append(hi[-1])
    t=np.array(times); S=np.array(surv); med=t[np.flatnonzero(S<=.5)[0]] if np.any(S<=.5) else np.nan
    return dict(time=t,survival=S,lower=np.array(lo),upper=np.array(hi),Median=med,RMST=np.sum(S[:-1]*np.diff(t)))

def mc(p,X,grid,M,B,rng,maxevents):
    paths=np.empty((M,len(grid),5),np.int64); tau=np.empty(M); hits=np.empty(M,bool); peaks=np.empty(M); finals=np.empty((M,5),int)
    for j in range(M): paths[j],tau[j],hits[j],peaks[j],finals[j]=ssa(p.vector(),X,grid[-1],grid,B,int(rng.integers(0,2**32-1)),maxevents)
    alive=paths[:,:,1:3].sum(2)>0; n=alive.sum(0); conditional=np.divide((paths*alive[:,:,None]).sum(0),n[:,None],out=np.full((len(grid),5),np.nan),where=n[:,None]>0)
    ext=np.isfinite(tau)&(tau<=grid[-1]); k=km(tau,grid[-1]); l,u=wilson(ext.sum(),M); ol,ou=wilson(hits.sum(),M)
    return dict(Pext=ext.mean(),Pext_L95=l,Pext_U95=u,Poutbreak=hits.mean(),Poutbreak_L95=ol,Poutbreak_U95=ou,RMST=k['RMST'],ConditionalMeanExtinction=tau[ext].mean() if ext.any() else np.nan,MeanPeakI=peaks.mean()/p.K,KM=k,meanTrajectory=paths.mean(0)/p.K,conditionalMean=conditional/p.K,nSurviving=n,finalStates=finals,extinctionTimes=tau,extinct=ext,peakI=peaks,samples=paths[:10],nRuns=M)

METRICS=['Pext','Pext_L95','Pext_U95','Poutbreak','Poutbreak_L95','Poutbreak_U95','RMST','ConditionalMeanExtinction','MeanPeakI']
def metrics(r): return {k:r[k] for k in METRICS}

class Output:
    def __init__(self,out): self.out=out; out.mkdir(parents=True,exist_ok=True); self.tables={}
    def table(self,name,rows):
        df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows); self.tables[name]=df
        df.to_excel(self.out/(name+'.xlsx'),index=False); msg=f'\n{name}\n{df.to_string(index=False,max_rows=20)}\n'; print(msg,flush=True)
        with (self.out/'run_log.txt').open('a',encoding='utf-8') as f: f.write(msg)
        return df
    def fig(self,name,fig):
        fig.tight_layout(); fig.savefig(self.out/(name+'.png'),dpi=300); fig.savefig(self.out/(name+'.pdf')); plt.close(fig)
    def finish(self,raw):
        data={k:{c:np.asarray(v[c].astype(str),dtype=object) if v[c].dtype==object else v[c].to_numpy() for c in v.columns} for k,v in self.tables.items()}; data.update(raw)
        savemat(self.out/'SEIRS_all_results.mat',data,long_field_names=True,do_compression=True)

def plot_prob(ax,df,x,key):
    y=df[key].to_numpy(); ax.errorbar(df[x],y,yerr=[np.maximum(0,y-df[key+'_L95']),np.maximum(0,df[key+'_U95']-y)],fmt='o-'); ax.set(xlabel=x,ylabel=key,ylim=(0,1.03)); ax.grid(alpha=.25)

def deterministic_additions(p, out, ngrid=31):
    """6.13 basin slice and 6.14 review plots; baseline kinetics only."""
    from scipy.optimize import brentq
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    s,pr,_,bc=dfe(p); ref=Params()
    assert all(abs(getattr(p,k)-getattr(ref,k))<1e-14 for k in asdict(ref) if k not in ('K','betaBar'))
    beta=(1.24542555146+bc)/2; pb=replace(p,betaBar=beta)
    def reconstruct(q):
        A=pb.sigma+pb.d2+pb.m2+pb.q2bar*q; B=pb.gamma+pb.d3+pb.m3+pb.c+pb.q3bar*q; C=pb.zeta+pb.d4+pb.m4+pb.q4bar*q
        ss=A*B/(pb.sigma*beta); D=pb.q2bar*B/pb.sigma+pb.q3bar+pb.q4bar*pb.gamma/C; ii=(pb.d5+pb.m5-pb.q1bar*ss)/D
        return np.array([ss,B*ii/pb.sigma,ii,pb.gamma*ii/C,q])
    def G(q): return rhs(0,reconstruct(q),pb)[0]
    qg=np.linspace(1e-7,pr,2001); roots=[]
    for a,b in zip(qg[:-1],qg[1:]):
        if G(a)*G(b)<0:
            x=reconstruct(brentq(G,a,b,xtol=1e-14))
            if min(x)>0 and np.linalg.norm(rhs(0,x,pb),np.inf)<1e-10: roots.append(x)
    assert len(roots)==2; roots.sort(key=lambda x:x[2]); low,high=roots
    d=np.array([s,0,0,0,pr]); assert lead(d,pb)<0 and lead(low,pb)>0 and lead(high,pb)<0
    out.table('Table_6_13_equilibria',[dict(State=name,Beta=beta,R0=beta/bc,S=x[0],E=x[1],I=x[2],R=x[3],P=x[4],SpectralAbscissa=lead(x,pb),Residual=np.linalg.norm(rhs(0,x,pb),np.inf)) for name,x in [('DFE',d),('Saddle',low),('Endemic',high)]])
    T=4000.; check=3500.; tol=1e-5; dtol=1e-7
    (out.out/'configuration_additions.json').write_text(json.dumps(dict(mode='deterministic_additions',parameters=asdict(p),grid_size=ngrid,grid_min=0,grid_max=.15,initial_state='s_D-e0-i0,e0,i0,0,p_D',beta_SN_reference=1.24542555146,beta_c=bc,T=T,check_time=check,solver='LSODA',rtol=1e-9,atol=1e-11,max_step=10,distance_tolerance=tol,drift_tolerance=dtol),indent=2))
    grid=np.linspace(0,.15,ngrid); codes=np.zeros((ngrid,ngrid),int); rows=[]
    def integrate(x,tt):
        sol=solve_ivp(rhs,(0,T),x,args=(pb,),method='LSODA',t_eval=tt,rtol=1e-9,atol=1e-11,max_step=10.)
        if not sol.success or sol.y.min() < -1e-7: raise RuntimeError(sol.message)
        return sol.y.T
    for j,i0 in enumerate(grid):
        for k,e0 in enumerate(grid):
            x=np.array([s-e0-i0,e0,i0,0,pr]); Y=integrate(x,[check,T]); dist=[max(np.linalg.norm(y-target,np.inf) for y in Y) for target in (d,high)]; drift=max(np.linalg.norm(rhs(0,y,pb),np.inf) for y in Y)
            code=1 if dist[0]<=tol and drift<=dtol else 2 if dist[1]<=tol and drift<=dtol else 0
            codes[j,k]=code; rows.append(dict(E0=e0,I0=i0,S0=x[0],Rinitial=0,P0=pr,Beta=beta,Horizon=T,Code=code,DistDFE=dist[0],DistEndemic=dist[1],MaxDrift=drift,FinalS=Y[-1,0],FinalE=Y[-1,1],FinalI=Y[-1,2],FinalR=Y[-1,3],FinalP=Y[-1,4]))
    df=out.table('Table_6_13_basin_grid',rows)
    out.table('Table_6_13_basin_summary',[dict(Beta=beta,R0=beta/bc,GridSize=ngrid,Points=len(df),DFE=int((codes==1).sum()),Endemic=int((codes==2).sum()),Unresolved=int((codes==0).sum()),Horizon=T,CheckTime=check,DistanceTolerance=tol,DriftTolerance=dtol)])
    cmap=ListedColormap(['#b5b5b5','#4476a8','#d6a245']); norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
    f,ax=plt.subplots(figsize=(6.6,5.5)); ax.pcolormesh(grid,grid,codes,cmap=cmap,norm=norm,shading='nearest'); ax.set(xlabel='Initial exposed density e(0)',ylabel='Initial infectious density i(0)',title=f'Numerical basin slice: R0 = {beta/bc:.6f}',xlim=(0,.15),ylim=(0,.15)); ax.legend(handles=[Patch(color=cmap(c),label=l) for c,l in [(1,'DFE'),(2,'Endemic'),(0,'Unresolved')]],loc='upper right'); out.fig('Figure_6_13_basin_slice',f)
    tt=np.linspace(0,T,1001); ts=[]
    for code,label,target in [(1,'DFE',.01),(2,'Endemic',.13)]:
        a=df[df.Code==code]; assert len(a); row=a.loc[((a.E0-target)**2+(a.I0-target)**2).idxmin()]; Y=integrate(np.array([row.S0,row.E0,row.I0,0,pr]),tt)
        for t,y in zip(tt,Y): ts.append(dict(Class=label,Time=t,E0=row.E0,I0=row.I0,S=y[0],E=y[1],I=y[2],R=y[3],P=y[4],EI=y[1]+y[2]))
    out.table('Table_6_13_trajectories',ts)
    zs=1381063/15427400; rows=[]
    for z in np.sort(np.unique(np.r_[np.linspace(0,.12,241),zs])):
        pp=replace(p,q3bar=1.,zeta=float(z)); a,b,*_=normal_form(pp); exact=(1381063-15427400*z)/(352500*(100*z+13)); assert abs(a-exact)<1e-10
        rows.append(dict(Zeta=z,ACM_Analytical=exact,ACM_Eigenvectors=a,BCM=b,BetaC=dfe(pp)[3]))
    out.table('Table_6_14_analytic_direction',rows)
    ratios=[.85,.998,1.,1.002,1.2]; yy=[lead(d,replace(p,betaBar=r*bc)) for r in ratios]; out.table('Table_6_14_spectral_review',[dict(R0=r,SpectralAbscissa=y) for r,y in zip(ratios,yy)])

    br=branch(p,6000); vals=[int(br.Stable.sum()),int((~br.Stable).sum())]; out.table('Table_6_14_branch_counts',[dict(Category=c,Count=v) for c,v in zip(['Stable','Unstable or near-neutral'],vals)])

    ac=np.array([normal_form(replace(p,zeta=float(z),q3bar=float(q)))[0] for z in np.linspace(0,.12,9) for q in np.linspace(.3,1.3,11)]); vals=[int((ac>0).sum()),int((ac<0).sum()),int((ac==0).sum())]; out.table('Table_6_14_direction_counts',[dict(Category=c,Count=v) for c,v in zip(['Backward','Forward','Zero'],vals)])
    plot_review_figures(out.tables,out)


REVIEW_TABLES=['Table_6_13_trajectories','Table_6_13_equilibria','Table_6_14_analytic_direction',
               'Table_6_14_spectral_review','Table_6_14_branch_counts','Table_6_14_direction_counts']

def plot_review_figures(tables,out):
    """Publication plots; all numerical values read from the computed tables."""
    blue='#1752b3'; red='#c71f29'; green='#147a45'; gray='#404040'; gold='#eda633'
    def style(ax):
        ax.tick_params(axis='both',labelsize=13,width=1.6,length=5,direction='out')
        for label in ax.get_xticklabels()+ax.get_yticklabels(): label.set_fontweight('bold')
        for spine in ax.spines.values(): spine.set_linewidth(1.7)
        ax.xaxis.label.set_fontsize(14); ax.xaxis.label.set_fontweight('bold')
        ax.yaxis.label.set_fontsize(14); ax.yaxis.label.set_fontweight('bold')
        ax.title.set_fontsize(16); ax.title.set_fontweight('bold')
        ax.grid(alpha=.22); ax.set_axisbelow(True)
    def legend(ax,loc='best',size=11):
        ax.legend(loc=loc,prop={'size':size,'weight':'bold'},framealpha=.95)
    with plt.rc_context({'font.family':'serif','font.size':12,'mathtext.fontset':'dejavuserif'}):
        tr=tables[REVIEW_TABLES[0]]; eq=tables[REVIEW_TABLES[1]]
        high=eq.loc[eq.State=='Endemic'].iloc[0]
        f,axes=plt.subplots(1,2,figsize=(12,5))
        for label,col,ls in [('DFE',blue,'-'),('Endemic',red,'--')]:
            a=tr.loc[tr.Class==label].sort_values('Time'); assert len(a)
            axes[0].plot(a.Time,a.EI,color=col,ls=ls,lw=3.0,label=f'{label}: e₀={a.E0.iloc[0]:.3f}, i₀={a.I0.iloc[0]:.3f}')
            axes[1].plot(a.Time,a.P,color=col,ls=ls,lw=3.0,label=label)
        t=np.linspace(tr.Time.min(),tr.Time.max(),23)
        for ax,level in zip(axes,[high.E+high.I,high.P]):
            ax.plot(t,np.full(t.shape,level),'o',ls='none',mfc='none',mec=green,mew=1.8,ms=6.5,label='Endemic equilibrium')
            ax.set_xlabel('Time'); style(ax); legend(ax,size=10)
        axes[0].set_ylabel('Infected-related prey density, e+i'); axes[0].set_title('(a) Infection dynamics')
        axes[1].set_ylabel('Predator density, p'); axes[1].set_title('(b) Predator dynamics')
        for ax in axes: style(ax)
        out.fig('Figure_6_13_basin_trajectories',f)
        zz=tables[REVIEW_TABLES[2]]; zs=1381063/15427400
        f,ax=plt.subplots(figsize=(8,5.5)); ax.plot(zz.Zeta,zz.ACM_Analytical,color=blue,lw=3.2,label='Analytical coefficient')
        ax.axhline(0,color=gray,ls=':',lw=1.8); ax.axvline(zs,color='#b57b27',ls='--',lw=3,label=f'ζ* = {zs:.8f}')
        ax.plot(zs,0,'o',color=red,mec=red,mew=2.2,ms=10,label='Zero of A_CM')
        ax.set(xlabel='Immunity-loss rate, ζ',ylabel='Center-manifold coefficient, A_CM',title='Bifurcation direction at q₃ = 1',xlim=(zz.Zeta.min(),zz.Zeta.max())); style(ax); legend(ax,'upper right'); out.fig('Figure_6_14_analytic_direction',f)
        sp=tables[REVIEW_TABLES[3]].sort_values('R0'); f,ax=plt.subplots(figsize=(8,5.5))
        ax.plot(sp.R0,sp.SpectralAbscissa,color=blue,lw=3.2,label='Spectral abscissa')
        ax.plot(sp.R0,sp.SpectralAbscissa,'o',ls='none',color=red,mec=red,mew=1.8,ms=8,label='Computed values')
        ax.axhline(0,color=gray,ls='--',lw=2,label='Zero eigenvalue'); ax.axvline(1,color=green,ls=':',lw=2.5,label='Critical threshold R₀=1')
        ax.set(xlabel='Basic reproduction number, R₀',ylabel='Spectral abscissa, max Re(λ)',title='Spectral crossing at the invasion threshold'); style(ax); legend(ax,'upper left',10)
        near=sp.loc[(sp.R0-1).abs()<=.0021]
        if len(near)>=3:
            ins=ax.inset_axes([.59,.10,.35,.32]); ins.plot(near.R0,near.SpectralAbscissa,'-',color=blue,lw=2)
            ins.plot(near.R0,near.SpectralAbscissa,'o',ls='none',color=red,ms=5.5,mew=1.2)
            ins.axhline(0,color=gray,ls='--',lw=1); ins.axvline(1,color=green,ls=':',lw=1.3)
            ins.set(xlim=(.9975,1.0025),ylim=(-.0006,.0006),xticks=[.998,1,1.002],yticks=[-.0004,0,.0004]); ins.set_title('Near threshold',fontsize=9,fontweight='bold',pad=2)
            ins.ticklabel_format(useOffset=False,style='plain'); ins.tick_params(labelsize=8,width=1)
            for label in ins.get_xticklabels()+ins.get_yticklabels(): label.set_fontweight('bold')
            for spine in ins.spines.values(): spine.set_linewidth(1.2)
        out.fig('Figure_6_14_spectral_review',f)
        br=tables[REVIEW_TABLES[4]]; vals=br.Count.to_numpy(); f,ax=plt.subplots(figsize=(8.5,5.5))
        bars=ax.bar(br.Category,vals,color=[blue,gold],width=.58,edgecolor=gray,linewidth=1.2)
        ax.bar_label(bars,labels=[f'{v} ({v/vals.sum():.2%})' for v in vals],padding=6,fontsize=14,fontweight='bold')
        ax.set(xlabel='Stability classification of sampled endemic equilibria',ylabel='Number of sampled branch points',title=f'Classification of {vals.sum():,} admissible endemic equilibria',ylim=(0,1.18*vals.max())); style(ax); out.fig('Figure_6_14_branch_counts',f)
        dr=tables[REVIEW_TABLES[5]]; total=int(dr.Count.sum()); pos=dr.Count>0
        vals=dr.loc[pos,'Count'].to_numpy(); labs=dr.loc[pos,'Category'].to_list()
        labels=[f'{name}\n{v} ({100*v/total:.2f}%)' for name,v in zip(labs,vals)]
        cmap={'Backward':gold,'Forward':blue,'Zero':'#a6a6a6'}
        f,ax=plt.subplots(figsize=(7.5,5.5)); ax.pie(vals,labels=labels,colors=[cmap[name] for name in labs],startangle=90,counterclock=False,labeldistance=.55,
            wedgeprops={'edgecolor':'white','linewidth':2},textprops={'fontsize':14,'fontweight':'bold','ha':'center','va':'center','bbox':{'facecolor':'white','edgecolor':'none','pad':3}})
        ax.set_title(f'Bifurcation directions: {total} sampled parameter pairs',fontsize=15,fontweight='bold'); out.fig('Figure_6_14_direction_counts',f)


def main(args):
    profiles={'quick':(100,35,50,60,25),'standard':(500,100,150,200,80),'publication':(2000,750,1000,1000,500),'smoke':(2,2,2,2,2)}
    mainM,M,bisM,zM,pM=profiles[args.profile]; smoke=args.profile=='smoke'; Kset=[100,250,500,1000] if not smoke else [100,250]; ratios=[.75,.85,.92,.96,.98,1,1.02,1.05,1.10,1.20,1.35] if not smoke else [.85,1.2]
    T=150 if not smoke else 4; Td=250 if not smoke else 10; Tb=500 if not smoke else 10; horizon=500 if not smoke else 5; grid=np.linspace(0,T,601 if not smoke else 21); ncont=6000 if not smoke else 400
    p=Params(); s,q,R0,bc=dfe(p); X=initial(p,.03); B=threshold(X); out=Output(Path(args.output or ('SEIRS_Axioms_Results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))); raw={}
    basin_grid=args.basin_grid if args.basin_grid is not None else (11 if smoke else 31)
    mode='replot' if args.replot_from else 'additions' if args.additions_only else 'full'
    (out.out/'configuration.json').write_text(json.dumps(dict(mode=mode,profile=args.profile,seed=args.seed,Kvalues=Kset,betaRatios=ratios,Tmax=T,Tdet=Td,Tbistability=Tb,rare_horizon=horizon,runs=profiles[args.profile],parameters=asdict(p),basin_grid=basin_grid,replot_from=args.replot_from),indent=2))
    if args.replot_from:
        for name in REVIEW_TABLES: out.table(name,pd.read_excel(Path(args.replot_from)/(name+'.xlsx')))
        plot_review_figures(out.tables,out); out.finish(raw); print('Replot completed:',out.out.resolve()); return
    if args.additions_only:
        deterministic_additions(p,out,basin_grid); out.finish(raw); print('Completed:',out.out.resolve()); return
    rng=lambda k:np.random.default_rng(args.seed+k)
    plt.rcParams.update({'font.family':'serif','font.size':11})
    par_rows=[('K',p.K,'carrying-capacity scale'),('r',p.r,'susceptible recruitment'),('beta',p.betaBar,'transmission'),('beta_c',bc,'critical transmission'),('sigma',p.sigma,'progression E to I'),('gamma',p.gamma,'recovery'),('zeta',p.zeta,'immunity loss')]
    for prefix,meaning in [('d','natural death'),('m','migration')]:
        for j,comp in enumerate(['S','E','I','R','predator'],1): par_rows.append((f'{prefix}{j}',getattr(p,f'{prefix}{j}'),f'{meaning} {comp}'))
    par_rows.append(('c',p.c,'disease mortality'))
    for j,comp in enumerate(['S','E','I','R'],1): par_rows.append((f'q{j}bar',getattr(p,f'q{j}bar'),f'predation {comp}'))
    out.table('Table_6_1_parameters',pd.DataFrame(par_rows,columns=['Parameter','Value','BiologicalInterpretation'])); out.table('Table_6_1_DFE_and_initial_state',[dict(S_DFE=s,P_DFE=q,beta_c=bc,BaselineR0=R0,S0=X[0],E0=X[1],I0=X[2],R0count=X[3],P0=X[4],OutbreakThreshold=B)])
    br=out.table('Table_6_3_endemic_branch',branch(p,ncont)); sn=br.iloc[br.Beta.argmin()]; bs=float(sn.Beta)
    out.table('Table_6_3_critical_values',[dict(beta_SN=bs,beta_c=bc,BistabilityWidth=bc-bs,I_at_SN=sn.I,StableBranchPoints=br.Stable.sum(),UnstableBranchPoints=(~br.Stable).sum())])
    # 6.2
    sub,sup=replace(p,betaBar=.85*bc),replace(p,betaBar=1.2*bc); gd=np.linspace(0,Td,501); ys=ode(sub,X,gd); yp=ode(sup,X,gd); d=[s,0,0,0,q]
    scan=out.table('Table_6_2_threshold_scan',[dict(beta=b,R0=b/bc,MaxRealEigenvalueDFE=lead(d,replace(p,betaBar=b))) for b in np.linspace(.7*bc,1.3*bc,301)])
    out.table('Table_6_2_threshold_summary',[dict(Regime=l,beta=b,R0=b/bc,MaxRealEigenvalueDFE=lead(d,replace(p,betaBar=b)),FinalEI_Density=y) for l,b,y in [('Subcritical',sub.betaBar,ys[-1,1:3].sum()),('Critical',bc,np.nan),('Supercritical',sup.betaBar,yp[-1,1:3].sum())]])
    f,ax=plt.subplots(1,2,figsize=(11,4)); ax[0].plot(scan.beta,scan.MaxRealEigenvalueDFE); ax[0].axhline(0,ls='--'); ax[0].axvline(bc,ls=':'); ax[0].set(xlabel='beta',ylabel='Spectral abscissa'); ax[1].plot(gd,ys[:,1:3].sum(1),label='R0=.85'); ax[1].plot(gd,yp[:,1:3].sum(1),label='R0=1.20'); ax[1].legend(); ax[1].set(xlabel='Time',ylabel='(E+I)/K'); out.fig('Figure_6_2_deterministic_threshold',f)
    # 6.3 sampled fold only
    f,ax=plt.subplots();
    for stable,lab in [(True,'Stable endemic'),(False,'Unstable or near-neutral endemic')]:
        a=br[br.Stable==stable]; ax.plot(a.Beta,a.I,'.',ms=3,label=lab)
    ax.plot([.75*bc,bc],[0,0],label='Stable DFE'); ax.plot([bc,1.35*bc],[0,0],'--',label='Unstable DFE'); ax.plot(bs,sn.I,'*',label='Sampled fold candidate'); ax.axvline(bc,ls=':'); ax.set(xlabel='beta',ylabel='Endemic i'); ax.legend(fontsize=8); out.fig('Figure_6_3_deterministic_bifurcation',f)
    # 6.4
    rr=rng(64); pb=replace(p,betaBar=(bs+bc)/2); rows=[]
    for frac in [.002,.005,.010,.020,.035,.050,.075,.100]:
        x=initial(pb,frac); y=ode(pb,x,np.linspace(0,Tb,501)); r=mc(pb,x,grid,bisM,int(np.ceil(.12*p.K)),rr,args.max_events); rows.append(dict(InitialEI=frac,ActualInitialEI=x[1:3].sum()/p.K,DeterministicFinalEI=y[-1,1:3].sum(),DeterministicPeakI=y[:,2].max(),PsurvivalT=1-r['Pext'],Psurvival_L95=1-r['Pext_U95'],Psurvival_U95=1-r['Pext_L95'],**metrics(r)))
    df=out.table('Table_6_4_bistability',rows); f,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].plot(df.InitialEI,df.DeterministicFinalEI,'o-'); ax[0].set(xlabel='Initial EI density',ylabel='Final EI density'); ax[1].errorbar(df.InitialEI,df.PsurvivalT,yerr=[np.maximum(0,df.PsurvivalT-df.Psurvival_L95),np.maximum(0,df.Psurvival_U95-df.PsurvivalT)],fmt='o-',label='Survival'); ax[1].errorbar(df.InitialEI,df.Poutbreak,yerr=[np.maximum(0,df.Poutbreak-df.Poutbreak_L95),np.maximum(0,df.Poutbreak_U95-df.Poutbreak)],fmt='s-',label='Outbreak'); ax[1].legend(); out.fig('Figure_6_4_bistability_initial_conditions',f)
    # 6.5
    rr=rng(65); rows=[]
    for K in Kset:
        pk=replace(p,K=K); x=initial(pk,.01,True)
        for ratio in ratios:
            pp=replace(pk,betaBar=ratio*bc); r=mc(pp,x,grid,M,threshold(x),rr,args.max_events); rows.append(dict(K=K,BetaRatio=ratio,beta=pp.betaBar,R0=ratio,InitialE=x[1],InitialI=x[2],Threshold=threshold(x),**metrics(r)))
    df=out.table('Table_6_5_stochastic_threshold_K',rows); f,ax=plt.subplots(1,2,figsize=(10,4));
    for K,a in df.groupby('K'):
        for axis,key in zip(ax,['Poutbreak','Pext']): axis.plot(a.R0,a[key],'o-',label=f'K={K}'); axis.set(xlabel='R0',ylabel=key,ylim=(0,1.03))
    for axis in ax: axis.axvline(1,ls=':'); axis.legend()
    out.fig('Figure_6_5_stochastic_threshold_K',f)
    # 6.6
    rr=rng(66); rsub=mc(sub,X,grid,mainM,B,rr,args.max_events); rsup=mc(sup,X,grid,mainM,B,rr,args.max_events); raw.update(rSub=rsub,rSup=rsup)
    out.table('Table_6_6_KM_summary',[dict(Regime=l,beta=pp.betaBar,R0=pp.betaBar/bc,KMMedian=r['KM']['Median'],**metrics(r)) for l,pp,r in [('Subcritical',sub,rsub),('Supercritical',sup,rsup)]])
    f,ax=plt.subplots(); f2,ax2=plt.subplots(1,2,figsize=(10,4))
    for j,(l,pp,r) in enumerate([('Subcritical',sub,rsub),('Supercritical',sup,rsup)]):
        k=r['KM']; line=ax.step(k['time'],k['survival'],where='post',label=l)[0]; ax.fill_between(k['time'],k['lower'],k['upper'],step='post',alpha=.15,color=line.get_color()); out.table('Table_6_6_KM_'+l,pd.DataFrame({a:k[a] for a in ['time','survival','lower','upper']})); y=ode(pp,X,grid); ax2[j].plot(grid,y[:,1:3].sum(1),label='ODE'); ax2[j].plot(grid,r['meanTrajectory'][:,1:3].sum(1),'--',label='CTMC mean'); ax2[j].plot(grid,r['conditionalMean'][:,1:3].sum(1),':',label='Conditional mean'); ax2[j].set(title=l,xlabel='Time',ylabel='(E+I)/K'); ax2[j].legend(fontsize=8)
    ax.set(xlabel='Time',ylabel='Survival probability',ylim=(0,1.03)); ax.legend(); out.fig('Figure_6_6_Kaplan_Meier',f); out.fig('Figure_6_6_ODE_vs_CTMC',f2)
    # 6.7
    rr=rng(67); rows=[]
    for z in [0,.01,.02,.05,.10,.20]:
        pp=replace(sup,zeta=z); rows.append(dict(zeta=z,R0=dfe(pp)[2],**metrics(mc(pp,X,grid,zM,B,rr,args.max_events))))
    df=out.table('Table_6_7_zeta_sensitivity',rows); f,ax=plt.subplots(2,2,figsize=(10,7)); plot_prob(ax[0,0],df,'zeta','Pext'); plot_prob(ax[0,1],df,'zeta','Poutbreak');
    for axis,key in zip(ax[1],['RMST','MeanPeakI']): axis.plot(df.zeta,df[key],'o-'); axis.set(xlabel='zeta',ylabel=key)
    out.fig('Figure_6_7_zeta_sensitivity',f)
    # 6.8
    rr=rng(68); rows=[]; q2=[.20,.35,.50,.70,.90] if not smoke else [.2,.9]; q3=[.40,.60,.80,1.,1.20] if not smoke else [.4,1.2]
    for a in q2:
        for b in q3:
            pp=replace(sup,q2bar=a,q3bar=b); rows.append(dict(q2bar=a,q3bar=b,R0=dfe(pp)[2],**metrics(mc(pp,X,grid,pM,B,rr,args.max_events))))
    df=out.table('Table_6_8_predation_sensitivity',rows); f,ax=plt.subplots(2,2,figsize=(10,7));
    for axis,key in zip(ax.flat,['R0','Pext','Poutbreak','MeanPeakI']):
        mat=df.pivot(index='q2bar',columns='q3bar',values=key); im=axis.imshow(mat,origin='lower',aspect='auto'); axis.set(xticks=range(len(q3)),xticklabels=q3,yticks=range(len(q2)),yticklabels=q2,xlabel='q3',ylabel='q2',title=key); f.colorbar(im,ax=axis)
        for i in range(len(q2)):
            for j in range(len(q3)): axis.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    out.fig('Figure_6_8_predation_sensitivity',f)
    # 6.9
    r=rsup; alive=r['finalStates'][:,1:3].sum(1)>0; final=r['finalStates'][alive]/p.K
    out.table('Table_6_9_quasi_stationary_summary',[dict(HorizonT=T,NumberOfRuns=mainM,SurvivingPaths=alive.sum(),SurvivalFraction=alive.mean(),ConditionalMeanFinalI=final[:,2].mean() if len(final) else np.nan,ConditionalMedianFinalI=np.median(final[:,2]) if len(final) else np.nan,ConditionalMeanFinalEI=final[:,1:3].sum(1).mean() if len(final) else np.nan)])
    df=out.table('Table_6_9_quasi_stationary_time_series',pd.DataFrame(dict(Time=grid,NonExtinctFraction=r['nSurviving']/mainM,UnconditionalMeanI=r['meanTrajectory'][:,2],ConditionalMeanI=r['conditionalMean'][:,2],ConditionalMeanEI=r['conditionalMean'][:,1:3].sum(1))))
    f,ax=plt.subplots(2,2,figsize=(10,7)); ax[0,0].plot(grid,df.UnconditionalMeanI,label='Unconditional'); ax[0,0].plot(grid,df.ConditionalMeanI,label='Conditional'); ax[0,0].legend(); ax[0,1].plot(grid,df.NonExtinctFraction); ax[0,1].set_title('Survival fraction');
    if len(final): ax[1,0].hist(final[:,2],weights=np.ones(len(final))/len(final))
    else: ax[1,0].text(.5,.5,'No survivors',ha='center')
    ax[1,0].set_title('Conditional terminal I/K'); ax[1,1].plot(grid,df.ConditionalMeanEI); ax[1,1].set_title('Finite-time QSD proxy'); out.fig('Figure_6_9_quasi_stationary',f)
    # 6.10
    A,C,ew,ev=normal_form(p); z=np.array([.4,.08,.05,.03,.2]); drift=np.linalg.norm(NU.T@rates(p.vector(),p.K*z)/p.K-rhs(0,z,p),np.inf); h=1e-6; Jn=np.column_stack([(rhs(0,z+h*e,p)-rhs(0,z-h*e,p))/(2*h) for e in np.eye(5)]); je=np.linalg.norm(Jn-jac(z,p),np.inf); assert drift<1e-10 and je<1e-7
    out.table('Table_6_10_normal_form',[dict(BetaC=bc,ACM=A,BCM=C,RightResidual=ew,LeftResidual=ev,DriftResidual=drift,JacobianResidual=je)])
    rr=rng(610); tg=np.linspace(0,30 if not smoke else 3,301); rows=[]
    for K in Kset:
        pp=replace(p,K=K); x=np.floor(K*z+.5).astype(np.int64); y=ode(pp,x,tg); errs=[]
        for j in range(M):
            path,*_=ssa(pp.vector(),x,tg[-1],tg,10**9,int(rr.integers(0,2**32-1)),args.max_events); errs.append(np.linalg.norm(path/K-y,axis=1).max())
        er=np.array(errs); rows.append(dict(K=K,MeanGridSupError=er.mean(),SE=er.std(ddof=1)/np.sqrt(M),RMSGridSupError=np.sqrt(np.mean(er**2)),Runs=M))
    df=out.table('Table_6_10_LLN',rows); f,ax=plt.subplots(); ax.loglog(df.K,df.MeanGridSupError,'o-',label='SSA'); ax.loglog(df.K,df.MeanGridSupError.iloc[0]*np.sqrt(df.K.iloc[0]/df.K),'--',label='K^-1/2 reference'); ax.legend(); ax.set(xlabel='K',ylabel='Mean grid supremum error'); out.fig('Figure_6_10_LLN',f)
    # 6.11
    rr=rng(611); rows=[]
    for K in Kset:
        x=np.array([rnd(K*s)-2,1,1,0,rnd(K*q)],np.int64); b=max(3,int(np.ceil(np.sqrt(K))))
        for ratio in ratios:
            pp=replace(p,K=K,betaBar=ratio*bc); qe,qi=branching(pp); hits=deaths=0
            for j in range(M):
                _,te,hit,_,_=ssa(pp.vector(),x,horizon,np.empty(0),b,int(rr.integers(0,2**32-1)),args.max_events,True); hits+=int(hit); deaths+=int(np.isfinite(te) and not hit)
            l,u=wilson(hits,M); rows.append(dict(K=K,R0=ratio,B=b,T=horizon,Runs=M,Hit=hits,ExtinctFirst=deaths,Unresolved=M-hits-deaths,HitFraction=hits/M,L95=l,U95=u,BranchSurvival=1-qe*qi))
    df=out.table('Table_6_11_rare_invasion',rows); f,ax=plt.subplots();
    for K,a in df.groupby('K'): ax.errorbar(a.R0,a.HitFraction,yerr=[np.maximum(0,a.HitFraction-a.L95),np.maximum(0,a.U95-a.HitFraction)],fmt='o-',label=f'K={K}')
    a=df[df.K==Kset[0]]; ax.plot(a.R0,a.BranchSurvival,'k--',label='Branching survival'); ax.set(xlabel='R0',ylabel='Hit by T'); ax.legend(); out.fig('Figure_6_11_rare_invasion',f)
    # 6.12
    rows=[]
    for z in np.linspace(0,.12,9 if not smoke else 2):
        for b in np.linspace(.3,1.3,11 if not smoke else 2):
            pp=replace(p,zeta=z,q3bar=b); cc=dfe(pp)[3]; a,c,*_=normal_form(pp); bb=branch(pp,1500 if not smoke else 100); fold=np.nan
            if len(bb) and bb.Stable.any() and (~bb.Stable).any() and bb.Beta.min()<cc: fold=bb.Beta.min()
            rows.append(dict(Zeta=z,Q3=b,BetaC=cc,ACM=a,BCM=c,SampledFoldCandidate=fold))
    df=out.table('Table_6_12_bifurcation_map',rows); f,ax=plt.subplots(); im=ax.scatter(df.Zeta,df.Q3,c=df.ACM,s=65); f.colorbar(im,ax=ax,label='ACM'); ax.set(xlabel='zeta',ylabel='q3',title='Local direction: positive = backward'); out.fig('Figure_6_12_direction_map',f)
    deterministic_additions(p,out,basin_grid)
    out.finish(raw); print('Completed:',out.out.resolve())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--profile',choices=['smoke','quick','standard','publication'],default='quick'); parser.add_argument('--seed',type=int,default=2026); parser.add_argument('--output'); parser.add_argument('--max-events',type=int,default=2000000); parser.add_argument('--additions-only',action='store_true'); parser.add_argument('--basin-grid',type=int,default=None,help='Basin grid size (default 31; smoke 11)'); parser.add_argument('--replot-from',help='Previous results folder containing the six review tables'); args=parser.parse_args(); assert args.basin_grid is None or args.basin_grid>=3; main(args)
