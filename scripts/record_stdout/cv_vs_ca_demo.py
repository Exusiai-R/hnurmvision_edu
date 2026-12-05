#!/usr/bin/env python3
"""CV vs CA vs 谐波振子：正弦平移靶的 250 ms 预测误差（Python 复刻）。

只比较“位置/速度/加速度模型”本身，不含选板/角度投影/云台延迟。
"""
import math, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

A=0.5; T=4.0; w=2*math.pi/T; dt=0.0157; horizon=.25
rng=np.random.default_rng(0)
N=int(24/dt); t=np.arange(N)*dt
z=A*np.sin(w*t); vz=A*w*np.cos(w*t)
sigma=.02

def run(q_cv=.30**2, q_ca=.25):
    x=np.array([z[0]+rng.normal(0,sigma),0.]); P=np.diag([sigma**2,25.])
    F=np.array([[1,dt],[0,1.]]); Q=q_cv*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]]); H=np.array([[1.,0.]])
    xa=np.array([z[0]+rng.normal(0,sigma),0.,0.]); Pa=np.diag([sigma**2,25.,4.])
    Fa=np.array([[1,dt,.5*dt*dt],[0,1,dt],[0,0,1.]])
    Qa=q_ca*np.array([[dt**5/20,dt**4/8,dt**3/6],[dt**4/8,dt**3/3,dt**2/2],[dt**3/6,dt**2/2,dt]]); Ha=np.array([[1.,0,0]])
    Fh=np.array([[math.cos(w*dt),math.sin(w*dt)/w],[-w*math.sin(w*dt),math.cos(w*dt)]])
    xh=np.array([z[0]+rng.normal(0,sigma),0.]); Ph=np.diag([sigma**2,25.]); Hh=np.array([[1.,0.]])
    Qh=1e-6*Q
    est={'CV':[],'CA':[],'H':[]}
    for k in range(N):
        meas=z[k]+rng.normal(0,sigma)
        x=F@x; P=F@P@F.T+Q; K=P@H.T/np.linalg.inv(H@P@H.T+sigma**2)[0,0] if False else P@H.T@np.linalg.inv(H@P@H.T+sigma**2)
        x=x+K@(meas-H@x); P=(np.eye(2)-K@H)@P
        xa=Fa@xa; Pa=Fa@Pa@Fa.T+Qa; Ka=Pa@Ha.T@np.linalg.inv(Ha@Pa@Ha.T+sigma**2)
        xa=xa+Ka@(meas-Ha@xa); Pa=(np.eye(3)-Ka@Ha)@Pa
        xh=Fh@xh; Ph=Fh@Ph@Fh.T+Qh; Kh=Ph@Hh.T@np.linalg.inv(Hh@Ph@Hh.T+sigma**2)
        xh=xh+Kh@(meas-Hh@xh); Ph=(np.eye(2)-Kh@Hh)@Ph
        est['CV'].append(x.copy()); est['CA'].append(xa.copy()); est['H'].append(xh.copy())
    return est

est=run()
# error at fixed .25 horizon
err={k:[] for k in est}
idx=int(horizon/dt)
for k in range(N-idx):
    zt=z[k+idx]
    cv=est['CV'][k]; ca=est['CA'][k]; h=est['H'][k]
    err['CV'].append(cv[0]+cv[1]*horizon-zt)
    err['CA'].append(ca[0]+ca[1]*horizon+.5*ca[2]*horizon**2-zt)
    err['H'].append(h[0]*math.cos(w*horizon)+h[1]*math.sin(w*horizon)/w-zt)
# RMSE vs horizon
hs=np.linspace(.05,.5,19); rmse={k:[] for k in est}
for hz in hs:
    idx=int(hz/dt); e={k:[] for k in est}
    for k in range(0,N-idx,3):
        zt=z[k+idx]
        cv=est['CV'][k]; ca=est['CA'][k]; h=est['H'][k]
        e['CV'].append(cv[0]+cv[1]*hz-zt)
        e['CA'].append(ca[0]+ca[1]*hz+.5*ca[2]*hz*hz-zt)
        e['H'].append(h[0]*math.cos(w*hz)+h[1]*math.sin(w*hz)/w-zt)
    for k in e: rmse[k].append(math.sqrt(np.mean(np.array(e[k])**2)))

tt=t[:len(err['CV'])]
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
for k,c in [('CV','tab:red'),('CA','tab:blue'),('H','tab:green')]:
    ax[0].plot(tt,err[k],label=f'{k} RMSE={math.sqrt(np.mean(np.array(err[k])**2)):.3f} m',color=c,lw=1.2)
    ax[1].plot(hs*1000,rmse[k],label=k,color=c,lw=1.8)
ax[0].set_title('250 ms prediction error vs time'); ax[0].set_xlabel('t (s)'); ax[0].set_ylabel('error (m)')
ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].set_title('RMSE vs prediction horizon'); ax[1].set_xlabel('horizon (ms)'); ax[1].set_ylabel('RMSE (m)')
ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
fig.suptitle('Sinusoidal translation: CV vs CA vs harmonic oscillator (Python replica)')
fig.tight_layout()
out=pathlib.Path('/home/mm/dsh/stepF/work/cv_vs_ca_sinusoid.png'); fig.savefig(out,dpi=150); plt.close(fig)
for k in err: print(k,'250ms RMSE %.4f max %.4f'%(math.sqrt(np.mean(np.array(err[k])**2)),np.max(np.abs(err[k]))))
print('wrote',out)
