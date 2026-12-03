#!/usr/bin/env python3
"""pred_log 的三轴预测误差与主周期（注意：pred_log 是云台系，不是 world）。"""
import argparse, csv, pathlib
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pred',required=True)
    a=ap.parse_args(); rows=list(csv.DictReader(open(a.pred)))
    t=np.array([(float(r['time_ms'])-float(rows[0]['time_ms']))/1000 for r in rows])
    cols={k:np.array([float(r[k]) for r in rows]) for k in ('tx','ty','tz','px','py','pz')}
    print(f'# {a.pred}  n={len(rows)} dur={t[-1]:.1f}s')
    for ax,k in [('x','tx'),('y','ty'),('z','tz')]:
        e=cols['p'+k[1]]-cols[k]
        print(f'- d{ax}: mean={e.mean():+.4f} std={e.std():.4f} p5={np.percentile(e,5):+.4f} p95={np.percentile(e,95):+.4f}')
        tu=np.arange(t[0],t[-1],0.01); yu=np.interp(tu,t,e); yu-=yu.mean()
        sp=np.abs(np.fft.rfft(yu)); fr=np.fft.rfftfreq(len(tu),0.01)
        idx=np.argsort(sp[1:])[-3:]+1
        print('  top periods:',[(round(1/fr[i],2),round(sp[i],1)) for i in idx[::-1]])
    return 0
if __name__=='__main__': raise SystemExit(main())
