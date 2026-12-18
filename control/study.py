"""Offline historical-trace surrogate. No FMU loading or physical validation."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.optimize import nnls
ROOT=Path(__file__).resolve().parent

def load():
    manifest=json.loads((ROOT/'data/provenance.json').read_text())
    traces={}; meta={}
    for policy in ('off','fixed','proportional'):
        for suffix in ('replay_trace.csv','validation.json'):
            b=(ROOT/'data'/f'{policy}_{suffix}').read_bytes()
            if hashlib.sha256(b).hexdigest()!=manifest[policy][suffix]['sha256']:raise ValueError('Source hash mismatch')
        traces[policy]=np.genfromtxt(ROOT/'data'/f'{policy}_replay_trace.csv',delimiter=',',names=True)
        meta[policy]=json.loads((ROOT/'data'/f'{policy}_validation.json').read_text())
    return traces,meta

def audit(traces,meta):
    off=traces['off']; report={}
    for p,a in traces.items():
        if not all(np.isfinite(a[n]).all() for n in a.dtype.names):raise ValueError('Nonfinite trace')
        if len(a)!=13255:raise ValueError('Incomplete source')
        if not np.allclose(a['step_start_s'],np.arange(len(a))*.1,rtol=0,atol=1e-8):raise ValueError('Time grid')
        if not np.allclose(a['step_end_s']-a['step_start_s'],.1,rtol=0,atol=1e-8):raise ValueError('Interval width')
        for key in ('TargetSpd_applied_kph','grade_pct','step_end_s'):
            if not np.array_equal(a[key],off[key]):raise ValueError('Exogenous mismatch '+key)
        for key in ('fmu_sha256','profile_sha256','runner_sha256','parameter_commands_raw'):
            if meta[p][key]!=meta['off'][key]:raise ValueError('Metadata mismatch '+key)
        if any(a[n][0]!=off[n][0] for n in ('BatTemp','CoolantTemp','BatSoC')):raise ValueError('Initial mismatch')
        power=a['PTC_command_W']
        if power[0]!=0 or np.any(power<0) or np.any(power>6000):raise ValueError('Power bounds')
        energy=float(np.sum(power*.1)/3600)
        if abs(energy-meta[p]['commanded_heater_energy_Wh'])>1e-6:raise ValueError('Energy mismatch')
        report[p]={'rows':len(a),'seconds':float(a['step_end_s'][-1]),'commanded_energy_Wh':energy,'native_warning_headers':meta[p]['native_printed_warn_headers']}
    return report

def states(a):return np.column_stack((a['BatTemp']-273.15,a['CoolantTemp']))

def fit(traces,policies):
    off=traces['off']; xb=[];yb=[];xc=[];yc=[];energy=[];loss=[]
    for p in policies:
        a=traces[p];delta=states(a)-states(off)
        prev=np.vstack((np.zeros(2),delta[:-1]));deriv=(delta-prev)/.1
        xb.append(np.column_stack((prev[:,1]-prev[:,0],-prev[:,0])))
        xc.append(np.column_stack((prev[:,0]-prev[:,1],-prev[:,1],a['PTC_command_W'])))
        yb.append(deriv[:,0]);yc.append(deriv[:,1])
        energy.append(np.cumsum(a['PTC_command_W']*.1)/3600)
        loss.append(off['BatSoC']-a['BatSoC'])
    ab=nnls(np.vstack(xb),np.concatenate(yb))[0];ac=nnls(np.vstack(xc),np.concatenate(yc))[0]
    en=np.concatenate(energy);ds=np.concatenate(loss);k=max(0.,float(en@ds/(en@en)))
    if k<=0:raise ValueError('Cannot identify positive SOC coefficient')
    return {'thermal_rates':[*map(float,ab),*map(float,ac)],'SOC_pct_per_command_Wh':k,'effective_capacity_Wh':100/k,'fit_policies':list(policies)}

def advance(delta,power,dt,model):
    a,b,c,d,e=model['thermal_rates'];tb,tc=delta
    return delta+dt*np.array([a*(tc-tb)-b*tb,c*(tb-tc)-d*tc+e*power])

def predict(traces,policy,model):
    delta=np.zeros(2);xs=[]
    for power in traces[policy]['PTC_command_W']:
        delta=advance(delta,power,.1,model);xs.append(delta.copy())
    thermal=states(traces['off'])+xs
    soc=traces['off']['BatSoC']-model['SOC_pct_per_command_Wh']*np.cumsum(traces[policy]['PTC_command_W']*.1)/3600
    return np.column_stack((thermal,soc))

def metrics(pred,truth):
    return {n:{'rmse':float(np.sqrt(np.mean((pred[:,i]-truth[:,i])**2))),'max_absolute_error':float(np.max(np.abs(pred[:,i]-truth[:,i]))),'terminal_error':float(pred[-1,i]-truth[-1,i])} for i,n in enumerate(('battery_C','coolant_assumed_C','SOC_pct'))}

def main():
    traces,meta=load();report={'audit':audit(traces,meta),'benchmark_eligible':False,'physical_validation':False,'holdouts':[]}
    out=ROOT/'results';out.mkdir(exist_ok=True)
    for train,test in [('fixed','proportional'),('proportional','fixed')]:
        model=fit(traces,[train]);pred=predict(traces,test,model)
        truth=np.column_stack((states(traces[test]),traces[test]['BatSoC']))
        report['holdouts'].append({'fit':train,'test':test,'shared_off_baseline':True,'model':model,'errors':metrics(pred,truth)})
        np.savetxt(out/f'holdout_{test}.csv',np.column_stack((traces[test]['step_end_s'],pred,truth)),delimiter=',',header='time_s,pred_Tb_C,pred_Tc_assumed_C,pred_SOC_pct,actual_Tb_C,actual_Tc_assumed_C,actual_SOC_pct',comments='')
    model=fit(traces,['fixed','proportional']);(out/'model.json').write_text(json.dumps(model,indent=2))
    report['scope']='Conditional historical-profile emulator; baseline reused in both folds. No unseen traffic, temperature, native convergence or physical validation. No acceptance threshold established.'
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
