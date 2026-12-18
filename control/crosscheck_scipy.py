import sys, json, platform, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import RegularGridInterpolator
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from charging_lookup import ChargingLookup
from dataset_mode import SYNTHETIC  # added for public repo
f=ChargingLookup(root)
rng=np.random.default_rng(20261102)
report={'scipy_version':scipy.__version__,'seed':20261102,'scope':'Independent SciPy comparison and CLI checks; executed in assistant environment.'}
for target in (80,100):
    frame=pd.read_csv(root/f'charging_time_to_{target}.csv',index_col=0)
    z=frame.to_numpy(float)
    if target==80: z=np.nan_to_num(z,nan=0.)
    oracle=RegularGridInterpolator((frame.index.to_numpy(float),frame.columns.astype(float).to_numpy()),z)
    points=np.column_stack((rng.uniform(-20,40,10000),rng.uniform(0,100,10000)))
    expected=oracle(np.column_stack((np.clip(points[:,0],-5,25),np.clip(points[:,1],0,95))))
    got=np.array([f.evaluate(temperature_c=t,soc_pct=s,target_soc_pct=target).charging_time_min for t,s in points])
    err=float(np.max(np.abs(got-expected)))
    assert np.allclose(got,expected,atol=1e-10,rtol=0)
    report[str(target)]={'random_queries':10000,'max_absolute_difference_min':err,'passed':True}
script=str(root/'charging_lookup.py')
cases=[(['--temp-c','15','--soc-pct','17'],0,27.2),(['--temp-k','273.15','--soc-pct','20'],0,41.1),(['--temp-c','0','--soc-pct','100','--target-soc','100'],0,56.7),(['--temp-c','26','--soc-pct','20','--bounds','error'],2,None)]
for args,code,value in cases:
    p=subprocess.run([sys.executable,script,*args],capture_output=True,text=True,cwd=Path.home())
    assert p.returncode==code,(args,p.stderr)
    # Public repo: the expected minutes are lab-table values; with synthetic tables only exit codes are checked.
    if value is not None and not SYNTHETIC: assert abs(json.loads(p.stdout)['charging_time_min']-value)<1e-10
report['cli_cases_passed']=len(cases)
report['cli_values_checked']=not SYNTHETIC
print(json.dumps(report,indent=2))
