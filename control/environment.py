"""Deterministic exploratory environment for ONE historical driving trace."""
import json
import numpy as np
from study import ROOT,load,audit,states,advance
from charging_lookup import ChargingLookup

class HistoricalEnv:
    def __init__(self,horizon_s=1325.5,initial_soc_pct=60.,initial_soc_range=None):
        if horizon_s!=1325.5:raise ValueError('Only the complete historical 1325.5 s horizon is supported')
        self.fixed_initial_soc_pct=self._soc(initial_soc_pct)
        if initial_soc_range is not None:
            if not isinstance(initial_soc_range,(tuple,list)) or len(initial_soc_range)!=2:
                raise ValueError('initial_soc_range must be a two-element sequence')
            lo,hi=map(self._soc,initial_soc_range)
            if lo>=hi:raise ValueError('initial_soc_range must be strictly increasing')
            if initial_soc_pct!=60.:raise ValueError('Choose fixed initial SOC or randomized SOC range')
            self.initial_soc_range=(lo,hi)
        else:self.initial_soc_range=None
        traces,meta=load();audit(traces,meta)
        self.base=traces['off'];self.model=json.loads((ROOT/'results/model.json').read_text())
        self.lookup=ChargingLookup(ROOT);self.n=len(self.base)
        self._rng=np.random.default_rng() if self.initial_soc_range is not None else None
        self.reset()
    @staticmethod
    def _soc(value):
        if isinstance(value,(bool,np.bool_,str,bytes)):
            raise ValueError('Initial SOC must be a finite percentage')
        try:soc=float(value)
        except (TypeError,ValueError,OverflowError) as exc:
            raise ValueError('Initial SOC must be a finite percentage') from exc
        if not np.isfinite(soc) or not 0<=soc<=95:
            raise ValueError('Initial SOC must lie in the strict charging map [0,95]%')
        return soc
    def reset(self,initial_soc_pct=None,*,rng=None):
        if initial_soc_pct is not None:
            self.initial_soc_pct=self._soc(initial_soc_pct)
        elif self.initial_soc_range is not None:
            sampler=self._rng if rng is None else rng
            self.initial_soc_pct=float(sampler.uniform(*self.initial_soc_range))
        else:self.initial_soc_pct=self.fixed_initial_soc_pct
        # Counterfactual translation, NOT independent FMU initialization.
        # Nominal original SOC=60%; retain its small recorded initial offset.
        self.soc_offset_pp=self.initial_soc_pct-60.
        self.k=0;self.delta=np.zeros(2);self.energy=0.;self.done=False
        obs=self.observation()
        if not 0<=obs[4]<=95:raise ValueError('Shifted initial SOC lies outside the strict charging map')
        return obs,{'scope':'provisional_historical_surrogate','benchmark_eligible':False,
                    'initial_soc_pct':self.initial_soc_pct,
                    'soc_shift_assumption':'additive_nominal_60pct_reference_offset;not_FMU_validated'}
    def observation(self):
        # First post-step baseline reused at t=0; first interval has zero heater.
        i=max(0,self.k-1);b=self.base[i]
        return np.array([self.k*.1,(self.n-self.k)*.1,b['BatTemp']-273.15+self.delta[0],b['CoolantTemp']+self.delta[1],b['BatSoC']-self.model['SOC_pct_per_command_Wh']*self.energy+self.soc_offset_pp],dtype=np.float64)
    def step(self,action):
        if self.done:raise RuntimeError('Reset required after termination')
        if isinstance(action,(bool,np.bool_)) or not isinstance(action,(int,np.integer)) or not 0<=action<=6:raise ValueError('Action must be integer 0..6')
        start=self.k
        for _ in range(min(100,self.n-self.k)):
            power=0. if self.k==0 else float(action)*1000
            self.delta=advance(self.delta,power,.1,self.model)
            self.energy+=power*.1/3600;self.k+=1
        obs=self.observation();invalid=not np.isfinite(obs).all() or not (-5<=obs[2]<=25 and 0<=obs[4]<=95)
        self.done=invalid or self.k==self.n
        info={'elapsed_s':self.k*.1,'interval_s':(self.k-start)*.1,'commanded_energy_Wh':self.energy,'benchmark_eligible':False,'invalid_state':bool(invalid),'initial_soc_pct':self.initial_soc_pct}
        reward=0.
        if invalid:
            reward=-1e6;info['termination_reason']='outside_finite_charging_map_domain'
        elif self.done:
            charge=self.lookup.evaluate(temperature_c=obs[2],soc_pct=obs[4],bounds='error').charging_time_s
            off=self.base[-1];baseline=self.lookup.evaluate(temperature_c=off['BatTemp']-273.15,soc_pct=off['BatSoC']+self.soc_offset_pp,bounds='error').charging_time_s
            info.update(charge_time_s=charge,total_objective_s=self.k*.1+charge,improvement_over_off_s=baseline-charge,termination_reason='scheduled_horizon')
            reward=-charge/1000.
        return obs,reward,self.done,False,info

def gym_environment(initial_soc_pct=60.,initial_soc_range=None):
    import gymnasium as gym
    class Adapter(gym.Env):
        def __init__(self):
            self.core=HistoricalEnv(initial_soc_pct=initial_soc_pct,initial_soc_range=initial_soc_range);self.action_space=gym.spaces.Discrete(7)
            self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=(5,),dtype=np.float32)
        def obs(self,x):return (x/np.array([1325.5,1325.5,25.,50.,100.])).astype(np.float32)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            if options is not None and set(options)-{'initial_soc_pct'}:raise ValueError('Unknown reset options')
            o,i=self.core.reset(initial_soc_pct=options.get('initial_soc_pct') if options else None,rng=self.np_random)
            return self.obs(o),i
        def step(self,action):
            o,r,t,tr,i=self.core.step(int(action));return self.obs(o),r,t,tr,i
    return Adapter()
