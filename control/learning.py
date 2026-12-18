"""Objective-preserving feedback; underlying v16 plant unchanged."""
import numpy as np
from environment import HistoricalEnv

SCALE=np.array([1325.5,1325.5,25.,50.,100.])
class FeedbackEnv:
    def __init__(self,mode='shaped',initial_soc_pct=60.,initial_soc_range=None):
        if mode not in ('shaped','terminal'):raise ValueError('Unknown reward mode')
        self.core=HistoricalEnv(initial_soc_pct=initial_soc_pct,initial_soc_range=initial_soc_range);self.mode=mode;self.reset()
    def potential(self,obs):
        return -self.core.lookup.evaluate(temperature_c=obs[2],soc_pct=obs[4],bounds='error').charging_time_s/1000
    def reset(self,initial_soc_pct=None,*,rng=None):
        obs,info=self.core.reset(initial_soc_pct=initial_soc_pct,rng=rng);self.phi=self.potential(obs);self.initial_phi=self.phi
        self.original_return=0.;self.feedback_return=0.
        return obs,info
    def step(self,action):
        obs,r,done,trunc,info=self.core.step(action)
        phi_next=0. if done else self.potential(obs)
        shaped=r+phi_next-self.phi
        self.original_return+=r;self.feedback_return+=shaped;self.phi=phi_next
        info.update(original_reward=r,feedback_reward=shaped)
        if done:
            error=self.feedback_return-(self.original_return-self.initial_phi)
            if abs(error)>1e-8:raise RuntimeError('Reward telescoping failed')
            info.update(original_return=self.original_return,feedback_return=self.feedback_return,reward_identity_error=error)
        return obs,(shaped if self.mode=='shaped' else r),done,trunc,info

def gym_env(mode='shaped',initial_soc_pct=60.,initial_soc_range=None):
    import gymnasium as gym
    class Adapter(gym.Env):
        def __init__(self):
            self.inner=FeedbackEnv(mode,initial_soc_pct=initial_soc_pct,initial_soc_range=initial_soc_range)
            self.observation_space=gym.spaces.Box(-np.inf,np.inf,(5,),np.float32)
            self.action_space=gym.spaces.Discrete(7)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            if options is not None and set(options)-{'initial_soc_pct'}:raise ValueError('Unknown reset options')
            o,i=self.inner.reset(initial_soc_pct=options.get('initial_soc_pct') if options else None,rng=self.np_random)
            return (o/SCALE).astype(np.float32),i
        def step(self,a):
            # Do not silently round floats to valid actions.
            o,r,d,t,i=self.inner.step(a);return (o/SCALE).astype(np.float32),r,d,t,i
    return Adapter()

def evaluate(action_fn,mode='terminal',*,initial_soc_pct=60.):
    env=FeedbackEnv(mode,initial_soc_pct=initial_soc_pct);obs,_=env.reset();done=False;actions=[];trajectory=[]
    while not done:
        a=action_fn(obs.copy());obs,r,done,trunc,info=env.step(a)
        actions.append(int(a)*1000);trajectory.append(obs.tolist())
    return {'final':info,'actions_W':actions,'states':trajectory,'scope':'historical training domain; no physical validation'}

def baselines(*,initial_soc_pct=60.):
    result={f'constant_{a*1000}W':evaluate(lambda obs,a=a:a,initial_soc_pct=initial_soc_pct) for a in range(7)}
    # Nearest 1 kW action, ties upward; decisions every 10 s (not historic 0.1 s controller).
    result['proportional_quantized_10s']=evaluate(lambda o:int(np.floor(np.clip(5.-o[2],0,6)+.5)),initial_soc_pct=initial_soc_pct)
    return result
