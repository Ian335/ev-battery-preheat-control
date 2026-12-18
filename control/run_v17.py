"""Offline PPO diagnostic study. No native simulation. Outputs never replace v16."""
import argparse,json,math,sys,subprocess,hashlib,importlib.metadata
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from study import ROOT
from learning import gym_env,evaluate,baselines,SCALE

def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',action='store_true');ap.add_argument('--seeds',type=int,nargs='+',default=[11,17,23])
    ap.add_argument('--steps',type=int,default=20000);ap.add_argument('--modes',nargs='+',choices=['shaped','terminal'],default=['shaped'])
    args=ap.parse_args()
    if args.steps<1064:ap.error('steps must be >=1064')
    if len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>=2**32 for s in args.seeds):ap.error('Seeds must be unique uint32 values')
    subprocess.run([sys.executable,'-m','unittest','-v'],cwd=ROOT,check=True)
    out=ROOT/'runs'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    base=baselines();write(out/'baselines.json',base)
    best_base=min(x['final']['total_objective_s'] for x in base.values() if not x['final']['invalid_state'])
    summary={'scope':'Exploratory historical surrogate only; no withheld scenario evaluation','baseline_best_J_s':best_base,'training':[]}
    config={'requested_steps':args.steps,'seeds':args.seeds,'modes':args.modes,'gamma':1.,'gae_lambda':1.,'n_steps':1064,'batch_size':133,'learning_rate':.0003,'ent_coef':0.,'native_runs':0,'PPO_executed':args.train}
    write(out/'config.json',config)
    write(out/'source_hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in list(ROOT.glob('*.py'))+[ROOT/'results/model.json']})
    if args.train:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.monitor import Monitor
        torch.set_num_threads(1)
        write(out/'runtime.json',{'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','torch','gymnasium','stable-baselines3']}})
        for mode in args.modes:
            for seed in args.seeds:
                dest=out/f'{mode}_seed{seed}';dest.mkdir()
                env=gym_env(mode);check_env(env)
                class Checkpoints(BaseCallback):
                    def __init__(self):super().__init__();self.best=float('inf');self.history=[]
                    def _on_step(self):return True
                    def assess(self):
                        # Deterministic prediction: no sampling or RNG changes to training.
                        d=evaluate(lambda o:int(self.model.predict((o/SCALE).astype(np.float32),deterministic=True)[0]))
                        f=d['final'];j=f.get('total_objective_s')
                        item={'steps':self.num_timesteps,'J_s':j,'invalid':f['invalid_state']}
                        self.history.append(item)
                        if j is not None and j<self.best:
                            self.best=j;self.model.save(dest/'best_actor');write(dest/'best_evaluation.json',d)
                        write(dest/'checkpoint_history.json',self.history)
                        print('CHECKPOINT',mode,seed,item,flush=True)
                    def _on_rollout_start(self):self.assess()
                    def _on_training_end(self):self.assess()
                cb=Checkpoints()
                model=PPO('MlpPolicy',Monitor(env,str(dest/'monitor.csv')),seed=seed,device='cpu',gamma=1.,gae_lambda=1.,n_steps=1064,batch_size=133,learning_rate=.0003,ent_coef=0.,verbose=0)
                model.learn(total_timesteps=args.steps,callback=cb);model.save(dest/'final_actor')
                final=evaluate(lambda o:int(model.predict((o/SCALE).astype(np.float32),deterministic=True)[0]))
                write(dest/'final_evaluation.json',final)
                best=cb.best if math.isfinite(cb.best) else None
                summary['training'].append({'mode':mode,'seed':seed,'actual_steps':model.num_timesteps,'final_J_s':final['final'].get('total_objective_s'),'best_checkpoint_J_s':best,'best_improvement_over_best_baseline_s':None if best is None else best_base-best,'qualification':'training-domain checkpoint selection only'})
                write(out/'summary.json',summary);env.close()
    write(out/'summary.json',summary)
    import zipfile
    with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(out.parent))
    print(json.dumps(summary,indent=2));print('SHARE THIS ZIP:',str(out)+'.zip')
if __name__=='__main__':main()
