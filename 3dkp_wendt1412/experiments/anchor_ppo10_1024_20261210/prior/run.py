"""Frozen train/validation/test protocol. Run from this isolated directory."""
import argparse, concurrent.futures, hashlib, importlib.metadata, json, os, random
import statistics, subprocess, time, traceback
from pathlib import Path
import numpy as np
import torch
from improved_ppo import ImprovedPPO as RecurrentPPO
from stable_baselines3.common.logger import configure
from environment import ROOT, INPUT, CORES, audit
from controller_utils import save
from ppo import create_model, vector_env, configure_batch, evaluate_batch

def native_episode(folder, seed, core, budget):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with folder.with_suffix('.stderr').open('w') as err:
        subprocess.run(['taskset','-c',str(core),str(ROOT/'anchor_sa'),'--input',str(INPUT),
            '--output',str(folder),'--seed',str(seed),'--seconds',str(budget),
            '--cooling-time-scale',str(budget/900.)], check=True, stdout=err, stderr=err,
            timeout=budget+30)
    return audit(folder, budget, controlled=False)['revenue']

def clean_metrics(metrics):
    return {str(k): (float(v) if np.isscalar(v) and not isinstance(v,str) else str(v))
            for k,v in metrics.items()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget',type=float,default=10)
    parser.add_argument('--interval',type=float,default=.5)
    parser.add_argument('--batches',type=int,default=128)
    parser.add_argument('--suite',default='suite')
    args = parser.parse_args()
    assert args.batches >= 2 and args.batches % 2 == 0
    horizon = round(args.budget/args.interval)
    assert horizon*args.interval == args.budget
    suite = ROOT/args.suite
    suite.mkdir()
    torch.set_num_threads(1)
    start = time.time()
    replicas = [101,202]
    previous=ROOT.parent.parent/'anchor_ppo10_geometric_pair_20261210'/ROOT.name
    checkpoints=[32,64,96,128]
    assert args.batches==128
    validation_seeds = list(range(82001,82009))
    test_seeds = list(range(74001,74065))
    source_files = sorted([*ROOT.glob('assets/*'), *ROOT.glob('*.py'), *ROOT.glob('src/*'), *ROOT.glob('reference/*.py'), INPUT])
    manifest = dict(status='running', started_unix=start, pid=os.getpid(), instance=INPUT.name,
        rotations=True, budget_seconds=args.budget, interval_seconds=args.interval,
        decisions=horizon, cores=CORES, controller_core=22, model_seeds=replicas,
        training_episodes_per_model=args.batches*8, batches_per_model=args.batches,
        checkpoints=[0,8,16,*checkpoints], resumed_after_episodes=128, validation_seeds=validation_seeds,
        test_seeds=test_seeds, training_seed_formula='17000000 + model_seed*10000 + batch*8 + lane',
        terminal_reward='best-ever feasible profit / 10000; all earlier rewards zero',
        gamma=1, gae_lambda=1, critic='offline-pretrained normalized LSTM; max(current best,predicted final); separate supervised updates after actor updates',
        action='Gaussian residual around geometric112to28 schedule; sigmoid bounds; nonmonotone allowed',
        selection='best trained checkpoint and deterministic/stochastic mode on validation; initial fallback reported separately',
        inference_and_ipc_inside_budget=True, policy_training_outside_budget=True,
        versions={p:importlib.metadata.version(p) for p in ['torch','numpy','gymnasium','sb3-contrib','stable_baselines3']},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        estimated_runtime_seconds=(2*(args.batches-16)+16+56)*args.budget)
    save(suite/'manifest.json',manifest)
    status = dict(status='running', started_unix=start)
    def update(**fields):
        status.update(fields, updated_unix=time.time())
        save(suite/'status.json',status)
        print(json.dumps(status),flush=True)
    vec = None
    try:
        vec = vector_env(args.budget,args.interval)
        models = {}
        for replica in replicas:
            folder = suite/f'model{replica}'
            folder.mkdir()
            models[replica] = RecurrentPPO.load(previous/'suite'/f'model{replica}'/'checkpoint16',env=vec,device='cpu')
            assert len(models[replica].recent_episodes)==4
            assert models[replica].num_timesteps==2560
            models[replica].set_logger(configure(str(folder/'logs'),['csv','json']))
            for checkpoint in [0,8,16]:
                import shutil
                shutil.copy2(previous/'suite'/f'model{replica}'/f'checkpoint{checkpoint}.zip',folder/f'checkpoint{checkpoint}.zip')
        training = json.loads((previous/'suite/training.json').read_text())
        validation = json.loads((previous/'suite/validation.json').read_text())
        save(suite/'training.json',training)
        save(suite/'validation.json',validation)
        for batch in range(17,args.batches+1):
            # Alternate the order so load/clock drift does not always favor one learner.
            for replica in replicas[::1 if batch%2 else -1]:
                model = models[replica]
                seeds = [17000000+replica*10000+batch*8+i for i in range(8)]
                torch.manual_seed(replica*100000+batch)
                np.random.seed(replica*100000+batch)
                folder = suite/f'model{replica}'/f'train{batch:03d}'
                configure_batch(vec,folder,seeds)
                model.set_env(vec,force_reset=True)
                update(phase='training', model_seed=replica,batch=batch)
                model.learn(horizon*8,reset_num_timesteps=False)
                metrics = clean_metrics(model.logger.name_to_value)
                model.logger.dump(model.num_timesteps)
                profits = [json.loads((folder/f'seed{s}'/'result.json').read_text())['revenue'] for s in seeds]
                row = dict(model_seed=replica,batch=batch,profits=profits,mean=statistics.mean(profits),
                    metrics=metrics,policy_std=float(model.policy.log_std.exp().item()))
                training.append(row)
                save(suite/'training.json',training)
                model.save(suite/f'model{replica}'/'latest')
                if batch in checkpoints:
                    model.save(suite/f'model{replica}'/f'checkpoint{batch}')
                update(completed_training_episodes=len(training)*8,last_training_mean=row['mean'])
                if batch in checkpoints:
                    for deterministic in [True,False]:
                        mode='deterministic' if deterministic else 'stochastic'
                        update(phase='validation',model_seed=replica,checkpoint=batch,mode=mode)
                        destination=suite/'validation'/f'model{replica}_c{batch}_{mode}'
                        profits=evaluate_batch(model,vec,destination,validation_seeds,deterministic,880001)
                        validation.append(dict(model_seed=replica,checkpoint=batch,deterministic=deterministic,
                            profits=profits,mean=statistics.mean(profits)))
                        save(suite/'validation.json',validation)

        selections = {}
        for replica in replicas:
            candidates = [r for r in validation if r['model_seed']==replica]
            best_trained = max([r for r in candidates if r['checkpoint']>0],key=lambda r:r['mean'])
            best_all = max(candidates,key=lambda r:r['mean'])
            selections[str(replica)] = dict(trained=best_trained,including_initial=best_all,
                validation_selected_initial=best_all['checkpoint']==0)
        save(suite/'selection.json',selections)
        eval_models = {'reference':RecurrentPPO.load(suite/'model101'/'checkpoint0',device='cpu'), 'noisy_prior':RecurrentPPO.load(suite/'model101'/'checkpoint0',device='cpu')}
        for replica in replicas:
            pick = selections[str(replica)]['trained']
            eval_models[f'ppo{replica}'] = RecurrentPPO.load(suite/f'model{replica}'/f"checkpoint{pick['checkpoint']}",device='cpu')
        final_modes={}
        for replica in replicas:
            final_modes[str(replica)]=max([v for v in validation if v['model_seed']==replica and v['checkpoint']==128],key=lambda v:v['mean'])['deterministic']
            eval_models[f'final{replica}']=RecurrentPPO.load(suite/f'model{replica}'/'checkpoint128',device='cpu')
        save(suite/'final_modes.json',final_modes)
        results = {name:[] for name in ['native','reference','noisy_prior','ppo101','ppo202','final101','final202']}
        for block in range(8):
            seeds = test_seeds[block*8:(block+1)*8]
            order = list(results)
            random.Random(2718+block).shuffle(order)
            for name in order:
                update(phase='test',method=name,block=block)
                folder = suite/'test'/name
                if name == 'native':
                    with concurrent.futures.ThreadPoolExecutor(8) as pool:
                        futures = [pool.submit(native_episode,folder/f'seed{s}',s,c,args.budget) for s,c in zip(seeds,CORES)]
                        profits = [f.result() for f in futures]
                else:
                    deterministic = final_modes[name[5:]] if name.startswith('final') else False if name=='noisy_prior' else (True if name=='reference' else selections[name[3:]]['trained']['deterministic'])
                    profits = evaluate_batch(eval_models[name],vec,folder,seeds,deterministic,990001+block)
                results[name].extend(profits)
                save(suite/'test_results.json',results)
        from report import make_report
        make_report(suite)
        update(status='complete',phase='complete',finished_unix=time.time())
    except BaseException:
        update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        if vec is not None:
            vec.close()

if __name__ == '__main__':
    main()
