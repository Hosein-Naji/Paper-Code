"""Bounded training-only policy probes and saved-path readback; no rollout."""
import copy
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm, qmc

from .common import *
from .agent import Actor, Agent
from .environment import Panel
from experiments.final_rl_bakeoff.sac_runtime import Actor as OldActor
from experiments.foundation_revision_20261024.contracts import observation
from experiments.foundation_revision_20261024.accounting import daily_close, action_to_holdings

DIAG = OUT/'diagnostics'

def equal(a, b, where='root'):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a, b):
            raise AssertionError(where)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=where)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(where+' keys')
        for k in a:
            equal(a[k], b[k], where+'/'+str(k))
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(where+' length')
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, where+'/'+str(i))
    elif a != b:
        raise AssertionError(where)

def latent_sample(actor, obs, eps):
    mu, logs = actor.distribution(obs)
    scaled = logs.exp()*eps
    z = mu+torch.cat([scaled[:, :12]@actor.alr_chol.T, scaled[:, -1:]], -1)
    action, logdet = actor.transform(z)
    raw_comp = (-.5*(eps[:, :12].square()+math.log(2*math.pi))).sum(1, keepdim=True)
    raw_comp -= logs[:, :12].sum(1, keepdim=True)+actor.alr_logdet
    raw_exp = -.5*(eps[:, -1:].square()+math.log(2*math.pi))-logs[:, -1:]
    comp_det = F.log_softmax(torch.cat([z[:, :12], torch.zeros_like(z[:, :1])], -1), -1).sum(1, keepdim=True)
    exp_det = F.logsigmoid(z[:, -1:])+F.logsigmoid(-z[:, -1:])
    return action, raw_comp+raw_exp-logdet, z, logs, raw_comp-comp_det, raw_exp-exp_det

def density_checks(budget):
    actor = Actor(60, 13).double()
    old = OldActor(60, 13).double()
    gen = np.random.default_rng(7007)
    rows=[]
    for scale in (.1, 1., 5., 12.):
        for _ in range(4):
            budget.tick()
            mu = gen.normal(0, .4, 13)
            logs = gen.uniform(-1.5, .8, 13)
            eps = gen.normal(size=13)
            eps *= scale
            L = actor.alr_chol.numpy()
            z = mu+np.r_[L@(np.exp(logs[:12])*eps[:12]), np.exp(logs[-1])*eps[-1]]
            tensor = torch.tensor(z, dtype=torch.float64, requires_grad=True)
            def independent_map(x):
                unnormalized = torch.exp(x[:12])
                first12 = unnormalized/(1+unnormalized.sum())
                e = 1/(1+torch.exp(-x[12:]))
                return torch.cat([first12, e])
            J = torch.autograd.functional.jacobian(independent_map, tensor)
            _, logabs = torch.linalg.slogdet(J)
            _, actual = actor.transform(tensor)
            error=float(abs(actual-logabs))
            # Near saturated double points, direct determinant is ill-conditioned.
            interior = np.max(abs(z)) < 12
            if interior and error > 2e-8:
                raise AssertionError('Independent transform Jacobian mismatch')
            C = L@np.diag(np.exp(2*logs[:12]))@L.T
            expected = multivariate_normal.logpdf(z[:12], mean=mu[:12], cov=C)
            expected += norm.logpdf(z[-1], loc=mu[-1], scale=np.exp(logs[-1]))
            raw = -.5*np.sum(eps**2+math.log(2*math.pi))-logs.sum()-float(actor.alr_logdet)
            # The inherited constant buffer was formed in float32 before
            # promotion to double; allow its <=2e-6 rounding, not saturation.
            if abs(expected-raw)>2e-6:
                raise AssertionError('Independent correlated Gaussian density mismatch')
            rows.append({'latent_max_abs':float(abs(z).max()),'interior':bool(interior),
                         'Jacobian_logdet_error':error,'Gaussian_log_density_error':abs(expected-raw)})
    near=[]
    for value in (0., 8., 17., 20., 40., -20., -80.):
        z=torch.zeros(13, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():z[-1]=value
        action, stable=Actor(60,13).transform(z)
        _, previous=OldActor(60,13).transform(z)
        gradient=torch.autograd.grad(stable,z)[0][-1]
        expected = -np.logaddexp(0.,-value)-np.logaddexp(0.,value)-13*math.log(13)
        near.append({'exposure_logit':value,'returned_exposure':float(action[-1]),
                     'stable_logdet':float(stable),'old_logdet':float(previous),
                     'old_minus_stable':float(previous-stable),'exposure_logdet_gradient':float(gradient),
                     'stable_vs_float64_reference':abs(float(stable)-expected)})
    if abs(next(r for r in near if r['exposure_logit']==20)['old_minus_stable']) < 10:
        raise AssertionError('Expected old saturation defect not reproduced')
    # Unequal scales independently demonstrate the realized covariance ordering.
    logs=np.linspace(-1,1,12);L=actor.alr_chol.numpy()
    actual_cov=L@np.diag(np.exp(2*logs))@L.T
    alternate=np.diag(np.exp(logs))@(L@L.T)@np.diag(np.exp(logs))
    sign=[]
    for H in (-27.,-25.,-23.):
        logalpha=torch.tensor(math.log(.001),dtype=torch.float64,requires_grad=True)
        lp=torch.tensor(-H,dtype=torch.float64,requires_grad=True)
        loss=-(logalpha*(lp.detach()-25.))
        gradient=torch.autograd.grad(loss,logalpha)[0]
        after=float(logalpha-.01*gradient)
        direction='increase' if after>float(logalpha) else 'decrease' if after<float(logalpha) else 'unchanged'
        expected='increase' if H< -25 else 'decrease' if H> -25 else 'unchanged'
        if direction!=expected:raise AssertionError('Temperature direction')
        sign.append({'controlled_entropy':H,'target':-25,'direction':direction,'logalpha_gradient':float(gradient),'lp_detached':lp.grad is None})
    result={'passed':True,'coordinates':'dw_1...dw_12 de, with w_13=1-sum(first12); not ambient 14-dimensional volume',
            'interior_independent_checks':rows,'saturation':near,
            'sampling_covariance':'L diag(sigma^2) L.T; determinant det(L)*prod(sigma)',
            'unequal_scale_covariance_difference_from_diag_sigma_L':float(abs(actual_cov-alternate).max()),
            'temperature_direction':sign,'confirmed_defect':'Old output-log clamping after float32 sigmoid saturation changes log density and its gradient.',
            'repair':'Latent log_softmax/logsigmoid Jacobian; same forward action and coordinates.',
            'fresh_R0_required':True,'source':'https://arxiv.org/html/1812.05905v2, sections 5 and C; independent project-specific calculation'}
    save(DIAG/'DENSITY_TEMPERATURE.json',result)
    return result

def family_entropy(budget):
    """Fixed QMC integration, bounded 26-parameter optimization, held-out scrambles."""
    L=Actor(60,13).double().alr_chol.detach()
    logdet=float(torch.linalg.slogdet(L)[1])
    eps=torch.tensor(norm.ppf(qmc.Sobol(13,scramble=True,seed=707).random_base2(11)),dtype=torch.float64)
    normal_constant=13*.5*math.log(2*math.pi*math.e)+logdet
    calls=[0]
    def entropy(mu,logs,draws):
        scaled=draws*logs.exp()
        z=mu+torch.cat([scaled[:,:12]@L.T,scaled[:,-1:]],-1)
        comp=F.log_softmax(torch.cat([z[:,:12],torch.zeros_like(z[:,:1])],-1),-1).sum(1)
        exposure=F.logsigmoid(z[:,-1])+F.logsigmoid(-z[:,-1])
        HC=12*.5*math.log(2*math.pi*math.e)+logdet+logs[:12].sum()+comp.mean()
        HE=.5*math.log(2*math.pi*math.e)+logs[-1]+exposure.mean()
        return HC+HE,HC,HE
    teacher=np.asarray(read(OLD/'TEACHER_EXPERT.json')['latent_target'])
    cases=[('free_mean',None),('equal_mean',np.zeros(13)),('fixed_teacher_mean',teacher)]
    records=[]
    for label,fixed in cases:
        for start in ([0.,.7] if fixed is None else [.4]):
            budget.tick();before=calls[0]
            initial=np.r_[np.zeros(13),np.full(13,start)] if fixed is None else np.full(13,start)
            def objective(x):
                calls[0]+=1
                if calls[0]%20==0:budget.tick()
                p=torch.tensor(x,dtype=torch.float64,requires_grad=True)
                mu=p[:13] if fixed is None else torch.tensor(fixed,dtype=torch.float64)
                logs=p[13:] if fixed is None else p
                value=entropy(mu,logs,eps)[0]
                grad=torch.autograd.grad(value,p)[0]
                return -float(value),-grad.numpy()
            result=minimize(objective,initial,method='L-BFGS-B',jac=True,
                            bounds=([(-16,16)]*13+[(-5,2)]*13 if fixed is None else [(-5,2)]*13),
                            options={'maxiter':100,'maxfun':180,'ftol':1e-10,'gtol':1e-6})
            mu=result.x[:13] if fixed is None else fixed
            logs=result.x[13:] if fixed is None else result.x
            held=[]
            for seed in (1707,2707,3707,4707):
                e=torch.tensor(norm.ppf(qmc.Sobol(13,scramble=True,seed=seed).random_base2(13)),dtype=torch.float64)
                h,hc,he=entropy(torch.tensor(mu),torch.tensor(logs),e)
                held.append({'H':float(h),'composition':float(hc),'exposure':float(he)})
            values=np.array([v['H'] for v in held])
            records.append({'case':label,'start_logstd':start,'success':bool(result.success),'message':str(result.message),
                            'iterations':result.nit,'evaluations':calls[0]-before,'mu':mu,'logstd':logs,
                            'heldout':held,'heldout_H_mean':float(values.mean()),
                            'scramble_mean_standard_error':float(values.std(ddof=1)/2),
                            'target_feasible_witness':{'-25':bool(values.mean()>-25),'-30':bool(values.mean()>-30)}})
    output={'passed':True,'H_support_max':-math.lgamma(13),'target20_distance_below_support_max':20-math.lgamma(13),
            'coordinate_convention':'first12 simplex weights plus exposure; Gaussian L diag(sigma) noise',
            'optimization':'fixed scrambled Sobol 2048 points, L-BFGS-B; maxiter100/maxfun180 per start; logs[-5,2], free means[-16,16]',
            'total_objective_evaluations':calls[0],'validation':'4 independent 8192-point scrambles per solution; SE across scramble means',
            'cases':records,'limitation':'Numerical witnesses/local maxima in a bounded box, not proof of global maximum or impossibility.',
            'teacher_tradeoff':'Fixed concentrated mean can support a much lower maximum than near-equal mean; automatic targets may move the learned mean. T25 tests this rather than assuming teacher preservation.'}
    save(DIAG/'ENTROPY_FAMILY.json',output)
    return output

def fixed_probes(panel):
    tr=np.flatnonzero(panel.train)
    ids=np.unique(np.r_[tr[np.linspace(0,len(tr)-2,16).astype(int)],
                       tr[np.argsort(panel.z[tr])][np.linspace(0,len(tr)-1,16).astype(int)]])
    root=OLD/'pilot/jobs/RANDOM__seed11__B'
    pointer=read(root/'LATEST.json')
    state=torch.load(root/pointer['path'],map_location='cpu',weights_only=False)
    holdings=state['agent']['replay']['arrays']['obs'][:len(ids),46:].astype(np.float64)
    holdings/=holdings.sum(1,keepdims=True)
    save(DIAG/'TRAINING_PROBES.json',{'selection':'16 calendar-even plus 16 natural-z rank quantiles; fixed before policy diagnostics',
         'indices':ids,'dates':[str(panel.dates[i].date()) for i in ids],'holdings':holdings,
         'holding_source':'first recorded training replay holdings from RANDOM seed11 B, renormalized only for probe construction',
         'training_only':True,'not_a_causal_intervention':True})
    return ids,holdings

def flatten_grad(loss,parameters,*,retain=True):
    grads=torch.autograd.grad(loss,parameters,retain_graph=retain,allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for p,g in zip(parameters,grads)]

def gradient_summary(agent,obs,eps):
    action,lp,_,_,_,_=latent_sample(agent.actor,obs,eps)
    softq=torch.minimum(agent.q1(obs,action),agent.q2(obs,action))
    params=list(agent.actor.parameters());names=[n for n,_ in agent.actor.named_parameters()]
    entropy=flatten_grad((agent.alpha*lp).mean(),params)
    qgrad=flatten_grad(-softq.mean(),params)
    def norm(gs):return float(torch.sqrt(sum(g.double().square().sum() for g in gs)))
    e,q=norm(entropy),norm(qgrad)
    dot=float(sum((g.double()*h.double()).sum() for g,h in zip(entropy,qgrad)))
    groups={}
    for label,selector in [('mu_composition',lambda n:n.startswith('mu.')),('logstd_composition',lambda n:n.startswith('log_std.'))]:
        a=[];b=[];ea=[];qa=[]
        for n,g,h in zip(names,entropy,qgrad):
            if selector(n):a.append(g[:12]);b.append(h[:12]);ea.append(g[-1:]);qa.append(h[-1:])
        groups[label]={'entropy_norm':norm(a),'soft_Q_norm':norm(b),
                       'exposure_entropy_norm':norm(ea),'exposure_soft_Q_norm':norm(qa)}
    return {'entropy_gradient_norm':e,'negative_soft_Q_gradient_norm':q,
            'cosine_alignment':dot/(e*q) if e*q>0 else None,'entropy_over_soft_Q_norm':e/q if q>0 else None,
            'head_groups':groups,'Q_is_not_pure_financial_value':True}

def policy_checks(budget):
    panel=Panel();checks=panel.verify();ids,holdings=fixed_probes(panel)
    records=[];sensitivity=[];teacher_bridges=[]
    for recipe in ('RANDOM','COMMON_TEACHER'):
        for seed in SEEDS:
            for arm in ARMS:
                budget.tick();job=f'{recipe}__seed{seed}__{arm}';root=OLD/'pilot/jobs'/job
                pointer=read(root/'LATEST.json')
                if sha(root/pointer['path'])!=pointer['sha256']:raise ValueError('Saved policy hash')
                saved=torch.load(root/pointer['path'],map_location='cpu',weights_only=False)
                obs=np.stack([observation(panel.B[i],panel.X[i],panel.z[i],h,arm) for i,h in zip(ids,holdings)])
                cfg=engineering_config('T25' if recipe=='COMMON_TEACHER' else 'R0')
                agent=Agent(seed,cfg)
                q0={n:copy.deepcopy(getattr(agent,n).state_dict()) for n in ('q1','q2')}
                for point in (0,50000):
                    actor_state=torch.load(root/f'actor_{point:06d}.pt',map_location='cpu',weights_only=False)['actor']
                    agent.actor.load_state_dict(actor_state)
                    for name in ('q1','q2'):getattr(agent,name).load_state_dict(q0[name] if point==0 else saved['agent']['networks'][name])
                    with torch.no_grad():agent.log_alpha.copy_(torch.tensor(math.log(.001)) if point==0 else saved['agent']['log_alpha'])
                    x=torch.tensor(obs);gen=torch.Generator().manual_seed(70707)
                    eps=torch.randn((len(x)*128,13),generator=gen)
                    with torch.no_grad():
                        deterministic=agent.actor.sample(x,gen,True)[0]
                        repeated=x.repeat_interleave(128,0)
                        action,lp,z,logs,lpc,lpe=latent_sample(agent.actor,repeated,eps)
                        aa=action.reshape(len(x),128,14);mean=aa.mean(1)
                        executed=torch.cat([aa[:,:,:13]*aa[:,:,-1:],1-aa[:,:,-1:]],-1)
                        detw=torch.cat([deterministic[:,:13]*deterministic[:,-1:],1-deterministic[:,-1:]],-1)
                        raw_logs=agent.actor.log_std(agent.actor.trunk(x))
                        old=OldActor(60,13);old.load_state_dict(actor_state)
                        old_action,old_lp,_,_,_,_=latent_sample(old,repeated,eps)
                        if not torch.equal(action,old_action):raise AssertionError('Forward-action teacher/weight compatibility')
                        stochastic_delta=float((old_lp-lp).abs().max())
                    record={'job_id':job,'checkpoint':point,'alpha':float(agent.alpha),
                            'MC_draws_per_training_state':128,'training_states':len(x),
                            'entropy':float(-lp.mean()),'composition_entropy':float(-lpc.mean()),'exposure_entropy':float(-lpe.mean()),
                            'MC_entropy_standard_error':float(lp.std()/math.sqrt(len(lp))),
                            'deterministic_vs_MC_mean_full_portfolio_L1':float((detw-executed.mean(1)).abs().sum(1).mean()),
                            'deterministic_exposure_mean':float(deterministic[:,-1].mean()),'MC_exposure_mean':float(action[:,-1].mean()),
                            'stochastic_composition_HHI_mean':float(action[:,:13].square().sum(1).mean()),
                            'exact_exposure_endpoint_fraction':float(((action[:,-1]==0)|(action[:,-1]==1)).float().mean()),
                            'logstd_lower_clamp_fraction':float((raw_logs<=-5).float().mean()),
                            'logstd_upper_clamp_fraction':float((raw_logs>=2).float().mean()),
                            'maximum_old_new_log_density_difference_same_actions':stochastic_delta,
                            'deterministic_action':deterministic.numpy(),'MC_mean_action':mean.numpy(),
                            'MC_mean_executed_weights':executed.mean(1).numpy()}
                    ep=torch.randn((len(x),13),generator=torch.Generator().manual_seed(90907))
                    record['actor_gradient']=gradient_summary(agent,x,ep)
                    records.append(record)
                    # Gradient plumbing on the actual training X/z range.
                    xx=x.clone().requires_grad_(True)
                    action2,_,_,_,_,_=latent_sample(agent.actor,xx,ep)
                    score=action2[:,0].sum()+action2[:,-1].sum()
                    g=torch.autograd.grad(score,xx)[0]
                    weights=agent.actor.trunk[0].weight.detach()
                    sensitivity.append({'job_id':job,'checkpoint':point,'natural_training_z_range':[float(panel.z[ids].min()),float(panel.z[ids].max())],
                        'supplied_z_range':[float(x[:,45].min()),float(x[:,45].max())],
                        'z_input_gradient_abs_mean':float(g[:,45].abs().mean()),
                        'X_input_gradient_abs_mean':float(g[:,17:34].abs().mean()),
                        'z_first_layer_weight_norm':float(weights[:,45].norm()),
                        'X_first_layer_weight_norm':float(weights[:,17:34].norm()),
                        'critic_z_first_layer_weight_norm':float(agent.q1.net[0][0].weight[:,45].norm()),
                        'absent_X_is_zero':bool((x[:,17:34]==0).all()) if arm in ('B','Bz') else None,
                        'absent_z_is_zero':bool((x[:,45]==0).all()) if arm in ('B','BX') else None,
                        'inputs_are_natural_dated_features':True,'gradient_is_local_plumbing_not_causal_effect':True})
                del saved,agent
    # Reuse only actor parameter states; no refitting/optimizer/replay migration.
    for seed in SEEDS:
        dest=OLD/'pilot/teachers'/f'seed{seed}';meta=read(dest/'COMPLETE.json')
        if not meta['clone_gate_passed'] or sha(dest/'teacher_actor.pt')!=meta['actor_sha256']:
            raise ValueError('Teacher bridge fails original gate/hash')
        state=torch.load(dest/'teacher_actor.pt',map_location='cpu',weights_only=False)['actor']
        a,b=OldActor(60,13),Actor(60,13);a.load_state_dict(state);b.load_state_dict(state)
        x=torch.tensor(np.stack([observation(panel.B[i],panel.X[i],panel.z[i],h,'B') for i,h in zip(ids,holdings)]))
        for deterministic in (True,False):
            g1,g2=torch.Generator().manual_seed(1717),torch.Generator().manual_seed(1717)
            equal(a.sample(x,g1,deterministic)[0],b.sample(x,g2,deterministic)[0])
        teacher_bridges.append({'seed':seed,'path':str((dest/'teacher_actor.pt').relative_to(ROOT)),
            'sha256':sha(dest/'teacher_actor.pt'),'original_clone_gate_passed':True,
            'architecture_and_state_dict_match':True,'forward_actions_exact_on_fixed_training_probes':True,
            'density_log_Jacobian_corrected_not_claimed_identical':True,
            'only_actor_parameters_reused':True,'fresh_critics_optimizers_replay_required':True})
    save(DIAG/'POLICY_PROBES.json',{'passed':True,'records':records,'input_checks':checks,
         'probe_scope':'fixed training-only inputs/holdings; no validation rollout; MC uncertainty conditional on fixed probes'})
    save(DIAG/'FEATURE_USE.json',{'passed':True,'records':sensitivity,
         'limitation':'Input gradients on arm-masked slots are not treatment effects; absent slots remain zero in supplied observations.'})
    save(OUT/'TEACHER_REUSE_CERTIFICATE.json',{'passed':True,'bridges':teacher_bridges})
    return records

def immediate_sensitivity(budget):
    panel=Panel();ids,hset=fixed_probes(panel);rows=[]
    env=panel.environment('BXz',11)
    for idx,h in zip(ids[:12],hset[:12]):
        if idx>=env.last:continue
        budget.tick();env.reset(start=min(int(idx),int(env.starts[-1])),initial_holdings=h)
        s=env.state();a=np.r_[np.full(13,1/13),.5]
        # Direct independent kernel ledger for a single valid signal interval.
        start=env.positions[env.ptr]+1;end=env.positions[env.ptr+1]+1
        def reward(action):
            hold=s['h'].copy();wealth=float(s['wealth']);nets=[];fees=[]
            for k in range(start,end):
                hold,wealth,row=daily_close(hold,wealth,env.returns[k],env.rf[k],
                    target=action_to_holdings(action) if k==start else None)
                nets.append(row['net_return']);fees.append(row['fee_fraction_pretrade_wealth'])
            r=np.asarray(nets)
            return float(np.log1p(r).sum()-2.5*(r*r).sum()),sum(fees)
        derivatives=[]
        for coordinate in (0,1,11,13):
            plus,minus=a.copy(),a.copy();delta=1e-4
            if coordinate<13:
                plus[coordinate]+=delta;plus[12]-=delta
                minus[coordinate]-=delta;minus[12]+=delta
            else:plus[13]+=delta;minus[13]-=delta
            rp,fp=reward(plus);rm,fm=reward(minus)
            derivatives.append({'coordinate':coordinate,'net_reward_derivative':(rp-rm)/(2*delta),
                                'fee_fraction_derivative':(fp-fm)/(2*delta)})
        rows.append({'signal':str(env.signals[env.ptr].date()),'base_reward':reward(a)[0],'finite_difference':derivatives})
    save(DIAG/'IMMEDIATE_REWARD_SENSITIVITY.json',{'passed':True,'rows':rows,
        'delta':1e-4,'uses_only_training_returns':True,'environment_step_calls':0,
        'interpretation':'Immediate reward/cost derivative, not long-run financial value or causal regime effect; fee kinks can make derivatives one-sided-sensitive.'})

def saved_path_rewards_and_coverage(budget):
    rows=[]
    for root in sorted((OLD/'pilot/jobs').iterdir()):
        for point in CHECKPOINTS:
            budget.tick();p=root/'validation'/f'update_{point:06d}'
            d=pd.read_parquet(p/'daily_path.parquet');m=read(p/'METRICS.json')
            r=d.net_return.to_numpy();rf=d.RF.to_numpy()
            rows.append({'kind':'policy','job_id':root.name,'checkpoint':point,
                         'log_net_growth':float(np.log1p(r).sum()),'quadratic_penalty':float(2.5*(r*r).sum()),
                         'raw_financial_reward':float((np.log1p(r)-2.5*r*r).sum()),
                         'cash_RF_same_surrogate':float((np.log1p(rf)-2.5*rf*rf).sum()),
                         'excess_over_cash_surrogate':float((np.log1p(r)-2.5*r*r).sum()-(np.log1p(rf)-2.5*rf*rf).sum()),
                         'weekly_excess_Sharpe':m['weekly_excess_Sharpe_sqrt52'],
                         'fee_fraction_sum':float(d.fee_fraction_pretrade_wealth.sum()),
                         'gross_log_growth_minus_net':float(np.log1p(d.gross_return).sum()-np.log1p(r).sum())})
    for root in sorted((OLD/'pilot/benchmarks').iterdir()):
        if not root.is_dir():continue
        d=pd.read_parquet(root/'daily_path.parquet');m=read(root/'METRICS.json');r=d.net_return.to_numpy()
        rows.append({'kind':'benchmark','job_id':root.name,'checkpoint':None,
                     'log_net_growth':float(np.log1p(r).sum()),'quadratic_penalty':float(2.5*(r*r).sum()),
                     'raw_financial_reward':float((np.log1p(r)-2.5*r*r).sum()),
                     'weekly_excess_Sharpe':m['weekly_excess_Sharpe_sqrt52']})
    frame=pd.DataFrame(rows);csv_save(DIAG/'SAVED_PATH_REWARD_ALIGNMENT.csv',frame)
    final=frame[(frame.kind=='benchmark')|(frame.checkpoint==50000)].copy()
    final['reward_rank']=final.raw_financial_reward.rank(ascending=False,method='min')
    final['Sharpe_rank']=final.weekly_excess_Sharpe.rank(ascending=False,method='min')
    csv_save(DIAG/'SAVED_PATH_REWARD_RANKINGS.csv',final)
    panel=Panel();env=panel.environment('B',11);N=env.last;starts=env.starts
    inclusion=np.array([max(0,min(t,int(starts[-1]))-max(int(starts[0]),t-env.chunk+1)+1) for t in range(N)])
    explicit=np.zeros(N,dtype=int)
    for start in starts:explicit[start:start+env.chunk]+=1
    np.testing.assert_array_equal(inclusion,explicit)
    coverage=[]
    for root in sorted((OLD/'pilot/jobs').iterdir()):
        c=read(root/'TRAINING_COVERAGE.json');seed=int(root.name.split('__seed')[1].split('__')[0])
        rng=np.random.default_rng(env.stream_seeds[3] if seed==11 else panel.environment('B',23).stream_seeds[3])
        n=c['repeat_transition_total'];counts=np.zeros(N,dtype=int);left=n
        while left:
            start=int(rng.choice(starts));take=min(left,env.chunk);counts[start:start+take]+=1;left-=take
        actual=np.array([c['date_counts'].get(str(d.date()),0) for d in env.signals[:N]])
        np.testing.assert_array_equal(counts,actual)
        missing=[str(d.date()) for d,n in zip(env.signals[:N],actual) if n==0]
        coverage.append({'job_id':root.name,'exact_rng_schedule_counts_match':True,'missing_dates':missing,
                         'all_dates_reachable':bool((inclusion>0).all()),'unique_dates':int((actual>0).sum())})
    csv_save(DIAG/'EXPECTED_SAMPLING_INCLUSION.csv',pd.DataFrame({'signal':env.signals[:N],
              'windows_including_transition':inclusion,'inclusion_probability_per_full_chunk':inclusion/len(starts),
              'expected_visits_55000_approx':55000*inclusion/(len(starts)*52)}))
    save(DIAG/'COVERAGE_AND_REWARD_READBACK.json',{'passed':True,'paths_read':len(rows),'coverage':coverage,
         'indexing_bug_found':False,'sampler_retained':True,
         'future_remedy':'Stratify or reweight complete-window starts/transition sampling to cover boundaries; changes effective date weights and needs a separately declared comparison, never wrap financial dates.',
         'reward_alignment':'Reward includes RF and cost-aware growth/quadratic risk; weekly excess Sharpe compounds RF separately and normalizes by volatility. It is not the same objective.',
         'rank_correlation_final_reward_Sharpe':float(final.raw_financial_reward.rank().corr(final.weekly_excess_Sharpe.rank())),
         'no_new_validation_rollouts':True})

def run(case):
    DIAG.mkdir(parents=True,exist_ok=True)
    file={'density':'DENSITY_TEMPERATURE.json','family':'ENTROPY_FAMILY.json',
          'policies':'POLICY_PROBES.json','sensitivity':'IMMEDIATE_REWARD_SENSITIVITY.json',
          'readback':'COVERAGE_AND_REWARD_READBACK.json'}[case]
    if (DIAG/file).exists():
        raise RuntimeError('Diagnostic result exists; preserve and record an amendment before rerun')
    with DiagnosticBudget(case) as budget:
        {'density':density_checks,'family':family_entropy,'policies':policy_checks,
         'sensitivity':immediate_sensitivity,'readback':saved_path_rewards_and_coverage}[case](budget)
    print('Completed bounded diagnostic:',case,flush=True)
