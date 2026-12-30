"""Restricted Gen 9 3v3 Singles with 12-Pokemon pool + HAND-WRITTEN PPO.

Training curriculum: random/max-power/type-aware scripted opponents, followed by
historical self-play against frozen previous PPO checkpoints (not simultaneous
self-play). Works with poke-env==0.16.1 and local Showdown custom format.

  python prototype_3v3.py check-pool
  python prototype_3v3.py smoke --battles 12
  python prototype_3v3.py train --steps 10000 --eval-every 5000
  python prototype_3v3.py train --steps 80000 --resume runs/3v3/training_checkpoint.pt
  python prototype_3v3.py evaluate --weights runs/3v3/policy.pt --opponent typebot --battles 200
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import random
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from poke_env.battle import AbstractBattle
from poke_env.environment import SinglesEnv, SingleAgentWrapper
from poke_env.player import RandomPlayer, MaxBasePowerPlayer, SimpleHeuristicsPlayer
from poke_env.player.battle_order import ForfeitBattleOrder, _EmptyBattleOrder
from poke_env.ps_client import AccountConfiguration
from poke_env.ps_client.server_configuration import ServerConfiguration

from pool import SETS, SPECIES, pack_team, sample_team, static_checks
from features import LEGACY_N_FEATURES, N_FEATURES, TEAM_SIZE, bad_matchup, battle_features, seed_all, species
from opponents import MixedOpponent, TypeAwarePlayer
from ppo import ACTION_COUNT, ARCHITECTURES, build_model, choose_action, as_tensors, load_policy, ppo_update

FORMAT = 'gen9rl3v3singles'
MAX_TURNS = 120
DEFAULT_SHOWDOWN_PORT = 8000

# Reward = change in (our HP fractions - their HP fractions) * hp
#        + (their faints - our faints) * faint, plus +/-win at the end.
# 'legacy' (the original): HP/faint shaping can total +/-12, more than the
# +/-5 for winning, so the agent is paid mostly to win each turn's damage
# race, and returns of up to +/-17 give the critic very large errors.
# 'win': winning (+/-1) dominates; HP/faint shaping nets only a few tenths in
# a typical game, and returns stay within about [-2, 2].
REWARDS = {
    'legacy': dict(hp_value=1.0, fainted_value=1.0, victory_value=5.0),
    'win': dict(hp_value=0.1, fainted_value=0.1, victory_value=1.0),
}
# Values a checkpoint saved before these options existed was trained with.
LEGACY_RESUME_DEFAULTS = dict(architecture='shared', reward='legacy', legacy_features=True)


class RichThreeVsThreeEnv(SinglesEnv):
    def __init__(self, reward='win', **kwargs):
        super().__init__(**kwargs)
        self.reward_weights = REWARDS[reward]
        self.observation_spaces = {
            agent: Box(low=-1.0,high=1.0,shape=(N_FEATURES,),dtype=np.float32)
            for agent in self.possible_agents
        }

    def embed_battle(self, battle: AbstractBattle) -> np.ndarray:
        if battle is self.battle2:  # the opponent never reads this vector
            return np.zeros(N_FEATURES,dtype=np.float32)
        return battle_features(battle)

    def calc_reward(self, battle: AbstractBattle) -> float:
        return self.reward_computing_helper(
            battle, number_of_pokemons=TEAM_SIZE, **self.reward_weights
        )


def server_configuration(port: int = DEFAULT_SHOWDOWN_PORT) -> ServerConfiguration:
    """Local Showdown server on `port`; port 8000 matches poke-env's default."""
    return ServerConfiguration(
        f'ws://localhost:{port}/showdown/websocket',
        'https://play.pokemonshowdown.com/action.php?',
    )


def make_env(opponent: str, port: int = DEFAULT_SHOWDOWN_PORT,
             reward: str = 'win', *,
             account_configurations: tuple[
                 AccountConfiguration, AccountConfiguration
             ] | None = None,
             save_replays: bool | str = False) -> SingleAgentWrapper:
    account_kwargs = {}
    if account_configurations is not None:
        account_kwargs = {
            'account_configuration1': account_configurations[0],
            'account_configuration2': account_configurations[1],
        }
    base = RichThreeVsThreeEnv(
        reward=reward,
        battle_format=FORMAT,
        server_configuration=server_configuration(port),
        team=pack_team(tuple(SPECIES[:3])),
        choose_on_teampreview=False,
        log_level=40,
        open_timeout=10.0,
        # Showdown runs on this machine, so keepalive pings only add a failure
        # mode: a stall over 20 s (busy CPU, slow shared disk) closed the
        # connection and left training waiting forever. A server that really
        # exits still closes the socket, which poke-env notices.
        ping_interval=None,
        challenge_timeout=45.0,
        save_replays=save_replays,
        **account_kwargs,
    )
    base.agent2.update_team(pack_team(tuple(SPECIES[3:6])))
    opponent_kwargs = dict(battle_format=FORMAT,start_listening=False)
    opponents = {
        'random': RandomPlayer,
        'maxpower': MaxBasePowerPlayer,
        'heuristic': SimpleHeuristicsPlayer,
        'typebot': TypeAwarePlayer,
        'curriculum': MixedOpponent,
    }
    cls = opponents.get(opponent)
    if cls is None: raise ValueError(f'Unknown opponent {opponent}')
    return SingleAgentWrapper(base,cls(**opponent_kwargs))


def reset_teams(env, rng=None, ours=None, theirs=None, our_move_orders=None):
    """Start a battle. our_move_orders (species -> order) reorders only our moves."""
    ours = sample_team(rng,names=ours)
    theirs = sample_team(rng,names=theirs)
    # Team order is significant: first is lead, and 0..5 switch action mapping
    # follows the insertion order in battle.team.
    env.env.agent1.update_team(pack_team(ours, our_move_orders))
    env.env.agent2.update_team(pack_team(theirs))
    obs, info = env.reset()
    return obs, info, ours, theirs


def _forfeit(inner):
    """Our side forfeits; the opponent sends nothing (the sequence poke-env's reset uses).

    Letting the opponent also answer sends a move into a finished battle. The late
    error and "battle finished" messages then corrupt the next battle, which happens
    when two learned policies stall each other to the turn cap.
    """
    inner.agent1_to_move=False
    inner.agent1.order_queue.put(ForfeitBattleOrder())
    if inner.agent2_to_move:
        inner.agent2_to_move=False
        inner.agent2.order_queue.put(_EmptyBattleOrder())
    inner.agent1.battle_queue.get(timeout=20)
    inner.agent2.battle_queue.get(timeout=20)
    battle=inner.battle1
    if not battle.finished:
        raise RuntimeError('Forfeit at the turn cap failed: battle still live. Do not reset.')
    obs={'observation':inner.embed_battle(battle),
         'action_mask':np.array(inner.get_action_mask(battle),dtype=np.int8)}
    return obs,float(inner.calc_reward(battle))


def step_safely(env, action):
    """If >120 turns, use a REAL Showdown forfeit to end the battle.

    Never reset an unfinished env, which can hang the poke-env event loop.
    Fainting/reward from forfeit are added to the preceding agent transition.
    """
    obs,reward,terminated,truncated,info=env.step(np.int64(action))
    done=bool(terminated or truncated)
    forced_forfeit=0
    if not done and env.env.battle1.turn >= MAX_TURNS and env.env.agent1_to_move:
        obs2,r2=_forfeit(env.env)
        obs, reward, done=obs2, float(reward)+r2, True
        forced_forfeit=1
    return obs,float(reward),done,forced_forfeit


def describe_action(battle, a):
    if a < 6:
        mons=list(battle.team.values())
        return f'SWITCH {species(mons[a]) if a<len(mons) else "?"}'
    if a<10 and battle.active_pokemon:
        moves=list(battle.active_pokemon.moves.values())
        return moves[a-6].id if a-6<len(moves) else 'MOVE?'
    return f'action {a}'


def evaluate(env, model, games, *, seed=2027, verbose=False, trace=0):
    """Evaluate on random 3-of-12 teams, no training or weight updates."""
    rng=random.Random(seed)
    total=Counter()
    matchups=defaultdict(lambda:[0,0])
    start=time.perf_counter()
    for i in range(games):
        obs,_,ours,theirs=reset_teams(env,rng=rng)
        b=env.env.battle1
        matchup=f'{ours[0]} vs {theirs[0]}'
        switches=0
        decisions=0
        wait_steps=0
        environment_steps=0
        while True:
            b=env.env.battle1
            mask=np.asarray(obs['action_mask'],dtype=bool)
            waiting=bool(b.wait)
            if waiting:
                legal=np.flatnonzero(mask)
                if not len(legal):
                    raise RuntimeError('Wait observation contains no legal action.')
                action=int(legal[0])
                wait_steps+=1
            else:
                action,_,_=choose_action(model,obs,deterministic=True)
            if not mask[action]:
                raise RuntimeError(f'Masked policy selected illegal action {action}')
            if i<trace and not waiting:
                print(f'  [game {i+1} turn {b.turn}] {species(b.active_pokemon)} vs '
                      f'{species(b.opponent_active_pokemon)}: {describe_action(b,action)}',flush=True)
            if not waiting:
                attack_legal=bool(mask[6:10].any())
                switch_legal=bool(mask[:6].any())
                if action<6:
                    if attack_legal:
                        total['voluntary_switches']+=1
                        switches+=1
                    else:
                        total['forced_switches']+=1
                if bad_matchup(b) and switch_legal and attack_legal:
                    total['bad_opportunities']+=1
                    if action<6:total['bad_switches']+=1
            obs,_,done,forced=step_safely(env,action)
            total['cap_forfeits']+=forced
            environment_steps+=1
            if not waiting:
                decisions+=1
            if done: break
        b=env.env.battle1
        win=int(bool(b.won))
        total['wins']+=win
        total['ties']+=int(not b.won and not b.lost)
        total['decisions']+=decisions
        total['turns']+=b.turn
        matchups[matchup][0]+=win
        matchups[matchup][1]+=1
        if verbose and (i+1)%max(1,games//10)==0:
            print(f'  evaluated {i+1}/{games}',flush=True)
    elapsed=time.perf_counter()-start
    return {
        'win_rate':total['wins']/games,
        'ties':total['ties'],
        'battles':games,
        'voluntary_switches_per_battle':total['voluntary_switches']/games,
        'forced_switches_per_battle':total['forced_switches']/games,
        'bad_matchup_switch_rate':total['bad_switches']/max(1,total['bad_opportunities']),
        'bad_opportunities':total['bad_opportunities'],
        'decisions_per_battle':total['decisions']/games,
        'wait_steps':wait_steps,
        'environment_steps_per_battle':environment_steps/games,
        'turns_per_battle':total['turns']/games,
        'cap_forfeits':total['cap_forfeits'],
        'battles_per_second':games/max(elapsed,1e-9),
        'elapsed_seconds':round(elapsed,2),
        'lead_results':{k:{'wins':v[0],'games':v[1]} for k,v in matchups.items()},
    }


def empty_batch():
    return {
        x: []
        for x in (
            'obs','mask','action','logp','value','reward','done','decision_mask'
        )
    }


def add_weighted_metrics(totals, total_weight, metrics, weight):
    for name, value in metrics.items():
        totals[name] = totals.get(name, 0.0) + float(value) * weight
    return total_weight + weight


def mean_weighted_metrics(totals, total_weight):
    if total_weight <= 0:
        return {}
    return {name: value / total_weight for name, value in totals.items()}


def ensure_csv_fields(path, fields, *, reset=False):
    if reset or not path.exists():
        with path.open('w',newline='',encoding='utf-8') as f:
            csv.DictWriter(f,fieldnames=fields).writeheader()
        return
    with path.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        existing_fields=reader.fieldnames or []
        rows=list(reader)
    if existing_fields==fields:
        return
    if existing_fields and not set(existing_fields).issubset(fields):
        raise ValueError(
            f'CSV schema differs in {path}; use a new output directory.'
        )
    temporary=path.with_name(path.name+'.tmp')
    try:
        with temporary.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary,path)
    finally:
        if temporary.exists():
            temporary.unlink()


def truncate_episode_log(path: Path, checkpoint_environment_steps: int) -> None:
    """Drop complete episode records written after the latest saved checkpoint."""
    if not path.exists():
        return
    temporary = path.with_name(path.name + '.tmp')
    try:
        with path.open(encoding='utf-8') as source, temporary.open(
            'w', encoding='utf-8'
        ) as destination:
            for line_number, line in enumerate(source, start=1):
                record = json.loads(line)
                if not isinstance(record, dict) or 'steps' not in record:
                    raise ValueError(
                        f'Invalid episode record in {path}:{line_number}.'
                    )
                record_step = record.get('environment_steps', record['steps'])
                if int(record_step) <= checkpoint_environment_steps:
                    destination.write(line if line.endswith('\n') else line + '\n')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_training_logs(
    results: Path | None,
    training_metrics: Path,
    training_episodes: Path,
    result_fields: list[str],
    training_fields: list[str],
    *,
    resuming: bool,
    checkpoint_steps: int = 0,
    checkpoint_environment_steps: int | None = None,
) -> None:
    # results is None when the trainer's own evaluations are off
    # (experiments/run_scale.py): run_scale.py then writes results.csv itself.
    if results is not None:
        ensure_csv_fields(results, result_fields, reset=not resuming)
    ensure_csv_fields(training_metrics, training_fields, reset=not resuming)
    if resuming:
        truncate_episode_log(
            training_episodes,
            checkpoint_steps
            if checkpoint_environment_steps is None
            else checkpoint_environment_steps,
        )
    else:
        training_episodes.write_text('', encoding='utf-8')


def atomic_torch_save(value,path):
    temporary=path.with_name(path.name+'.tmp')
    try:
        torch.save(value,temporary)
        os.replace(temporary,path)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_checkpoint(out,model,optimizer,steps,battles,opponent,*,
                    resume_config,training_elapsed_seconds=0.0,
                    decision_count_exact=True,environment_steps=None):
    out.mkdir(parents=True,exist_ok=True)
    atomic_torch_save(model.state_dict(),out/f'policy_{steps:08d}.pt')
    atomic_torch_save(model.state_dict(),out/'policy.pt')
    snapshots=[(s,m.state_dict()) for s,m in opponent.snapshots]
    atomic_torch_save({
        'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
        'steps':steps,'battles':battles,'snapshots':snapshots,
        'environment_steps':(
            steps if environment_steps is None else environment_steps
        ),
        'mode_counts':dict(opponent.mode_counts),
        'training_elapsed_seconds':training_elapsed_seconds,
        'decision_count_exact':bool(decision_count_exact),
        'py_random':random.getstate(),'numpy_random':np.random.get_state(),
        'torch_random':torch.get_rng_state(),
        'n_features':model.input_dim,'pool':SPECIES,'format':FORMAT,
        'resume_config':resume_config,
    },out/'training_checkpoint.pt')


def resume_settings(args):
    """Training settings that must not change when resuming."""
    return dict(opponent=args.opponent,selfplay_start=args.selfplay_start,
                historical_prob=args.historical_prob,rollout=args.rollout,
                lr=args.lr,architecture=args.architecture,reward=args.reward,
                legacy_features=args.legacy_features,
                eval_battles=args.eval_battles,eval_seed=args.eval_seed,
                gamma=args.gamma,gae_lambda=args.gae_lambda,clip=args.clip,
                epochs=args.epochs,minibatch=args.minibatch,
                entropy=args.entropy,max_grad_norm=args.max_grad_norm)


def checkpoint_resume_settings(checkpoint, output):
    defaults = {
        'eval_battles': 60,
        'eval_seed': 2027,
        'gamma': .99,
        'gae_lambda': .95,
        'clip': .2,
        'epochs': 4,
        'minibatch': 64,
        'entropy': .01,
        'max_grad_norm': .5,
    }
    saved = {**LEGACY_RESUME_DEFAULTS, **checkpoint.get('resume_config', {})}
    run_config_path = output / 'run_config.json'
    run_args = {}
    if run_config_path.is_file():
        run_args = json.loads(run_config_path.read_text(encoding='utf-8')).get('args', {})
    for key, default in defaults.items():
        saved.setdefault(key, run_args.get(key, default))
    return saved


def restore_mode_counts(opponent, checkpoint):
    saved_counts=checkpoint.get('mode_counts',{})
    for mode in opponent.mode_counts:
        opponent.mode_counts[mode]=int(saved_counts.get(mode,0))


def opponent_sampling_metadata(args, *, snapshots_available=False):
    strategy = args.opponent
    scripted_probabilities = None
    if strategy == 'curriculum':
        scripted_probabilities = {'random':.20,'maxpower':.30,'typebot':.50}
        configured = args.historical_prob > 0 and args.selfplay_start < 2**63 - 1
        start_step = args.selfplay_start if configured else None
        historical_probability = args.historical_prob if configured else 0.0
        start_reached = configured and args.selfplay_start < args.steps
    elif strategy == 'historical':
        configured = True
        start_step = None
        historical_probability = 1.0
        start_reached = args.steps > 0
    else:
        scripted_probabilities = {strategy:1.0}
        configured = False
        start_step = None
        historical_probability = 0.0
        start_reached = False

    snapshots_generated = not args.skip_evaluation
    snapshot_expected = snapshots_available or (
        snapshots_generated and args.steps > args.eval_every
    )
    return {
        'strategy': strategy,
        'base_scripted_probabilities': scripted_probabilities,
        'selection_unit': 'battle',
        'historical_self_play': {
            'configured': configured,
            'start_step': start_step,
            'probability_after_start': historical_probability,
            'requires_snapshot': configured,
            'snapshot_available_at_resume': snapshots_available,
            'snapshot_generation_enabled': snapshots_generated,
            'may_occur_before_target': bool(
                configured and start_reached and snapshot_expected
            ),
        },
    }


def train(args):
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    model=build_model(args.architecture,legacy_features=args.legacy_features)
    if args.init_weights and not args.resume:
        # Fine-tuning: saved weights, fresh optimiser, step count from zero.
        model.load_state_dict(torch.load(args.init_weights,map_location='cpu',weights_only=True))
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    steps=battles=environment_steps=0
    saved_training_seconds=0.0
    ckpt=None
    if args.resume:
        ckpt=torch.load(args.resume,map_location='cpu',weights_only=False)
        if (ckpt['n_features'],tuple(ckpt['pool']))!=(model.input_dim,SPECIES):
            raise ValueError('Cannot resume: observation or Pokemon pool changed '
                             '(checkpoints from before the damage features need '
                             '--legacy-features --architecture shared --reward legacy).')
        original=checkpoint_resume_settings(ckpt,out)
        current=resume_settings(args)
        if original!=current:
            raise ValueError(f'Resume config differs! Saved {original}; now {current}. '
                             'Keep hyperparameters and training mode the same.')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        steps,battles=int(ckpt['steps']),int(ckpt['battles'])
        environment_steps=int(ckpt.get('environment_steps', steps))
        saved_training_seconds=float(ckpt.get('training_elapsed_seconds',0.0))
        if args.steps <= steps:
            raise ValueError(f'Target steps {args.steps} must exceed checkpoint step {steps}.')
        print(f'Resuming at {steps} decisions; a fresh battle starts (simulator states not serialized).',flush=True)
    decision_count_exact = (
        ckpt is None or bool(ckpt.get('decision_count_exact', False))
    )
    resume_config=resume_settings(args)
    snapshots_available=bool(ckpt and ckpt.get('snapshots'))
    meta=dict(poke_env='0.16.1',format=FORMAT,pool=list(SPECIES),team_size=3,
              state_features=model.input_dim,action_count=ACTION_COUNT,
              reward=dict(preset=args.reward,**REWARDS[args.reward]),
              architecture=args.architecture,
              decision_count_exact=decision_count_exact,
              algorithm='our PPO with clipped loss, GAE, legal action masking',
              opponent_sampling=opponent_sampling_metadata(
                  args,snapshots_available=snapshots_available),
              args=vars(args))
    (out/'run_config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    train_env=make_env('curriculum',args.showdown_port,args.reward)
    opponents=['random','maxpower','typebot']
    eval_envs={} if args.skip_evaluation else {
        name:make_env(name,args.showdown_port) for name in opponents
    }
    mixer=train_env.opponent
    assert isinstance(mixer,MixedOpponent)
    if ckpt is not None:
        for old_steps,state in ckpt.get('snapshots',[]):
            mixer.snapshots.append((old_steps,load_policy(state)))
        restore_mode_counts(mixer,ckpt)
        random.setstate(ckpt['py_random'])
        np.random.set_state(ckpt['numpy_random'])
        torch.set_rng_state(ckpt['torch_random'])
    if args.frozen_opponent and not mixer.snapshots:
        mixer.add_snapshot(load_policy(args.frozen_opponent),0)
    results=out/'results.csv'
    fields=['steps','train_battles','train_decisions_per_second',
            'vs_random','vs_maxpower','vs_typebot',
            'typebot_switches_per_battle','typebot_bad_matchup_switch_rate',
            'typebot_turns_per_battle','typebot_cap_forfeits','wait_steps',
            'snapshots','train_random','train_maxpower','train_typebot','train_historical',
            'ppo_policy_loss','ppo_value_loss','ppo_entropy','ppo_approx_kl',
            'ppo_clip_fraction','ppo_explained_variance']
    training_metrics=out/'training_metrics.csv'
    training_episodes=out/'training_episodes.jsonl'
    training_fields=[
        'steps','environment_steps','session_decisions','train_battles','training_elapsed_seconds',
        'session_training_seconds','train_decisions_per_second',
        'session_decisions_per_second','evaluation_performed',
        'evaluation_battles_configured','evaluation_seed_configured',
        'wait_steps','decision_count_exact',
        'train_random','train_maxpower','train_typebot','train_historical',
        'completed_episodes','episode_return_by_opponent',
        'rollout_updates','ppo_policy_loss','ppo_value_loss','ppo_entropy',
        'ppo_approx_kl','ppo_clip_fraction','ppo_explained_variance',
    ]
    is_resuming = ckpt is not None
    session_id = uuid.uuid4().hex
    prepare_training_logs(
        None if args.skip_evaluation else results,
        training_metrics,
        training_episodes,
        fields,
        training_fields,
        resuming=is_resuming,
        checkpoint_steps=steps,
        checkpoint_environment_steps=environment_steps,
    )
    session_start_steps=steps
    session_started=0.0
    next_eval=((steps//args.eval_every)+1)*args.eval_every
    next_checkpoint_seconds=(
        (int(saved_training_seconds//args.checkpoint_interval_seconds)+1)
        * args.checkpoint_interval_seconds
        if args.checkpoint_interval_seconds else None
    )
    interval_metric_totals=defaultdict(float)
    interval_metric_weight=0
    interval_updates=0
    interval_episode_returns=defaultdict(float)
    interval_episode_counts=Counter()
    interval_wait_steps=0
    eval_metric_totals=defaultdict(float)
    eval_metric_weight=0
    episode_return=0.0
    episode_decisions=0
    episode_forced_forfeit=False

    def elapsed_training_seconds():
        return saved_training_seconds + time.perf_counter() - session_started

    def reset_train():
        mixer.choose_for_next_battle(steps,strategy=args.opponent,
                                      start=args.selfplay_start,
                                      historical_prob=args.historical_prob)
        obs,_,_,_=reset_teams(train_env)
        return obs
    try:
        print(f'3v3: {len(SPECIES)}-Pokemon pool; random teams of 3 each; '
              f'{model.input_dim} observation features; {sum(p.numel() for p in model.parameters()):,} '
              f'PPO parameters.',flush=True)
        if steps==0 and not args.skip_evaluation:
            print('Untrained baselines (random legal action agent):',flush=True)
            for label, e in eval_envs.items():
                baseline=evaluate(e,None,args.eval_battles,seed=args.eval_seed)
                print(f'  vs {label}: {baseline["win_rate"]:.1%} wins',flush=True)
        obs=reset_train()
        session_started=time.perf_counter()
        while (steps<args.steps and
               (args.time_limit_seconds is None or
                elapsed_training_seconds()<args.time_limit_seconds)):
            batch=empty_batch()
            rollout_decisions=min(args.rollout,args.steps-steps)
            collected_decisions=0
            while collected_decisions<rollout_decisions:
                waiting=bool(train_env.env.battle1.wait)
                if waiting:
                    legal_actions=np.flatnonzero(obs['action_mask'])
                    if not len(legal_actions):
                        raise RuntimeError('Wait observation contains no legal action.')
                    action=int(legal_actions[0])
                    with torch.no_grad():
                        x,mask=as_tensors(obs)
                        _,value_tensor=model(x,mask)
                    logp=0.0
                    value=float(value_tensor.item())
                    interval_wait_steps+=1
                else:
                    action,logp,value=choose_action(model,obs)
                batch['obs'].append(obs['observation'].copy())
                batch['mask'].append(obs['action_mask'].copy())
                batch['action'].append(action)
                batch['logp'].append(logp)
                batch['value'].append(value)
                batch['decision_mask'].append(not waiting)
                obs,reward,done,forfeited=step_safely(train_env,action)
                environment_steps+=1
                batch['reward'].append(float(reward))
                batch['done'].append(bool(done))
                episode_return+=float(reward)
                episode_decisions+=int(not waiting)
                episode_forced_forfeit=episode_forced_forfeit or bool(forfeited)
                if not waiting:
                    steps+=1
                    collected_decisions+=1
                if done:
                    battles+=1
                    opponent_mode=mixer.mode
                    interval_episode_returns[opponent_mode]+=episode_return
                    interval_episode_counts[opponent_mode]+=1
                    episode_record={
                        'session_id':session_id,
                        'decision_count_exact':decision_count_exact,
                        'steps':steps,
                        'environment_steps':environment_steps,
                        'session_start_steps':session_start_steps,
                        'opponent_mode':opponent_mode,
                        'historical_snapshot_step':mixer.current_snapshot_step,
                        'episode_return':round(episode_return,6),
                        'episode_decisions':episode_decisions,
                        'turns':int(train_env.env.battle1.turn),
                        'won':bool(train_env.env.battle1.won),
                        'lost':bool(train_env.env.battle1.lost),
                        'forced_forfeit':episode_forced_forfeit,
                    }
                    with training_episodes.open('a',encoding='utf-8') as f:
                        f.write(json.dumps(episode_record,sort_keys=True)+'\n')
                    episode_return=0.0
                    episode_decisions=0
                    episode_forced_forfeit=False
                    obs=reset_train()
            if batch['done'][-1]:
                bootstrap=0.0
            else:
                with torch.no_grad():
                    x,mask=as_tensors(obs)
                    _,v=model(x,mask)
                    bootstrap=float(v.item())
            update_metrics=ppo_update(model,optimizer,batch,bootstrap,
                                      gamma=args.gamma,gae_lambda=args.gae_lambda,
                                      clip=args.clip,epochs=args.epochs,
                                      minibatch=args.minibatch,entropy_coef=args.entropy,
                                      max_grad_norm=args.max_grad_norm)
            metric_decisions=update_metrics.pop('decision_samples')
            interval_metric_weight=add_weighted_metrics(
                interval_metric_totals,interval_metric_weight,
                update_metrics,metric_decisions)
            eval_metric_weight=add_weighted_metrics(
                eval_metric_totals,eval_metric_weight,
                update_metrics,metric_decisions)
            interval_updates+=1
            elapsed=elapsed_training_seconds()
            eval_due=steps>=next_eval or steps>=args.steps
            time_checkpoint_due=(
                next_checkpoint_seconds is not None and
                elapsed>=next_checkpoint_seconds
            )
            time_limit_reached=(
                args.time_limit_seconds is not None and
                elapsed>=args.time_limit_seconds
            )
            if eval_due or time_checkpoint_due or time_limit_reached:
                event_started=time.perf_counter()
                averaged_metrics=mean_weighted_metrics(
                    interval_metric_totals,interval_metric_weight)
                evaluation_metrics=mean_weighted_metrics(
                    eval_metric_totals,eval_metric_weight)
                if not args.skip_evaluation:
                    if eval_due:
                        metrics={name:evaluate(e,model,args.eval_battles,seed=args.eval_seed)
                                 for name,e in eval_envs.items()}
                        scores=' | '.join(f'{name} {metrics[name]["win_rate"]:.1%}' for name in opponents)
                        print(f'{steps:>8} decisions / {battles:>5} training battles | {scores} | '
                              f'typebot switches {metrics["typebot"]["voluntary_switches_per_battle"]:.2f}/battle '
                              f'| {steps/max(elapsed,1e-9):.1f} cumulative steps/s '
                              f'| snapshots {len(mixer.snapshots)}',flush=True)
                        row=dict(steps=steps,train_battles=battles,
                                 train_decisions_per_second=round(steps/max(elapsed,1e-9),2),
                                 vs_random=metrics['random']['win_rate'],
                                 vs_maxpower=metrics['maxpower']['win_rate'],
                                 vs_typebot=metrics['typebot']['win_rate'],
                                 typebot_switches_per_battle=metrics['typebot']['voluntary_switches_per_battle'],
                                 typebot_bad_matchup_switch_rate=metrics['typebot']['bad_matchup_switch_rate'],
                                 typebot_turns_per_battle=metrics['typebot']['turns_per_battle'],
                                 typebot_cap_forfeits=metrics['typebot']['cap_forfeits'],
                                 wait_steps=metrics['typebot']['wait_steps'],
                                 snapshots=len(mixer.snapshots),
                                 **{f'train_{k}':mixer.mode_counts[k] for k in mixer.mode_counts},
                                 **{f'ppo_{k}':evaluation_metrics.get(k,0.0) for k in
                                    ('policy_loss','value_loss','entropy','approx_kl',
                                     'clip_fraction','explained_variance')})
                        with results.open('a',newline='',encoding='utf-8') as f:
                            csv.DictWriter(f,fieldnames=fields).writerow(row)
                        mixer.add_snapshot(model,steps)
                        next_eval=((steps//args.eval_every)+1)*args.eval_every
                        eval_metric_totals.clear()
                        eval_metric_weight=0
                save_checkpoint(
                    out,model,optimizer,steps,battles,mixer,
                    resume_config=resume_config,
                    training_elapsed_seconds=elapsed,
                    decision_count_exact=decision_count_exact,
                    environment_steps=environment_steps,
                )
                session_elapsed=max(elapsed-saved_training_seconds,0.0)
                training_row=dict(
                    steps=steps,
                    environment_steps=environment_steps,
                    session_decisions=steps-session_start_steps,
                    train_battles=battles,
                    training_elapsed_seconds=round(elapsed,3),
                    session_training_seconds=round(session_elapsed,3),
                    train_decisions_per_second=round(steps/max(elapsed,1e-9),2),
                    session_decisions_per_second=round(
                        (steps-session_start_steps)/max(session_elapsed,1e-9),2),
                    evaluation_performed=bool(eval_due and not args.skip_evaluation),
                    evaluation_battles_configured=args.eval_battles,
                    evaluation_seed_configured=args.eval_seed,
                    wait_steps=interval_wait_steps,
                    decision_count_exact=decision_count_exact,
                    completed_episodes=sum(interval_episode_counts.values()),
                    episode_return_by_opponent=json.dumps({
                        mode:{
                            'completed_episodes':count,
                            'mean_return':round(
                                interval_episode_returns[mode]/count,6
                            ),
                        }
                        for mode,count in sorted(interval_episode_counts.items())
                    },sort_keys=True),
                    rollout_updates=interval_updates,
                    **{f'train_{mode}':count
                       for mode,count in mixer.mode_counts.items()},
                    **{f'ppo_{name}':averaged_metrics.get(name,0.0)
                       for name in ('policy_loss','value_loss','entropy','approx_kl',
                                    'clip_fraction','explained_variance')},
                )
                with training_metrics.open('a',newline='',encoding='utf-8') as f:
                    csv.DictWriter(f,fieldnames=training_fields).writerow(training_row)
                interval_metric_totals.clear()
                interval_metric_weight=0
                interval_updates=0
                interval_episode_returns.clear()
                interval_episode_counts.clear()
                interval_wait_steps=0
                if time_checkpoint_due and next_checkpoint_seconds is not None:
                    while next_checkpoint_seconds<=elapsed:
                        next_checkpoint_seconds+=args.checkpoint_interval_seconds
                print(f'Checkpoint saved at {steps} decisions / '
                      f'{elapsed/60:.1f} training minutes.',flush=True)
                session_started+=time.perf_counter()-event_started
        print(f'Finished. Checkpoints: {out/"policy_*.pt"}; logs: {results}; '
              f'elapsed {elapsed_training_seconds():.1f}s.',flush=True)
    finally:
        train_env.close()
        for e in eval_envs.values():e.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('info',help='Offline roster and feature-info check; no Showdown required.')
    check=sub.add_parser('check-pool',help='Test all 12 sets against local Showdown.')
    check.add_argument('--battles',type=int,default=4)
    smoke=sub.add_parser('smoke',help='Short live simulator benchmark vs random player')
    smoke.add_argument('--battles',type=int,default=12)
    train_parser=sub.add_parser('train',help='Train hand-written PPO with scripted bots and historical self-play')
    train_parser.add_argument('--steps',type=int,default=10000)
    train_parser.add_argument('--rollout',type=int,default=256)
    train_parser.add_argument('--eval-every',type=int,default=5000)
    train_parser.add_argument('--eval-battles',type=int,default=60)
    train_parser.add_argument('--eval-seed',type=int,default=2027)
    train_parser.add_argument('--time-limit-seconds',type=float,default=None)
    train_parser.add_argument('--checkpoint-interval-seconds',type=float,default=None)
    train_parser.add_argument('--skip-evaluation',action='store_true',
                              help='Save checkpoints without running the trainer evaluations.')
    train_parser.add_argument('--output',default='runs/3v3')
    train_parser.add_argument('--resume',default=None)
    train_parser.add_argument('--opponent',choices=['curriculum','random','maxpower','typebot','historical'],default='curriculum')
    train_parser.add_argument('--selfplay-start',type=int,default=15000)
    train_parser.add_argument('--historical-prob',type=float,default=.35)
    train_parser.add_argument('--lr',type=float,default=3e-4)
    train_parser.add_argument('--gamma',type=float,default=.99)
    train_parser.add_argument('--gae-lambda',type=float,default=.95)
    train_parser.add_argument('--clip',type=float,default=.2)
    train_parser.add_argument('--epochs',type=int,default=4)
    train_parser.add_argument('--minibatch',type=int,default=64)
    train_parser.add_argument('--entropy',type=float,default=.01)
    train_parser.add_argument('--seed',type=int,default=42)
    train_parser.add_argument('--architecture',choices=ARCHITECTURES,default='slot',
                              help="'slot' (default): shared per-move/per-switch scorers; 'separate': flat "
                                   "actor + separate critic; 'shared': the original single network.")
    train_parser.add_argument('--reward',choices=tuple(REWARDS),default='win',
                              help="'win' (default): winning dominates; 'legacy': original hp1/faint1/win5.")
    train_parser.add_argument('--legacy-features',action='store_true',
                              help=f'Use only the original {LEGACY_N_FEATURES} features (no damage estimates).')
    train_parser.add_argument('--max-grad-norm',type=float,default=.5)
    train_parser.add_argument('--frozen-opponent',default=None,
                              help='Policy weights used as the only frozen opponent (needs --opponent historical '
                                   'and --skip-evaluation). Trains an exploiter of that policy.')
    train_parser.add_argument('--init-weights',default=None,
                              help='Start from these policy weights with a fresh optimiser (fine-tuning).')
    evaluation=sub.add_parser('evaluate',help='Evaluate weights against never-trained fixed baselines')
    evaluation.add_argument('--weights',required=True)
    evaluation.add_argument('--opponent',choices=['random','maxpower','typebot','heuristic'],default='typebot')
    evaluation.add_argument('--battles',type=int,default=200)
    evaluation.add_argument('--seed',type=int,default=2027)
    evaluation.add_argument('--trace-battles',type=int,default=0)
    for live_command in (check,smoke,train_parser,evaluation):
        live_command.add_argument('--showdown-port',type=int,default=DEFAULT_SHOWDOWN_PORT,
                                  help='Port of the local Showdown server (default 8000).')
    args=parser.parse_args()
    if args.command=='info':
        print(json.dumps(dict(**static_checks(),N_FEATURES=N_FEATURES,
                              N_ACTIONS=ACTION_COUNT,team_size=TEAM_SIZE,
                              pool=list(SPECIES)),indent=2))
        return
    if args.command=='train':
        if args.steps<=0 or args.rollout<=0 or args.eval_every<=0:
            parser.error('steps, rollout and eval-every must be positive')
        if args.time_limit_seconds is not None and args.time_limit_seconds<=0:
            parser.error('--time-limit-seconds must be positive')
        if (args.checkpoint_interval_seconds is not None and
                args.checkpoint_interval_seconds<=0):
            parser.error('--checkpoint-interval-seconds must be positive')
        if (args.time_limit_seconds is not None and
                args.checkpoint_interval_seconds is None):
            parser.error('timed training requires --checkpoint-interval-seconds')
        if args.eval_battles<=0 and not args.skip_evaluation:
            parser.error('eval-battles must be positive unless evaluation is skipped')
        if args.frozen_opponent and not (args.opponent=='historical' and args.skip_evaluation):
            parser.error('--frozen-opponent needs --opponent historical and --skip-evaluation')
        if not 0 <= args.historical_prob <=1:
            parser.error('--historical-prob must be 0 to 1')
        seed_all(args.seed)
        train(args)
        return
    seed_all(getattr(args,'seed',42))
    if args.command=='check-pool':
        env=make_env('random',args.showdown_port)
        try:
            for i in range(max(4,args.battles)):
                ours=tuple(SPECIES[j%len(SPECIES)] for j in range(3*i,3*i+3))
                theirs=tuple(SPECIES[j%len(SPECIES)] for j in range(3*i+3,3*i+6))
                obs,_,_,_=reset_teams(env,ours=ours,theirs=theirs)
                done=False
                while not done:
                    a,_,_=choose_action(None,obs)
                    obs,_,done,_=step_safely(env,a)
                print(f'  valid group {i+1}: {ours} vs {theirs}',flush=True)
            print('All 12 Pokemon tested with Showdown team validation and complete battles.',flush=True)
        finally:env.close()
        return
    if args.command=='smoke':
        env=make_env('random',args.showdown_port)
        try:
            print(json.dumps(evaluate(env,None,args.battles,verbose=True),indent=2))
        finally:env.close()
        return
    if args.command=='evaluate':
        model=load_policy(args.weights)
        env=make_env(args.opponent,args.showdown_port)
        try:
            print(json.dumps(evaluate(env,model,args.battles,seed=args.seed,
                                      verbose=True,trace=args.trace_battles),indent=2))
        finally:env.close()


if __name__=='__main__':main()
