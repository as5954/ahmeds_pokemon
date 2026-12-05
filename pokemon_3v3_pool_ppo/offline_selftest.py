"""No Showdown server needed. Test observation safety, shapes, and PPO update.

Usage: python offline_selftest.py
"""
from __future__ import annotations
from collections import OrderedDict
from enum import Enum
from types import SimpleNamespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from pool import SPECIES, static_checks
from features import LEGACY_N_FEATURES, MOVE_SLOT_WIDTH, MOVE_SLOTS_START, N_FEATURES, TEAM_SLOT_WIDTH, TEAM_SLOTS_START, battle_features, pokemon_features, POKEMON_WIDTH
from ppo import ACTION_COUNT, ActorCritic3, SeparateActorCritic, SlotActorCritic, ppo_update
from prototype_3v3 import (
    add_weighted_metrics,
    checkpoint_resume_settings,
    ensure_csv_fields,
    mean_weighted_metrics,
    opponent_sampling_metadata,
    restore_mode_counts,
    resume_settings,
)

class T(Enum):
    WATER=1; GROUND=2; GRASS=3; FLYING=4; STEEL=5
class C(Enum):
    PHYSICAL=1

class Mon:
    def __init__(self,name,typ=T.WATER,active=False,stats=None):
        self.species=name
        self.type_1=typ
        self.type_2=None
        self.active=active
        self.fainted=False
        self.revealed=True
        self.current_hp_fraction=.7
        self.level=100
        self.first_turn=True
        self.protect_counter=0
        self.must_recharge=False
        self.is_terastallized=False
        self.base_stats={'hp':100,'atk':110,'def':90,'spa':90,'spd':90,'spe':90}
        self.stats=stats if stats is not None else self.base_stats.copy()
        self.boosts={}
        self.status=None
        self.status_counter=0
        self.ability='torrent'
        self.item='leftovers'
        self.effects={}
        self.moves=OrderedDict()
        for m in ['earthquake','waterfall','protect','icepunch']:
            obj=SimpleNamespace(id=m,type=T.GROUND if m=='earthquake' else T.WATER,
                                category=C.PHYSICAL,base_power=100 if m!='protect' else 0,
                                accuracy=1.0,current_pp=8,max_pp=16,priority=0,
                                expected_hits=1,crit_ratio=1,heal=0,drain=0,recoil=0,
                                self_switch=False,is_protect_move=(m=='protect'),
                                is_last_used=False,secondary=None,self_boost={},boosts={},status=None)
            self.moves[m]=obj
    def damage_multiplier(self,t):
        return 2.0 if t==T.GRASS and self.type_1==T.WATER else 1.0


def test_opponent_sampling_metadata():
    common = dict(
        opponent='curriculum',
        historical_prob=.35,
        skip_evaluation=True,
        eval_every=2**63 - 1,
        steps=2**63 - 1,
        selfplay_start=2**63 - 1,
    )
    timed = opponent_sampling_metadata(SimpleNamespace(**common))
    historical = timed['historical_self_play']
    assert historical['configured'] is False
    assert historical['may_occur_before_target'] is False
    assert timed['base_scripted_probabilities'] == {
        'random':.20, 'maxpower':.30, 'typebot':.50
    }

    direct = opponent_sampling_metadata(SimpleNamespace(
        **{**common, 'steps':60000, 'selfplay_start':15000,
           'skip_evaluation':False, 'eval_every':5000}
    ))
    assert direct['historical_self_play']['configured'] is True
    assert direct['historical_self_play']['may_occur_before_target'] is True

    short_run = opponent_sampling_metadata(SimpleNamespace(
        **{**common, 'steps':10000, 'selfplay_start':15000}
    ))
    assert short_run['historical_self_play']['configured'] is True
    assert short_run['historical_self_play']['may_occur_before_target'] is False


def test_resume_metrics():
    args = SimpleNamespace(
        opponent='curriculum', selfplay_start=2**63 - 1,
        historical_prob=.35, rollout=256, lr=.0003,
        architecture='slot', reward='win', legacy_features=False,
        eval_battles=100, eval_seed=2027,
        gamma=.99, gae_lambda=.95, clip=.2, epochs=4,
        minibatch=64, entropy=.01, max_grad_norm=.5,
    )
    settings=resume_settings(args)
    assert settings['eval_battles']==100 and settings['eval_seed']==2027
    assert settings['entropy']==.01 and settings['gamma']==.99

    totals={}
    weight=0
    weight=add_weighted_metrics(totals,weight,{'entropy':.5,'approx_kl':.1},256)
    weight=add_weighted_metrics(totals,weight,{'entropy':1.0,'approx_kl':.3},128)
    averages=mean_weighted_metrics(totals,weight)
    assert abs(averages['entropy']-2/3)<1e-8, averages
    assert abs(averages['approx_kl']-1/6)<1e-8, averages

    old_checkpoint={'resume_config':{'opponent':'curriculum'}}
    with TemporaryDirectory() as directory:
        config=Path(directory)/'run_config.json'
        config.write_text(json.dumps({'args':{
            'eval_battles':80, 'eval_seed':19, 'entropy':.02, 'gamma':.97
        }}),encoding='utf-8')
        saved=checkpoint_resume_settings(old_checkpoint,Path(directory))
    assert saved['eval_battles']==80 and saved['eval_seed']==19
    assert saved['entropy']==.02 and saved['gamma']==.97

    opponent=SimpleNamespace(mode_counts={
        'random':0,'maxpower':0,'typebot':0,'historical':0
    })
    restore_mode_counts(opponent,{'mode_counts':{'random':4,'typebot':7}})
    assert opponent.mode_counts=={
        'random':4,'maxpower':0,'typebot':7,'historical':0
    }

    with TemporaryDirectory() as directory:
        metrics=Path(directory)/'training_metrics.csv'
        metrics.write_text('steps,train_battles\n256,3\n',encoding='utf-8')
        ensure_csv_fields(
            metrics,['steps','train_battles','ppo_clip_fraction']
        )
        rows=metrics.read_text(encoding='utf-8').splitlines()
    assert rows==[
        'steps,train_battles,ppo_clip_fraction',
        '256,3,',
    ], rows

def test():
    static_checks()
    test_opponent_sampling_metadata()
    test_resume_metrics()
    own=[Mon('Swampert',T.WATER,True),Mon('Corviknight',T.FLYING),Mon('Garchomp',T.GROUND)]
    opp=[Mon('Meowscarada',T.GRASS,True)]
    b=SimpleNamespace(team=OrderedDict((str(i),m) for i,m in enumerate(own)),
                      opponent_team=OrderedDict([('1',opp[0])]),
                      active_pokemon=own[0],opponent_active_pokemon=opp[0],
                      available_switches=own[1:],
                      available_moves=list(own[0].moves.values()),
                      turn=1,trapped=False,can_tera=False,used_tera=False,
                      opponent_used_tera=False,weather={},fields={},
                      side_conditions={},opponent_side_conditions={})
    a=battle_features(b)
    assert a.shape==(N_FEATURES,) and np.isfinite(a).all() and np.abs(a).max()<=1
    assert pokemon_features(None,owned=False)==[0.0]*POKEMON_WIDTH
    # Changing unrevealed foe raw stats must not change observation.
    before=a.copy()
    opp[0].stats={'hp':20,'atk':10000,'def':1,'spa':10000,'spd':1,'spe':10000}
    assert np.array_equal(before,battle_features(b)), 'Hidden opponent stats leaked!'
    # Unseen second opponent must not be encoded.
    opp[0].moves=OrderedDict() # Partial information must be legal.
    a=battle_features(b)
    assert a.shape==(N_FEATURES,)
    # Damage estimates (move slots: estimate, KO flag, share of best): the
    # Water-type user's STAB Waterfall (slot 1) is best, non-STAB Earthquake
    # (slot 0) does 1/1.5 of it, and Protect (slot 2) does no damage.
    slots=a[MOVE_SLOTS_START:TEAM_SLOTS_START].reshape(4,MOVE_SLOT_WIDTH)
    damage=slots[:,MOVE_SLOT_WIDTH-4:MOVE_SLOT_WIDTH-1]
    assert damage[1,2]==1.0 and abs(damage[0,2]-1/1.5)<1e-5 and damage[2,0]==0.0, damage
    team=a[TEAM_SLOTS_START:].reshape(3,TEAM_SLOT_WIDTH)
    assert team[0,0]==1.0 and team[1,3]==1.0 and team[0,3]==0.0, team[:,:4]  # active; can switch in
    for net in (SlotActorCritic(), SeparateActorCritic(), ActorCritic3(LEGACY_N_FEATURES)):
        opt=torch.optim.Adam(net.parameters(),lr=3e-4)
        mask=np.array([True]*3 + [False]*3 + [True]*4 + [False]*16)
        sample={k:[] for k in ('obs','mask','action','logp','value','reward','done')}
        for i in range(32):
            inp=torch.from_numpy(a).float().unsqueeze(0)
            m=torch.from_numpy(mask).unsqueeze(0)
            with torch.no_grad():
                d,v=net(inp,m)
                action=d.sample()
            sample['obs'].append(a)
            sample['mask'].append(mask)
            sample['action'].append(action.item())
            sample['logp'].append(d.log_prob(action).item())
            sample['value'].append(v.item())
            sample['reward'].append(1.0 if i%4==0 else 0.0)
            sample['done'].append(i%8==7)
        result=ppo_update(net,opt,sample,0.0)
        assert np.isfinite(list(result.values())).all()
        assert 0.0<=result['clip_fraction']<=1.0
        assert np.isfinite(result['explained_variance'])
    print('OFFLINE CHECKS PASS:',N_FEATURES,'observation features;',
          sum(p.numel() for p in SlotActorCritic().parameters()),'PPO parameters (slot architecture)')

if __name__=='__main__':test()
