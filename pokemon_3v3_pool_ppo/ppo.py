"""Independent PPO implementation: clipped objective, GAE, masked policy, Adam.

Uses PyTorch as a tensor/autograd library, NOT a pretrained or packaged RL agent.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from features import (LEGACY_N_FEATURES, MOVE_SLOT_WIDTH, MOVE_SLOTS_START, N_FEATURES,
                      TEAM_SIZE, TEAM_SLOT_WIDTH, TEAM_SLOTS_START)
ACTION_COUNT = 26
ARCHITECTURES = ("slot", "untied", "deepflat", "separate", "shared")


def _check_mask(mask: torch.Tensor) -> None:
    if not mask.any(dim=-1).all():
        raise ValueError("No legal actions in action mask")


class ActorCritic3(nn.Module):
    """Original network: policy and value heads share one encoder.

    Kept so earlier checkpoints still load. Its value loss (returns of up to
    +/-17 with the legacy reward) shares the encoder and the gradient-norm
    clip with the policy, which can drown out the policy gradient.
    """

    def __init__(self, input_dim: int = N_FEATURES):
        super().__init__()
        self.input_dim = input_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
        )
        self.policy = nn.Linear(256, ACTION_COUNT)
        self.value_head = nn.Linear(256, 1)

    def parameter_groups(self) -> list[list[nn.Parameter]]:
        return [list(self.parameters())]

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        _check_mask(mask)
        z = self.encoder(x[..., :self.input_dim])
        logits = self.policy(z).masked_fill(~mask.bool(), -1e9)
        return Categorical(logits=logits), self.value_head(z).squeeze(-1)


def _mlp(input_dim: int, hidden: int, output_dim: int, output_gain: float) -> nn.Sequential:
    layers = [nn.Linear(input_dim, hidden), nn.Tanh(),
              nn.Linear(hidden, hidden), nn.Tanh(),
              nn.Linear(hidden, output_dim)]
    # Standard PPO initialisation: orthogonal weights, zero biases, and a tiny
    # policy output layer so the first policy is close to uniform over legal actions.
    for layer in layers:
        if isinstance(layer, nn.Linear):
            gain = output_gain if layer is layers[-1] else np.sqrt(2)
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class SeparateActorCritic(nn.Module):
    """Separate policy and value networks (no shared encoder).

    The value loss can no longer swamp the policy's features, and gradients
    are clipped per network (see parameter_groups), so a large value gradient
    does not shrink the policy update.
    """

    def __init__(self, input_dim: int = N_FEATURES, hidden: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.actor = _mlp(input_dim, hidden, ACTION_COUNT, 0.01)
        self.critic = _mlp(input_dim, hidden, 1, 1.0)

    def parameter_groups(self) -> list[list[nn.Parameter]]:
        return [list(self.actor.parameters()), list(self.critic.parameters())]

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        _check_mask(mask)
        x = x[..., :self.input_dim]
        logits = self.actor(x).masked_fill(~mask.bool(), -1e9)
        return Categorical(logits=logits), self.critic(x).squeeze(-1)


class SlotActorCritic(nn.Module):
    """Scores each action from the features of the move/Pokemon it refers to.

    A context network summarises the whole observation. Every move slot
    (actions 6..9) is scored by ONE shared network from [context, that move's
    slot features], and every switch target (actions 0..2) by another shared
    network from [context, that Pokemon's slot features]. So "a move that hits
    hard here is good" is learned once from every decision, whichever slot the
    move is in, and the policy cannot settle on a favourite slot index (the
    collapse seen with the flat policy head). The critic is a separate network.
    Actions 3..5 and 10..25 (no 4th-6th team member, no gimmicks) are never
    legal in this format and keep a constant logit before masking.
    """

    def __init__(self, input_dim: int = N_FEATURES, hidden: int = 256, context: int = 128):
        super().__init__()
        if input_dim != N_FEATURES:
            raise ValueError("The slot architecture needs the full observation.")
        self.input_dim = input_dim
        self.context = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, context), nn.Tanh(),
        )
        for layer in self.context:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, np.sqrt(2))
                nn.init.zeros_(layer.bias)
        self.move_scorer = _mlp(context + MOVE_SLOT_WIDTH, 128, 1, 0.01)
        self.switch_scorer = _mlp(context + TEAM_SLOT_WIDTH, 128, 1, 0.01)
        self.critic = _mlp(input_dim, hidden, 1, 1.0)

    def parameter_groups(self) -> list[list[nn.Parameter]]:
        actor = [*self.context.parameters(), *self.move_scorer.parameters(),
                 *self.switch_scorer.parameters()]
        return [actor, list(self.critic.parameters())]

    @staticmethod
    def _score(scorer: nn.Module, context: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        expanded = context.unsqueeze(-2).expand(*slots.shape[:-1], context.shape[-1])
        return scorer(torch.cat((expanded, slots), dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        _check_mask(mask)
        context = self.context(x)
        moves = x[..., MOVE_SLOTS_START:TEAM_SLOTS_START].unflatten(-1, (4, MOVE_SLOT_WIDTH))
        team = x[..., TEAM_SLOTS_START:N_FEATURES].unflatten(-1, (TEAM_SIZE, TEAM_SLOT_WIDTH))
        logits = x.new_zeros(*x.shape[:-1], ACTION_COUNT)
        logits[..., :TEAM_SIZE] = self._score(self.switch_scorer, context, team)
        logits[..., 6:10] = self._score(self.move_scorer, context, moves)
        logits = logits.masked_fill(~mask.bool(), -1e9)
        return Categorical(logits=logits), self.critic(x).squeeze(-1)


class UntiedSlotActorCritic(SlotActorCritic):
    """Ablation: the slot network without weight sharing.

    Identical inputs, depth, widths, initialisation and critic, but every move
    slot and every team position has its OWN scorer. It keeps the direct path
    from an action's features to that action's logit and removes only the
    sharing across slots, so slot vs untied isolates weight sharing.
    """

    def __init__(self, input_dim: int = N_FEATURES, hidden: int = 256, context: int = 128):
        super().__init__(input_dim, hidden, context)
        self.move_scorer = nn.ModuleList(
            _mlp(context + MOVE_SLOT_WIDTH, 128, 1, 0.01) for _ in range(4))
        self.switch_scorer = nn.ModuleList(
            _mlp(context + TEAM_SLOT_WIDTH, 128, 1, 0.01) for _ in range(TEAM_SIZE))

    @staticmethod
    def _score(scorer: nn.ModuleList, context: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        return torch.cat([net(torch.cat((context, slots[..., i, :]), dim=-1))
                          for i, net in enumerate(scorer)], dim=-1)


class DeepFlatActorCritic(UntiedSlotActorCritic):
    """Ablation: the untied network without the direct path.

    Depth, widths, initialisation, separate scorers and critic match UNTIED, but
    each scorer reads only the context, never its own action's features. So
    untied vs deepflat isolates the direct path, and deepflat vs separate shows
    what the extra depth does on its own.
    """

    def __init__(self, input_dim: int = N_FEATURES, hidden: int = 256, context: int = 128):
        super().__init__(input_dim, hidden, context)
        self.move_scorer = nn.ModuleList(_mlp(context, 128, 1, 0.01) for _ in range(4))
        self.switch_scorer = nn.ModuleList(_mlp(context, 128, 1, 0.01) for _ in range(TEAM_SIZE))

    @staticmethod
    def _score(scorer: nn.ModuleList, context: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        return torch.cat([net(context) for net in scorer], dim=-1)


PolicyModel = ActorCritic3 | SeparateActorCritic | SlotActorCritic


def build_model(architecture: str = "slot", *, legacy_features: bool = False) -> PolicyModel:
    input_dim = LEGACY_N_FEATURES if legacy_features else N_FEATURES
    scorers = {"slot": SlotActorCritic, "untied": UntiedSlotActorCritic, "deepflat": DeepFlatActorCritic}
    if architecture in scorers:
        if legacy_features:
            raise ValueError("The slot architecture needs the action-slot features.")
        return scorers[architecture](input_dim)
    if architecture == "separate":
        return SeparateActorCritic(input_dim)
    if architecture == "shared":
        return ActorCritic3(input_dim)
    raise ValueError(f"Unknown architecture {architecture!r}")


def load_policy(source) -> PolicyModel:
    """Load a policy state dict (path or dict), detecting its architecture.

    Checkpoints from before the damage-estimate features read only the first
    LEGACY_N_FEATURES observation values, so they still evaluate correctly.
    """
    state = source if isinstance(source, dict) else torch.load(
        source, map_location="cpu", weights_only=True)
    if "move_scorer.0.weight" in state:
        model: PolicyModel = SlotActorCritic(state["context.0.weight"].shape[1])
    elif "move_scorer.0.0.weight" in state:
        direct = state["move_scorer.0.0.weight"].shape[1] > state["context.2.weight"].shape[0]
        model = (UntiedSlotActorCritic if direct else DeepFlatActorCritic)(state["context.0.weight"].shape[1])
    elif "actor.0.weight" in state:
        model = SeparateActorCritic(state["actor.0.weight"].shape[1])
    elif "encoder.0.weight" in state:
        model = ActorCritic3(state["encoder.0.weight"].shape[1])
    else:
        raise ValueError("Unrecognised policy checkpoint")
    if model.input_dim not in (LEGACY_N_FEATURES, N_FEATURES):
        raise ValueError(f"Checkpoint expects {model.input_dim} features; this code "
                         f"provides {N_FEATURES} (legacy prefix {LEGACY_N_FEATURES}).")
    model.load_state_dict(state)
    model.eval()
    return model


def as_tensors(obs: dict):
    x = torch.as_tensor(obs["observation"], dtype=torch.float32).unsqueeze(0)
    mask = torch.as_tensor(obs["action_mask"], dtype=torch.bool).unsqueeze(0)
    if x.shape != (1, N_FEATURES) or mask.shape != (1, ACTION_COUNT):
        raise ValueError(f"Unexpected observation/mask shape: {x.shape}, {mask.shape}")
    return x, mask


@torch.no_grad()
def choose_action(model: PolicyModel | None, observation, deterministic=False):
    if model is None:
        choices = np.flatnonzero(observation["action_mask"])
        if len(choices) == 0:
            raise ValueError("No legal actions")
        return int(np.random.choice(choices)), 0.0, 0.0
    state, mask = as_tensors(observation)
    dist, value = model(state, mask)
    action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
    return int(action.item()), float(dist.log_prob(action).item()), float(value.item())


def explained_variance(targets, predictions) -> float:
    """Return 1 - Var(targets - predictions) / Var(targets), or 0 if undefined."""
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    target_variance = np.var(targets)
    if target_variance <= 1e-8:
        return 0.0
    return float(1.0 - np.var(targets - predictions) / target_variance)


def ppo_update(model, optimizer, batch, bootstrap, *, gamma=.99, gae_lambda=.95,
               clip=.2, epochs=4, minibatch=64, entropy_coef=.02,
               value_coef=.5, max_grad_norm=.5):
    """Run PPO on decision states while retaining no-op steps for GAE."""
    rewards = np.asarray(batch["reward"], np.float32)
    values = np.asarray(batch["value"], np.float32)
    dones = np.asarray(batch["done"], np.float32)
    decision_mask = np.asarray(
        batch.get("decision_mask", np.ones_like(rewards, dtype=bool)),
        dtype=bool,
    )
    decision_indices = np.flatnonzero(decision_mask)
    if decision_indices.size == 0:
        raise ValueError("PPO rollout contains no agent decision states")
    adv = np.zeros_like(rewards)
    gae = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        next_value = bootstrap if i == len(rewards) - 1 else values[i + 1]
        is_live = 1.0 - dones[i]
        delta = rewards[i] + gamma * next_value * is_live - values[i]
        gae = delta + gamma * gae_lambda * is_live * gae
        adv[i] = gae
    returns = adv + values
    ev = explained_variance(
        returns[decision_mask], values[decision_mask]
    )

    obs = torch.as_tensor(
        np.stack(batch["obs"])[decision_mask], dtype=torch.float32
    )
    masks = torch.as_tensor(
        np.stack(batch["mask"])[decision_mask], dtype=torch.bool
    )
    actions = torch.as_tensor(
        np.asarray(batch["action"])[decision_mask], dtype=torch.long
    )
    old_logp = torch.as_tensor(
        np.asarray(batch["logp"])[decision_mask], dtype=torch.float32
    )
    returns = torch.as_tensor(returns[decision_mask], dtype=torch.float32)
    adv = torch.as_tensor(adv[decision_mask], dtype=torch.float32)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    metrics = defaultdict(float)
    optimized_samples = 0
    clipped_samples = 0
    for _ in range(epochs):
        for indices in torch.randperm(len(decision_indices)).split(minibatch):
            dist, val = model(obs[indices], masks[indices])
            logp = dist.log_prob(actions[indices])
            ratio = (logp - old_logp[indices]).exp()
            policy_loss = -torch.minimum(ratio * adv[indices],
                                         ratio.clamp(1 - clip, 1 + clip) * adv[indices]).mean()
            value_loss = 0.5 * (returns[indices] - val).square().mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for group in model.parameter_groups():
                nn.utils.clip_grad_norm_(group, max_grad_norm)
            optimizer.step()
            sample_count = indices.numel()
            metrics["policy_loss"] += policy_loss.item() * sample_count
            metrics["value_loss"] += value_loss.item() * sample_count
            metrics["entropy"] += entropy.item() * sample_count
            metrics["approx_kl"] += (
                ((ratio - 1) - (logp - old_logp[indices])).mean().item()
                * sample_count
            )
            clipped_samples += int(((ratio - 1).abs() > clip).sum().item())
            optimized_samples += sample_count
    result = {
        name: value / max(optimized_samples, 1)
        for name, value in metrics.items()
    }
    result["clip_fraction"] = clipped_samples / max(optimized_samples, 1)
    result["explained_variance"] = ev
    result["decision_samples"] = int(decision_indices.size)
    return result


