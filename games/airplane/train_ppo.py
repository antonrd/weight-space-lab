"""Train a PPO baseline with the same actor shape as the handwritten networks, starting from its own random weights.

The reward is the game's own: 1 for each green collected, with a red ending the episode. Games stop at the same
10,000-step cap as scoring. Saves the actor in the format evaluate.py reads, plus a training curve in results/.
Stops at --steps or --max-minutes, whichever comes first.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

import game


def make_mlp(out_size, final_gain):
    layers = [nn.Linear(game.INPUTS, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, out_size)]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            gain = final_gain if layer.out_features == out_size else np.sqrt(2)
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class VecGames:
    """Training seeds start at 100,000,000, far from the scored seeds and the diagnostic seeds."""

    def __init__(self, n, seed):
        self.next_seed = seed * 100_000_000
        self.games = [self._new() for _ in range(n)]
        self.scores = np.zeros(n)
        self.steps = np.zeros(n, dtype=int)
        self.finished = deque(maxlen=300)

    def _new(self):
        self.next_seed += 1
        return game.Game(self.next_seed)

    def observe(self):
        return np.stack([g.state() for g in self.games]).astype(np.float32)

    def step(self, actions):
        rewards = np.zeros(len(self.games), dtype=np.float32)
        dones = np.zeros(len(self.games), dtype=np.float32)
        for i, action in enumerate(actions):
            reward, done = self.games[i].step(int(action))
            rewards[i] = reward
            self.scores[i] += reward
            self.steps[i] += 1
            if done or self.steps[i] >= game.STEP_CAP:
                dones[i] = 1.0
                self.finished.append((self.scores[i], self.steps[i]))
                self.games[i] = self._new()
                self.scores[i] = 0
                self.steps[i] = 0
        return rewards, dones


def export(actor, path):
    a, b, c = actor[0], actor[2], actor[4]
    arrays = {"W1": a.weight, "b1": a.bias, "W2": b.weight, "b2": b.bias, "W3": c.weight, "b3": c.bias}
    np.savez(path, **{k: v.detach().numpy().astype(np.float64) for k, v in arrays.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--max-minutes", type=float, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    actor = make_mlp(game.ACTIONS, 0.01)
    critic = make_mlp(1, 1.0)
    parameters = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr, eps=1e-5)

    env = VecGames(args.envs, args.seed)
    gamma, lam, clip, entropy_coef, value_coef = 0.99, 0.95, 0.2, 0.01, 0.5
    epochs, minibatches = 4, 4
    n, t = args.envs, args.rollout

    curve = []
    obs = torch.as_tensor(env.observe())
    total, start, next_log = 0, time.time(), 0
    limit = args.max_minutes * 60

    while total < args.steps and time.time() - start < limit:
        progress = max(total / args.steps, (time.time() - start) / limit)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * max(0.02, 1 - progress)

        obs_buf = torch.zeros(t, n, game.INPUTS)
        act_buf = torch.zeros(t, n, dtype=torch.long)
        logp_buf = torch.zeros(t, n)
        val_buf = torch.zeros(t, n)
        rew_buf = torch.zeros(t, n)
        done_buf = torch.zeros(t, n)

        with torch.no_grad():
            for step in range(t):
                dist = torch.distributions.Categorical(logits=actor(obs))
                action = dist.sample()
                obs_buf[step] = obs
                act_buf[step] = action
                logp_buf[step] = dist.log_prob(action)
                val_buf[step] = critic(obs).squeeze(-1)
                rewards, dones = env.step(action.numpy())
                rew_buf[step] = torch.as_tensor(rewards)
                done_buf[step] = torch.as_tensor(dones)
                obs = torch.as_tensor(env.observe())
            total += t * n

            next_value = critic(obs).squeeze(-1)
            adv_buf = torch.zeros(t, n)
            gae = torch.zeros(n)
            for step in reversed(range(t)):
                following = next_value if step == t - 1 else val_buf[step + 1]
                live = 1.0 - done_buf[step]
                delta = rew_buf[step] + gamma * following * live - val_buf[step]
                gae = delta + gamma * lam * live * gae
                adv_buf[step] = gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(-1, game.INPUTS)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)
        size = b_obs.shape[0]
        for _ in range(epochs):
            order = torch.randperm(size)
            for chunk in order.chunk(minibatches):
                dist = torch.distributions.Categorical(logits=actor(b_obs[chunk]))
                ratio = (dist.log_prob(b_act[chunk]) - b_logp[chunk]).exp()
                adv = b_adv[chunk]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
                value_loss = (critic(b_obs[chunk]).squeeze(-1) - b_ret[chunk]).pow(2).mean()
                loss = policy_loss + value_coef * value_loss - entropy_coef * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 0.5)
                optimizer.step()

        if total >= next_log:
            score = float(np.mean([f[0] for f in env.finished])) if env.finished else None
            steps = float(np.mean([f[1] for f in env.finished])) if env.finished else None
            minutes = (time.time() - start) / 60
            curve.append({"steps": total, "score_last_300": score, "game_steps_last_300": steps, "minutes": minutes})
            print(f"steps={total} minutes={minutes:.1f} score={score} game_steps={steps}", flush=True)
            next_log += 100_000

    name = args.name or f"ppo_seed{args.seed}"
    export(actor, f"weights/{name}.npz")
    Path(f"results/{name}_curve.json").write_text(
        json.dumps({"seed": args.seed, "steps": total, "curve": curve}, indent=2) + "\n"
    )
    print("saved", name, "steps", total, "minutes", (time.time() - start) / 60, flush=True)


if __name__ == "__main__":
    main()
