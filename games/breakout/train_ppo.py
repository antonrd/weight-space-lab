"""Train a PPO baseline with the same actor shape, starting from its own random weights.

Saves the actor in the format evaluate.py reads, plus a training curve in results/.
Stops at --steps or --max-minutes, whichever comes first.
"""
import argparse
import json
import logging
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

logging.disable(logging.WARNING)
from minatar import Environment  # noqa: E402

STEP_CAP = 10_000


def make_mlp(out_size, final_gain):
    layers = [nn.Linear(400, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, out_size)]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            gain = final_gain if layer.out_features == out_size else np.sqrt(2)
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class VecBreakout:
    def __init__(self, n, seed):
        self.envs = [Environment("breakout", sticky_action_prob=0.1) for _ in range(n)]
        for i, env in enumerate(self.envs):
            env.seed(seed + i)
            env.reset()
        self.returns = np.zeros(n)
        self.lengths = np.zeros(n, dtype=int)
        self.finished = deque(maxlen=200)

    def observe(self):
        return np.stack([e.state().reshape(-1) for e in self.envs]).astype(np.float32)

    def step(self, actions):
        rewards = np.zeros(len(self.envs), dtype=np.float32)
        dones = np.zeros(len(self.envs), dtype=np.float32)
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            reward, done = env.act(int(action))
            self.returns[i] += reward
            self.lengths[i] += 1
            rewards[i] = reward
            if done or self.lengths[i] >= STEP_CAP:
                dones[i] = 1.0
                self.finished.append(self.returns[i])
                self.returns[i] = 0
                self.lengths[i] = 0
                env.reset()
                env.last_action = 0
        return rewards, dones


def export(actor, path):
    a, b, c = actor[0], actor[2], actor[4]
    arrays = {
        "W1": a.weight, "b1": a.bias,
        "W2": b.weight, "b2": b.bias,
        "W3": c.weight, "b3": c.bias,
    }
    np.savez(path, **{k: v.detach().numpy().astype(np.float64) for k, v in arrays.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--max-minutes", type=float, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    actor = make_mlp(6, 0.01)
    critic = make_mlp(1, 1.0)
    parameters = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr, eps=1e-5)

    env = VecBreakout(args.envs, args.seed * 100_000)
    gamma, lam, clip, entropy_coef, value_coef = 0.99, 0.95, 0.2, 0.01, 0.5
    epochs, minibatches = 4, 4
    n, t = args.envs, args.rollout

    curve = []
    obs = torch.as_tensor(env.observe())
    total, start, next_log = 0, time.time(), 0

    while total < args.steps and time.time() - start < args.max_minutes * 60:
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (1 - total / args.steps)

        obs_buf = torch.zeros(t, n, 400)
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

        b_obs = obs_buf.reshape(-1, 400)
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
            mean_return = float(np.mean(env.finished)) if env.finished else None
            minutes = (time.time() - start) / 60
            curve.append({"steps": total, "mean_return_last_200": mean_return, "minutes": minutes})
            print(f"steps={total} return={mean_return} minutes={minutes:.1f}", flush=True)
            next_log += 100_000

    name = args.name or f"ppo_seed{args.seed}"
    export(actor, f"weights/{name}.npz")
    Path(f"results/{name}_curve.json").write_text(
        json.dumps({"seed": args.seed, "steps": total, "curve": curve}, indent=2) + "\n"
    )
    print("saved", name, "steps", total, "minutes", (time.time() - start) / 60)


if __name__ == "__main__":
    main()
