"""Train PPO in the flood-fill network's shape, from random weights or, with --init, from a weights file. Run from this directory.

Settings and reward match ../train_ppo.py: 16 games at once, 128 moves per update, and only the final result as reward,
against each of the three opponents in turn. The actor is the same 203 weights and 30 repeated steps as flood_network.py. It
starts from random kernels, so nothing about flood fill is built in. The critic is the same 32-unit network as in
../train_ppo.py. It's only used during training and isn't saved. Stops at --steps or --max-minutes, whichever comes first.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import flood_network as fn  # noqa: E402
import game  # noqa: E402
import train_ppo as base  # noqa: E402

STEPS = 30
OFF = -1.0


def padded(x, fill):
    return F.pad(x, (1, 1, 1, 1), value=fill)


class FloodActor(nn.Module):
    """The same forward pass as flood_network.py, in PyTorch."""

    def __init__(self, steps=STEPS):
        super().__init__()
        self.steps = steps
        for name, shape in fn.SHAPES.items():
            scale = 0.001 if name == "w_output" else 0.1 if name.startswith("w_") else 0.0
            self.register_parameter(name, nn.Parameter(torch.randn(shape) * scale))

    def conv(self, inputs, kernel, bias):
        return torch.tanh(F.conv2d(torch.cat(inputs, dim=1), kernel.unsqueeze(0)) + bias)

    def forward(self, x):
        batch = x.shape[0]
        grid = x.view(batch, fn.SIZE, fn.SIZE, fn.INPUT_CHANNELS).permute(0, 3, 1, 2)
        me, opponent = padded(grid[:, fn.ME:fn.ME + 1], 0.0), padded(grid[:, fn.OPPONENT:fn.OPPONENT + 1], 0.0)
        walls = padded(grid[:, fn.MY_WALLS:fn.THEIR_WALLS + 1], 0.0)

        free = padded(self.conv([walls], self.w_free, self.b_free), OFF)
        start = torch.tanh(
            F.conv2d(torch.cat([me, free], dim=1), self.w_start) + self.b_start.view(1, fn.ACTIONS, 1, 1)
        )
        # One image per move from here on, all sharing weights.
        start_one = padded(start.reshape(batch * fn.ACTIONS, 1, fn.SIZE, fn.SIZE), OFF)
        opponent_all = opponent.repeat_interleave(fn.ACTIONS, dim=0)
        free_all = free.repeat_interleave(fn.ACTIONS, dim=0)
        opp_start = self.conv([opponent_all, free_all, start_one], self.w_opp_start, self.b_opp_start)
        head_on = self.conv([opponent_all, start_one], self.w_head_on, self.b_head_on)

        mine, theirs = start_one, padded(opp_start, OFF)
        first_mine = None
        for step in range(self.steps):
            next_mine = self.conv([mine, theirs, free_all], self.w_mine, self.b_mine)
            next_theirs = self.conv([theirs, mine, free_all], self.w_theirs, self.b_theirs)
            mine, theirs = padded(next_mine, OFF), padded(next_theirs, OFF)
            if step == 0:
                first_mine = next_mine
        maps = (start_one[:, :, 1:-1, 1:-1], head_on, first_mine, mine[:, :, 1:-1, 1:-1], theirs[:, :, 1:-1, 1:-1])
        summed = torch.stack([m.sum(dim=(1, 2, 3)) for m in maps], dim=1)
        return (summed * self.w_output).sum(dim=1).view(batch, fn.ACTIONS)


def export(actor, path):
    arrays = {name: getattr(actor, name).detach().numpy().astype(np.float64) for name in fn.SHAPES}
    np.savez(path, steps=actor.steps, **arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--max-minutes", type=float, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=20_000)
    parser.add_argument("--name", default=None)
    parser.add_argument("--init", default=None, help="start the actor from these weights instead of random ones")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    actor = FloodActor()
    if args.init:
        start_weights = fn.load(args.init)
        assert start_weights["steps"] == actor.steps
        with torch.no_grad():
            for name in fn.SHAPES:
                getattr(actor, name).copy_(torch.as_tensor(start_weights[name], dtype=torch.float32))
    critic = base.make_mlp(1, 1.0)
    parameters = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr, eps=1e-5)

    env = base.VecGames(args.envs, args.seed)
    gamma, lam, clip, entropy_coef, value_coef = 0.99, 0.95, 0.2, 0.01, 0.5
    epochs, minibatches = 4, 4
    n, t = args.envs, args.rollout
    name = args.name or f"ppo_seed{args.seed}"

    curve = []
    obs = torch.as_tensor(env.observe())
    total, start, next_log = 0, time.time(), 0
    limit = args.max_minutes * 60
    grad_norm = entropy = 0.0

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
                grad_norm = float(nn.utils.clip_grad_norm_(list(actor.parameters()), 1e9))
                nn.utils.clip_grad_norm_(parameters, 0.5)
                optimizer.step()
                entropy = dist.entropy().mean().item()

        if total >= next_log:
            scores = {k: float(np.mean(v)) if v else None for k, v in env.finished.items()}
            minutes = (time.time() - start) / 60
            curve.append({"steps": total, "scores_last_300": scores, "minutes": minutes, "actor_grad_norm": grad_norm, "entropy": entropy})
            print(f"steps={total} minutes={minutes:.1f} grad={grad_norm:.3g} entropy={entropy:.3f} {scores}", flush=True)
            next_log += args.log_every
            export(actor, f"weights/{name}.npz")

    export(actor, f"weights/{name}.npz")
    Path(f"results/{name}_curve.json").write_text(
        json.dumps({"seed": args.seed, "steps": total, "curve": curve}, indent=2) + "\n"
    )
    print("saved", name, "steps", total, "minutes", (time.time() - start) / 60, flush=True)


if __name__ == "__main__":
    main()
