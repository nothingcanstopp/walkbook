"""PPO, as small as it gets and still trains a walk.

All of it runs on the CPU. The physics is mujoco.rollout over the cores (env.py) and takes about half
of every update; the two networks are small enough that the rest is quick too.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import machine
from .env import STEP
from .robot import CannotTrain

HORIZON = 24  # policy steps per robot between updates
GAMMA, LAMBDA = 0.99, 0.95
EPOCHS, BATCHES = 5, 4
CLIP, ENTROPY, KL = 0.2, 0.001, 0.01
NOISE = 0.5  # how far the first, untrained actions scatter, in units of action


def mlp(n_in: int, hidden: tuple, n_out: int) -> nn.Sequential:
    layers, last = [], n_in
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ELU()]
        last = h
    return nn.Sequential(*layers, nn.Linear(last, n_out))


class Normalizer:
    def __init__(self, n: int):
        self.mean, self.var, self.count = np.zeros(n), np.ones(n), 1e-4

    def update(self, x: np.ndarray) -> None:
        m, v, k = x.mean(0), x.var(0), len(x)
        d, tot = m - self.mean, self.count + k
        self.var = (self.var * self.count + v * k + d * d * self.count * k / tot) / tot
        self.mean = self.mean + d * k / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10), dtype=torch.float32)


class Agent:
    def __init__(self, n_obs: int, n_priv: int, n_act: int, noise: float = NOISE):
        self.actor = mlp(n_obs, (256, 256, 128), n_act)
        self.critic = mlp(n_priv, (512, 256, 128), 1)
        self.log_std = nn.Parameter(torch.full((n_act,), float(np.log(noise))))
        self.norm, self.norm_v = Normalizer(n_obs), Normalizer(n_priv)
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters(), self.log_std], lr=1e-3)
        self.lr, self.iter = 1e-3, 0

    def save(self, path: Path) -> None:
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "log_std": self.log_std.data, "opt": self.opt.state_dict(),
                    "norm": vars(self.norm), "norm_v": vars(self.norm_v), "lr": self.lr, "iter": self.iter}, path)

    def load(self, path: Path) -> None:
        c = torch.load(path, weights_only=False)
        self.actor.load_state_dict(c["actor"])
        self.critic.load_state_dict(c["critic"])
        self.log_std.data = c["log_std"]
        self.opt.load_state_dict(c["opt"])
        vars(self.norm).update(c["norm"])
        vars(self.norm_v).update(c["norm_v"])
        self.lr, self.iter = c["lr"], c["iter"]


def collect(agent: Agent, world) -> tuple[dict, dict]:
    n = world.n
    buf = {k: [] for k in ("obs", "priv", "act", "logp", "val", "rew", "done")}
    logs: dict = {}
    obs, priv = world.observe()
    for _ in range(HORIZON):
        agent.norm.update(obs)
        agent.norm_v.update(priv)
        o, p = agent.norm(obs), agent.norm_v(priv)
        with torch.no_grad():
            dist = torch.distributions.Normal(agent.actor(o), agent.log_std.exp())
            act = dist.sample()
            logp, val = dist.log_prob(act).sum(1), agent.critic(p).squeeze(1)
        reward, done, timeout, info = world.step(act.numpy().astype(np.float64))
        obs, priv = world.observe()
        if timeout.any():
            # an episode cut by the clock is not a fall: what the critic thought the robot still had
            # coming is added back. The robot is already reset, so the value before the step stands in.
            reward = reward + GAMMA * val.numpy() * timeout
        for k, v in zip(buf, (o, p, act, logp, val, torch.as_tensor(reward, dtype=torch.float32), torch.as_tensor(done, dtype=torch.float32))):
            buf[k].append(v)
        for k, v in info.items():
            logs[k] = logs.get(k, 0.0) + v / HORIZON
    with torch.no_grad():
        last = agent.critic(agent.norm_v(priv)).squeeze(1)
    b = {k: torch.stack(v) for k, v in buf.items()}
    adv, run = torch.zeros(HORIZON, n), torch.zeros(n)
    for t in reversed(range(HORIZON)):
        nxt = last if t == HORIZON - 1 else b["val"][t + 1]
        alive = 1.0 - b["done"][t]
        run = b["rew"][t] + GAMMA * nxt * alive - b["val"][t] + GAMMA * LAMBDA * alive * run
        adv[t] = run
    b["ret"] = adv + b["val"]
    b["adv"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    logs["reward"] = float(b["rew"].mean()) / STEP
    return {k: v.flatten(0, 1) for k, v in b.items()}, logs


def update(agent: Agent, b: dict) -> dict:
    size = len(b["obs"])
    stats = {"kl": 0.0, "v_loss": 0.0}
    for _ in range(EPOCHS):
        for idx in torch.randperm(size).chunk(BATCHES):
            for g in agent.opt.param_groups:
                g["lr"] = agent.lr
            dist = torch.distributions.Normal(agent.actor(b["obs"][idx]), agent.log_std.exp())
            logp = dist.log_prob(b["act"][idx]).sum(1)
            ratio = (logp - b["logp"][idx]).exp()
            adv = b["adv"][idx]
            pi_loss = -torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).mean()
            val = agent.critic(b["priv"][idx]).squeeze(1)
            old = b["val"][idx]
            clipped = old + (val - old).clamp(-CLIP, CLIP)
            v_loss = torch.max((val - b["ret"][idx]) ** 2, (clipped - b["ret"][idx]) ** 2).mean()
            loss = pi_loss + v_loss - ENTROPY * dist.entropy().sum(1).mean()
            agent.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*agent.actor.parameters(), *agent.critic.parameters(), agent.log_std], 1.0)
            agent.opt.step()
            with torch.no_grad():
                kl = (b["logp"][idx] - logp).mean().item()
                agent.log_std.clamp_(min=float(np.log(0.05)), max=0.0)
            # the step size follows the KL, as in rsl_rl
            if kl > 2 * KL:
                agent.lr = max(1e-5, agent.lr / 1.5)
            elif 0 < kl < KL / 2:
                agent.lr = min(1e-3, agent.lr * 1.5)
            stats["kl"] += kl / (EPOCHS * BATCHES)
            stats["v_loss"] += v_loss.item() / (EPOCHS * BATCHES)
    return stats


class Threads:
    """Finds how many threads torch should use here by trying each choice on the first updates. One a
    core is right on a Mac and nothing is tried there. On the 32 rented cores I tried, one a core
    made the learning half of an update several times slower than it had to be, and uneven."""

    def __init__(self, rounds: int = 3):
        most = min(torch.get_num_threads(), machine.fast_cores())
        torch.set_num_threads(most)
        self.choices = [] if platform.system() == "Darwin" else [n for n in (most, most // 2, most // 4, most // 8) if n >= 4]
        self.took = {n: [] for n in self.choices}
        self.left = rounds * len(self.choices) if len(self.choices) > 1 else 0
        self.now = most

    def before(self, done: int) -> None:
        # the first update of a run warms things up and is not counted
        if self.left and done:
            self.now = self.choices[self.left % len(self.choices)]
            torch.set_num_threads(self.now)

    def after(self, done: int, seconds: float) -> None:
        if not (self.left and done):
            return
        self.took[self.now].append(seconds)
        self.left -= 1
        if not self.left:
            mid = {n: sorted(t)[len(t) // 2] for n, t in self.took.items()}
            self.now = min(mid, key=mid.get)
            torch.set_num_threads(self.now)
            print(f"torch stays on {self.now} threads (its part of an update took " + ", ".join(f"{t:.1f} s on {n}" for n, t in mid.items()) + ")", flush=True)


def policy(agent: Agent, world, out: Path, steps: int) -> dict:
    """Everything needed to run the policy without torch: the network as plain numbers and the robot's
    stance, gains and joint order it was trained with."""
    robot = world.robot
    r3 = lambda a: [round(float(x), 6) for x in np.asarray(a).ravel()]
    layers = [{"w": [r3(row) for row in m.weight.detach().numpy()], "b": r3(m.bias.detach().numpy())} for m in agent.actor if isinstance(m, nn.Linear)]
    side = robot.path.with_suffix(".toml")
    return {
        "walkbook": 1, "kind": world.kind, **world.remember(out),
        "robot": os.path.relpath(robot.path, out),
        "config": os.path.relpath(side, out) if side.is_file() else None,
        "drive": robot.drive, "hold": robot.hold, "feet": robot.feet, "group": robot.group,
        "stance": robot.stance, "scale": robot.scale, "kp": robot.kp, "kd": robot.kd, "peak": robot.peak,
        "height": robot.height, "quat": list(robot.quat), "walk_speed": robot.walk_speed, "stride_hz": robot.stride_hz, "swing": robot.swing,
        "updates": agent.iter, "steps": steps,
        "mean": r3(agent.norm.mean), "std": r3(np.sqrt(agent.norm.var + 1e-8)), "layers": layers,
    }


def train(world, out: Path, updates: int = 1500, seed: int = 0, resume: bool = False, on_update=None) -> Path:
    """Train on a world: env.Walk, or mimic.Mimic."""
    robot, robots = world.robot, world.n
    ckpt = out / "last.pt"
    if resume and not ckpt.is_file():
        raise CannotTrain(f"there is no run in {out} to carry on from. Leave --resume out to start one")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    agent = Agent(world.n_obs, world.n_priv, world.na, getattr(world, "noise", NOISE))
    threads = Threads()
    if resume:
        agent.load(ckpt)
    elif (out / "log.jsonl").exists():
        (out / "log.jsonl").unlink()
    (out / "run.json").write_text(json.dumps({**machine.describe(), "robot": robot.name, "kind": world.kind, "robots": robots, "threads": world.threads, "seed": seed}, indent=1))

    def save() -> None:
        agent.save(ckpt)
        (out / "policy.json").write_text(json.dumps(policy(agent, world, out, agent.iter * HORIZON * robots)))

    log = (out / "log.jsonl").open("a")
    t0, spent = time.time(), 0.0
    if resume and (out / "log.jsonl").stat().st_size:
        spent = json.loads((out / "log.jsonl").read_text().splitlines()[-1])["minutes"]
    print(f"{robots} robots on {world.threads} threads, {updates - agent.iter} updates of {HORIZON * robots:,} steps\n")
    done = 0  # updates in this sitting
    try:
        while agent.iter < updates:
            t = time.time()
            world.physics = 0.0
            threads.before(done)
            batch, logs = collect(agent, world)
            gathered = time.time() - t
            logs.update(update(agent, batch))
            threads.after(done, time.time() - t - world.physics)
            agent.iter += 1
            done += 1
            # where the time of this update went: stepping the robots, the rest of gathering, learning
            logs.update(iter=agent.iter, steps=agent.iter * HORIZON * robots, std=float(agent.log_std.detach().exp().mean()), lr=agent.lr,
                        fps=HORIZON * robots / (time.time() - t), minutes=spent + (time.time() - t0) / 60,
                        physics=world.physics, gather=gathered - world.physics, learn=time.time() - t - gathered)
            log.write(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in logs.items()}) + "\n")
            log.flush()
            if agent.iter % 10 == 0 or agent.iter == 1:
                print(f"{agent.iter:5d}  reward {logs['reward']:6.2f}/s  {world.headline(logs)}  noise {logs['std']:.2f}  "
                      f"{logs['fps'] / 1e3:.0f}k steps/s  {logs['minutes']:.0f} min", flush=True)
            if agent.iter % 50 == 0:
                save()
            if on_update:
                on_update(agent, world, logs)
    except KeyboardInterrupt:
        print(f"\nstopped at update {agent.iter}. --resume carries on from here")
    save()
    world.close()
    return out / "policy.json"
