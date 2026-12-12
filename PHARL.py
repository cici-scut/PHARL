import argparse
import collections
import json
import multiprocessing as mp
import pickle
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Env import env_hybrid
from basic_function import utils


@dataclass
class Config:
    pop_size: int = 40  # n: number of perturbed variants
    n_actor: int = 5  # N_agent
    dim_Ae: int = 5  # N_action (excluding the mandatory no-op)
    sigma: float = 0.05
    lr: float = 0.002  # eta_theta
    selector_lr: float = 0.005  # eta_phi
    adversary_lr: float = 0.001  # eta_xi
    n_stable_history: int = 100  # N_epsilon
    n_pairs: int = 4  # N_K
    n_representative: int = 10  # N_C
    crossover_interval: int = 20
    adversary_interval: int = 20
    n_episode: int = 5000
    n_core: int = 15
    seed: int = 0

    confidence_window: int = 100
    ppo_clip: float = 0.2
    ppo_epochs: int = 4
    horizon: float = 5.0
    p_s1: float = 1.0
    p_s2: float = 10000.0
    p_a1: float = 1.0
    p_a2: float = 1.0
    max_steps: int = 10000
    save_interval: int = 100


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


class Selector(nn.Module):
    def __init__(self, dim_input, n_actor, dim_action):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(dim_input, 64), nn.ReLU(),
                                      nn.Linear(64, 64), nn.ReLU())
        self.agent_head = nn.Linear(64, n_actor)
        self.action_head = nn.Linear(64, dim_action)

    def forward(self, x):
        h = self.features(x)
        return self.agent_head(h), self.action_head(h)


class Actor:
    def __init__(self, dim_state, dim_Ae, rng):
        self.shapes = ((dim_state, 128), (128, 128), (128, 128), (128, dim_Ae + 1))
        self.params = np.concatenate([
            np.concatenate((rng.standard_normal((a, b)).ravel() / np.sqrt(a),
                            np.zeros(b))) for a, b in self.shapes
        ])
        self.params += rng.normal(0, 0.1, self.params.size)
        self.reshaped_params = []

    def reshape_params(self):
        self.reshaped_params, i = [], 0
        for a, b in self.shapes:
            n_w = a * b
            self.reshaped_params.extend((self.params[i:i + n_w].reshape(a, b),
                                         self.params[i + n_w:i + n_w + b]))
            i += n_w + b

    def __call__(self, x):
        x = np.asarray(x).reshape(-1)
        for i in range(len(self.shapes)):
            x = x @ self.reshaped_params[2 * i] + self.reshaped_params[2 * i + 1]
            if i < len(self.shapes) - 1:
                x = np.tanh(x)
        return int(np.argmax(x))

    def with_params(self, params):
        other = object.__new__(Actor)
        other.shapes = self.shapes
        other.params = np.asarray(params).copy()
        other.reshaped_params = []
        return other


class Adversary(nn.Module):
    def __init__(self, dim_s0, n_faults):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_s0, 64), nn.Tanh(),
                                 nn.Linear(64, n_faults))

    def forward(self, s0):
        return self.net(s0)


def hybrid_distribution(adversary, s0, success_count):
    p_success = torch.softmax(-tensor(success_count), dim=0)
    n = len(success_count)
    alpha = float(-(p_success * p_success.clamp_min(1e-30).log()).sum() / np.log(n)) if n > 1 else 1.0
    alpha = float(np.clip(alpha, 0.0, 1.0))
    with torch.no_grad():
        p_adv = adversary(tensor(s0)).softmax(dim=-1)
        p_hybrid = alpha * p_adv + (1 - alpha) * p_success
    return p_hybrid, p_adv, alpha


def update_adversary(adversary, optimizer, buffer, cfg):
    if not buffer:
        return None
    s0, c, g, p_old, q_old = zip(*buffer)
    s0, c = tensor(np.stack(s0)), torch.as_tensor(c, dtype=torch.long)
    advantage = -tensor(g)
    p_old, q_old = tensor(p_old).clamp_min(1e-30), tensor(q_old).clamp_min(1e-30)
    is_weight = (p_old / q_old).detach()
    for _ in range(cfg.ppo_epochs):
        logp = adversary(s0).log_softmax(dim=-1).gather(1, c[:, None]).squeeze(1)
        ratio = torch.exp(logp - p_old.log())
        clipped = ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip)
        loss = -(is_weight * torch.minimum(ratio * advantage, clipped * advantage)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    buffer.clear()
    return float(loss.detach())


def select_policy(selector, x, epsilon, dim_Ae, greedy=False):
    y_agent, y_action = selector(tensor(x))
    with torch.no_grad():
        if greedy:
            i_actor = int(y_agent.argmax())
            chosen = y_action.topk(dim_Ae).indices
        else:
            explore = bool(torch.rand(()) < epsilon)
            a = torch.ones_like(y_agent) if explore else y_agent
            b = torch.ones_like(y_action) if explore else y_action
            i_actor = int(torch.multinomial(a.softmax(0), 1))
            chosen = torch.multinomial(F.logsigmoid(b).softmax(0), dim_Ae, replacement=False)
        Ae = [0] + sorted((chosen + 1).tolist())
    return i_actor, Ae, y_agent, y_action


def return_confidence(history, effective_return):
    history.append(float(effective_return))
    lo, hi = min(history), max(history)
    return 1.0 if hi - lo < 1e-12 else float(np.clip((effective_return - lo) / (hi - lo), 0, 1))


def update_selector(optimizer, y_agent, y_action, i_actor, Ae, omega):
    label = torch.zeros_like(y_action)
    label[[a - 1 for a in Ae[1:]]] = 1.0
    loss1 = F.cross_entropy(y_agent[None, :], torch.tensor([i_actor]))
    loss2 = F.binary_cross_entropy_with_logits(y_action, label, reduction='sum')
    loss = float(omega) * (loss1 + loss2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss1.detach()), float(loss2.detach())


def prepare_operating_state(env):
    if hasattr(env, 'prepare_operating_state'):
        return np.asarray(env.prepare_operating_state(), dtype=np.float32).reshape(-1)
    return np.zeros(1, dtype=np.float32)


def apply_contingency(env, fault_index):
    env.reset(int(fault_index))
    x = env.get_contingency_features() if hasattr(env, 'get_contingency_features') else env.state
    return np.asarray(x, dtype=np.float32).reshape(-1)


def run_episode(actor, Ae, env, cfg):
    actor.reshape_params()
    state = env.state
    step_return = 0.0
    n_syn = env.basic_system.n_basic_syn
    for _ in range(cfg.max_steps):
        action = Ae[actor(state)]
        onehot_action = np.zeros(n_syn + 1)
        onehot_action[action] = 1.0 / env.system.n_division_syn
        map_action = onehot_action[1:].tolist() + [0.0] * (2 * n_syn)
        state, reward, terminated, truncated, info = env.step(map_action)
        step_return += float(reward)
        if terminated or truncated:
            break
    else:
        raise RuntimeError('Episode exceeded max_steps without termination.')
    stable = bool(env.stable)
    if not stable:
        ts = float(info.get('ts', env.t))
        G = -cfg.p_s1 * max(0.0, cfg.horizon - ts) - cfg.p_s2
    elif 'Cact' in info and 'Cinv' in info:
        G = -cfg.p_a1 * float(info['Cact']) - cfg.p_a2 * float(info['Cinv'])
    else:
        G = step_return
    if not np.isfinite(G):
        raise ValueError('Non-finite episodic return: inspect the environment.')
    if stable and G <= -cfg.p_s2:
        raise ValueError('Eq. (6) requires p_s2 > maximum weighted feasible action cost.')
    return float(G), stable, info


def workers(job):
    actor, Ae, snapshot, cfg, rollout_seed = job
    set_seed(rollout_seed)
    return run_episode(actor, Ae, pickle.loads(snapshot), cfg)


def evaluate_batch(actors, Ae, snapshot, cfg, rollout_seed, pool):
    jobs = [(actor, Ae, snapshot, cfg, rollout_seed) for actor in actors]
    if pool is not None:
        return pool.map(workers, jobs)
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        return list(map(workers, jobs))
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)


def sum_conditions(rewards, stables):
    return bool(np.any(stables[:-1])), bool(np.max(rewards[:-1]) > rewards[-1])


def interactive_update(actor, noises, rewards, stables, cfg):
    condition1, condition2 = sum_conditions(rewards, stables)
    if condition1 and condition2:
        direction = rewards[:-1] @ noises / (len(noises) * cfg.sigma)
        actor.params += cfg.lr * direction
    return condition1, condition2


def crossover_update(actors, selector, env, cfg, rng, pool):
    if len(actors) < 2 or cfg.n_pairs == 0:
        return 0
    candidates = []
    for _ in range(cfg.n_pairs):
        i, j = rng.choice(len(actors), size=2, replace=False)
        w = rng.random()
        candidates.append(actors[i].with_params(w * actors[i].params + (1 - w) * actors[j].params))
    subsets = [[] for _ in actors]
    for c in rng.choice(len(env.fault_infos), size=min(cfg.n_representative, len(env.fault_infos)), replace=False):
        prepare_operating_state(env)
        x = apply_contingency(env, c)
        i, Ae, _, _ = select_policy(selector, x, 0, cfg.dim_Ae, greedy=True)
        subsets[i].append((Ae, pickle.dumps(env), int(rng.integers(2 ** 31))))
    replacements = 0
    for i, tasks in enumerate(subsets):
        if not tasks:
            continue
        scores = np.zeros(1 + len(candidates))
        for Ae, snapshot, seed in tasks:
            batch = evaluate_batch([actors[i]] + candidates, Ae, snapshot, cfg, seed, pool)
            scores += [r[0] for r in batch]
        best = int(np.argmax(scores))
        if best != 0 and scores[best] > scores[0]:
            actors[i] = candidates[best - 1].with_params(candidates[best - 1].params)
            replacements += 1
    return replacements


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f'Cannot serialize {type(obj).__name__}')


def save_checkpoint(path, actors, selector, adversary, cfg, episode, success_count, epsilon, dim_s0, dim_x):
    np.save(path / 'shapes.npy', np.asarray(actors[0].shapes, dtype=int))
    np.save(path / 'actors.npy', np.stack([a.params for a in actors]))
    torch.save(selector.state_dict(), path / 'selector.pth')
    torch.save(adversary.state_dict(), path / 'adversary.pth')
    (path / 'config.json').write_text(json.dumps({**asdict(cfg), 'episode': episode,
                                                  'dim_s0': dim_s0, 'dim_x': dim_x, 'dim_state': actors[0].shapes[0][0],
                                                  'dim_action': selector.action_head.out_features,
                                                  'success_count': success_count.tolist(), 'epsilon': epsilon},
                                                 indent=2))


def train(env, cfg, save_path):
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    n_faults = len(env.fault_infos)
    n_actions = int(env.basic_system.n_basic_syn)
    if n_faults < 1 or not 1 <= cfg.dim_Ae <= n_actions:
        raise ValueError('Need at least one fault and 1 <= dim_Ae <= number of physical actions.')
    if min(cfg.pop_size, cfg.n_actor, cfg.n_episode, cfg.n_stable_history, cfg.confidence_window,
           cfg.crossover_interval, cfg.adversary_interval, cfg.ppo_epochs, cfg.save_interval) < 1 or cfg.sigma <= 0:
        raise ValueError('Invalid training hyperparameters.')
    s0 = prepare_operating_state(env)
    x = apply_contingency(env, 0)
    dim_state = np.asarray(env.state).size
    actors = [Actor(dim_state, cfg.dim_Ae, rng) for _ in range(cfg.n_actor)]
    selector = Selector(x.size, cfg.n_actor, n_actions)
    adversary = Adversary(s0.size, n_faults)
    selector_optimizer = torch.optim.SGD(selector.parameters(), lr=cfg.selector_lr)
    adversary_optimizer = torch.optim.Adam(adversary.parameters(), lr=cfg.adversary_lr)
    success_count = np.zeros(n_faults, dtype=int)
    stable_history = collections.deque([0] * cfg.n_stable_history, maxlen=cfg.n_stable_history)
    effective_returns = [collections.deque(maxlen=cfg.confidence_window) for _ in range(n_faults)]
    adversary_buffer, ep_rewards = [], []
    epsilon = 1.0
    path = Path(save_path)
    path.mkdir(parents=True, exist_ok=True)
    start = time.time()
    pool = mp.get_context('spawn').Pool(cfg.n_core) if cfg.n_core > 1 else None
    try:
        with (path / 'info.jsonl').open('w', encoding='utf-8') as log:
            for e in range(1, cfg.n_episode + 1):
                s0 = prepare_operating_state(env)
                p_hybrid, p_adv, alpha = hybrid_distribution(adversary, s0, success_count)
                c = int(torch.multinomial(p_hybrid, 1))
                x = apply_contingency(env, c)
                i_actor, Ae, y_agent, y_action = select_policy(selector, x, epsilon, cfg.dim_Ae)
                snapshot = pickle.dumps(env)
                rollout_seed = int(rng.integers(2 ** 31))
                actor = actors[i_actor]
                noises = rng.standard_normal((cfg.pop_size, actor.params.size))
                variants = [actor.with_params(actor.params + cfg.sigma * z) for z in noises]
                batch = evaluate_batch(variants + [actor], Ae, snapshot, cfg, rollout_seed, pool)
                rewards = np.asarray([r[0] for r in batch])
                stables = np.asarray([r[1] for r in batch], dtype=bool)
                condition1, condition2 = sum_conditions(rewards, stables)
                stable_history.append(int(condition1))
                epsilon = 1.0 - sum(stable_history) / cfg.n_stable_history
                loss1 = loss2 = omega = 0.0
                if condition1:
                    success_count[c] += 1
                    G_eff = float(rewards[:-1][stables[:-1]].max())
                    omega = return_confidence(effective_returns[c], G_eff)
                    loss1, loss2 = update_selector(selector_optimizer, y_agent, y_action, i_actor, Ae, omega)
                interactive_update(actor, noises, rewards, stables, cfg)
                adversary_buffer.append((s0.copy(), c, float(rewards[-1]), float(p_adv[c]), float(p_hybrid[c])))
                replaced = 0
                if e % cfg.crossover_interval == 0:
                    replaced = crossover_update(actors, selector, env, cfg, rng, pool)
                adversary_loss = None
                if e % cfg.adversary_interval == 0:
                    adversary_loss = update_adversary(adversary, adversary_optimizer, adversary_buffer, cfg)
                pure_i, pure_Ae, _, _ = select_policy(selector, x, 0, cfg.dim_Ae, greedy=True)
                G, stable, info = evaluate_batch([actors[pure_i]], pure_Ae, snapshot, cfg, rollout_seed, pool)[0]
                ep_rewards.append(G)
                record = {'episode': e, 'fault_index': c, 'actor': i_actor, 'Ae': Ae,
                          'reward': G, 'stable': stable, 'G_now': float(rewards[-1]),
                          'MA_reward': float(np.mean(ep_rewards[-20:])), 'epsilon': epsilon,
                          'alpha': alpha, 'omega': omega, 'loss1': loss1, 'loss2': loss2,
                          'adversary_loss': adversary_loss, 'condition1': condition1,
                          'condition2': condition2, 'actor_updated': condition1 and condition2,
                          'crossover_replacements': replaced, 'success_count': success_count.tolist(),
                          'evaluation_info': info}
                log.write(json.dumps(record, default=json_default) + '\n')
                log.flush()
                print(f'episode {e:5d} G={G:10.3f} stable={int(stable)} '
                      f'epsilon={epsilon:.3f} alpha={alpha:.3f} SUM={int(condition1 and condition2)} '
                      f'cross={replaced} time={time.time() - start:.1f}s')
                if e % cfg.save_interval == 0 or e == cfg.n_episode:
                    save_checkpoint(path, actors, selector, adversary, cfg, e, success_count, epsilon, s0.size, x.size)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return actors, selector, adversary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['118', '300'], default='118')
    p.add_argument('--load-path', default='../data/case39.xlsx')
    p.add_argument('--save-path', default=None)
    p.add_argument('--episodes', type=int, default=None)
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--horizon', type=float, default=5.0)
    args = p.parse_args()
    cfg = Config(seed=args.seed, horizon=args.horizon)
    if args.case == '300':
        cfg.n_actor, cfg.n_representative = 8, 20
        cfg.lr, cfg.selector_lr, cfg.adversary_lr = 0.001, 0.001, 0.0001
    set_seed(cfg.seed)
    fault_infos = utils.get_fault_infos(args.load_path)
    reward_infos = {'invalid': -0.5, 'ESS action': -1, 'syn action': -50, 'unstable': -100}
    env = env_hybrid.create_environment(args.load_path, [1, cfg.horizon], fault_infos,
                                        reward_infos, [0], if_numba=True)
    if not hasattr(env, 'prepare_operating_state'):
        print('WARNING: fixed operating-point fallback s0=0; add the adapter hook for variable operating states.')
    if args.episodes is not None:
        cfg.n_episode = args.episodes
    if args.workers is not None:
        cfg.n_core = args.workers
    torch.set_num_threads(1)
    save_path = args.save_path or '../output/PHARL/revised'
    train(env, cfg, save_path)


if __name__ == '__main__':
    mp.freeze_support()
    main()
