#!/usr/bin/env python3
"""
FrozenLake Q-learning (from scratch)
- Works with both old `gym` and new `gymnasium` APIs
- Trains a tabular Q-learning agent on FrozenLake
- Plots learning curve and prints evaluation score
"""

import numpy as np
import matplotlib.pyplot as plt

# Try to import gymnasium first, then fall back to gym
try:
    import gymnasium as gym
    NEW_API = True
except ImportError:
    import gym
    NEW_API = False


def make_env(env_id_preferred="FrozenLake-v1", is_slippery=True, render_mode=None):
    """Create a FrozenLake environment, trying both v1 (gymnasium) and v0 (old gym)."""
    try:
        return gym.make(env_id_preferred, is_slippery=is_slippery, render_mode=render_mode)
    except Exception:
        return gym.make("FrozenLake-v0", is_slippery=is_slippery)


def q_learning_frozenlake(
    episodes=5000,
    alpha=0.8,
    gamma=0.99,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay=0.9995,
    is_slippery=True,
    seed=42,
    eval_episodes=100,
    render=False,
):
    rng = np.random.default_rng(seed)
    env = make_env(is_slippery=is_slippery, render_mode="human" if render else None)

    nS = env.observation_space.n
    nA = env.action_space.n
    Q = np.zeros((nS, nA), dtype=np.float32)

    def epsilon_greedy_action(state, epsilon):
        if rng.random() < epsilon:
            return env.action_space.sample()
        return int(np.argmax(Q[state]))

    returns = []
    epsilon = eps_start

    for ep in range(episodes):
        if NEW_API:
            state, info = env.reset(seed=seed + ep)
        else:
            out = env.reset(seed=seed + ep)
            state = out[0] if isinstance(out, tuple) else out

        done = False
        total_reward = 0

        while not done:
            action = epsilon_greedy_action(state, epsilon)

            if NEW_API:
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            else:
                step_out = env.step(action)
                if len(step_out) == 5:
                    next_state, reward, terminated, truncated, info = step_out
                    done = terminated or truncated
                else:
                    next_state, reward, done, info = step_out

            best_next = np.max(Q[next_state]) 
            td_target = reward + gamma * best_next * (0.0 if done else 1.0)
            td_error = td_target - Q[state, action] 
            Q[state, action] += alpha * td_error

            state = next_state
            total_reward += reward

        returns.append(total_reward)
        epsilon = max(eps_end, epsilon * eps_decay)

        if (ep + 1) % (episodes // 10) == 0:
            avg_last = np.mean(returns[-100:])
            print(f"Episode {ep+1}/{episodes} | ε={epsilon:.3f} | avg_return(last100)={avg_last:.3f}")

    # Evaluation
    def run_eval_episode():
        if NEW_API:
            s, info = env.reset(seed=seed + 10000)
        else:
            out = env.reset(seed=seed + 10000)
            s = out[0] if isinstance(out, tuple) else out

        done = False
        total = 0
        while not done:
            a = int(np.argmax(Q[s]))
            if NEW_API:
                s2, r, terminated, truncated, info = env.step(a)
                done = terminated or truncated
            else:
                step_out = env.step(a)
                if len(step_out) == 5:
                    s2, r, terminated, truncated, info = step_out
                    done = terminated or truncated
                else:
                    s2, r, done, info = step_out
            total += r
            s = s2
        return total

    scores = [run_eval_episode() for _ in range(eval_episodes)]
    avg_eval = float(np.mean(scores))
    print(f"\nEvaluation over {eval_episodes} episodes: avg return = {avg_eval:.3f}")

    # Plot
    plt.figure(figsize=(8, 4))
    window = 100
    if len(returns) >= window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(returns, kernel, mode="valid")
        xs = np.arange(window - 1, window - 1 + len(smoothed))
        plt.plot(xs, smoothed, label=f"Moving avg (window={window})")
    plt.plot(returns, alpha=0.3, label="Episode return")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title(f"FrozenLake Q-learning (is_slippery={is_slippery}) | avg_eval={avg_eval:.2f}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    env.close()
    return Q, returns, avg_eval



# Gym/Gymnasium FrozenLake actions: 0=LEFT, 1=DOWN, 2=RIGHT, 3=UP
ACTION_TO_ARROW = {0: "←", 1: "↓", 2: "→", 3: "↑"}

def policy_from_q(Q):
    """Greedy action per state from Q-table."""
    return np.argmax(Q, axis=1).astype(int)

def print_policy_arrows(env, Q):
    """
    Print a grid with arrows for F tiles; keep S, G, H as-is.
    Works with FrozenLake 4x4 or 8x8 (or any square size).
    """
    pi = policy_from_q(Q)
    nS = env.observation_space.n
    size = int(np.sqrt(nS))
    desc = getattr(env, "desc", None)
    if desc is None and hasattr(env.unwrapped, "desc"):
        desc = env.unwrapped.desc
    if isinstance(desc, np.ndarray):
        desc = desc.astype("U1")  # bytes->str

    grid = []
    for s in range(nS):
        r, c = divmod(s, size)
        tile = desc[r][c] if desc is not None else "F"
        if tile in ("S", "G", "H"):
            cell = tile
        else:  # "F"
            a = pi[s]
            cell = ACTION_TO_ARROW.get(a, "?")
        grid.append(cell)

    # Pretty print
    print("\nGreedy policy (arrows) — S=start, G=goal, H=hole:")
    for r in range(size):
        row = " ".join(grid[r*size:(r+1)*size])
        print(row)

def plot_state_value_heatmap(env, Q, title="State value V(s) = max_a Q(s,a)"):
    """Heatmap of state values; S/G/H shown on top."""
    nS = env.observation_space.n
    size = int(np.sqrt(nS))
    V = np.max(Q, axis=1).reshape(size, size)

    desc = getattr(env, "desc", None)
    if desc is None and hasattr(env.unwrapped, "desc"):
        desc = env.unwrapped.desc
    if isinstance(desc, np.ndarray):
        desc = desc.astype("U1")

    plt.figure(figsize=(5, 5))
    plt.imshow(V, origin="upper")
    plt.title(title)
    plt.colorbar(label="V(s)")
    # overlay labels
    for r in range(size):
        for c in range(size):
            label = desc[r][c] if desc is not None else ""
            if label in ("S","G","H"):
                plt.text(c, r, label, ha="center", va="center", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    Q, returns, avg_eval = q_learning_frozenlake(
        episodes=8000,
        alpha=0.8,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.9995,
        is_slippery=True,
        seed=123,
        eval_episodes=200,
        render=False,
    )

    env = make_env(is_slippery=True)
    print_policy_arrows(env, Q)
    plot_state_value_heatmap(env, Q, title="FrozenLake — learned V(s)")
    env.close()