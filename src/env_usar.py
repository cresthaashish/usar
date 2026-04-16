import numpy as np
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector
from gymnasium import spaces


class USARGridEnv(AECEnv):
    """
    Minimal USAR-like PettingZoo AEC env (v2) Optimized:
    - Grid world with obstacles, hazards, survivors
    - Multiple drone agents explore & detect survivors
    - Localized penalties for collisions/hazards to prevent "lazy swarm"
    """

    metadata = {"name": "usar_grid_v0"}

    def __init__(
            self,
            grid_size=12,
            n_agents=3,
            n_survivors=3,
            n_obstacles=12,
            n_hazards=6,
            max_steps=300,
            seed=0,
            noise_std=0.03,
            scan_radius=1,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.n_agents = int(n_agents)
        self.n_survivors = int(n_survivors)
        self.n_obstacles = int(n_obstacles)
        self.n_hazards = int(n_hazards)
        self.max_steps = int(max_steps)
        self.noise_std = float(noise_std)
        self.scan_radius = int(scan_radius)

        self.rng = np.random.default_rng(seed)

        self.agents = [f"drone_{i}" for i in range(self.n_agents)]
        self.possible_agents = self.agents[:]

        self.action_spaces = {a: spaces.Discrete(6) for a in self.agents}

        # Observation vector (9):
        # [x, y, vx, vy] (normalized),
        # nearest_survivor_dist, nearest_obstacle_dist, nearest_hazard_dist,
        # teammate_mean_dist, last_team_reward
        self.obs_dim = 9
        self.observation_spaces = {
            a: spaces.Box(low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)
            for a in self.agents
        }

        self.reset()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.t = 0
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self.rewards = {a: 0.0 for a in self.agents}

        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int8)

        # Place obstacles (1), hazards (2), survivors (3)
        self.obstacles = self._sample_positions(self.n_obstacles)
        self.hazards = self._sample_positions(self.n_hazards, avoid=set(self.obstacles))
        self.survivors = self._sample_positions(
            self.n_survivors, avoid=set(self.obstacles) | set(self.hazards)
        )

        for (x, y) in self.obstacles:
            self.grid[x, y] = 1
        for (x, y) in self.hazards:
            self.grid[x, y] = 2
        for (x, y) in self.survivors:
            self.grid[x, y] = 3

        # Place drones (avoid obstacles/hazards/survivors)
        avoid = set(self.obstacles) | set(self.hazards) | set(self.survivors)
        drone_positions = self._sample_positions(self.n_agents, avoid=avoid)
        self.drone_pos = {f"drone_{i}": drone_positions[i] for i in range(self.n_agents)}

        # previous positions for velocity
        self.prev_drone_pos = dict(self.drone_pos)

        self.found_survivors = set()
        self.last_team_reward = 0.0

        # metrics
        self.collisions = 0
        self.hazard_entries = 0
        self.scans = 0
        self.steps_taken = 0
        self.first_survivor_step = None
        self.visited = set(self.drone_pos.values())

        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.reset()

        return self._get_obs(self.agent_selection)

    def _sample_positions(self, k, avoid=None):
        avoid = avoid or set()
        positions = []
        tries = 0
        while len(positions) < k:
            tries += 1
            if tries > 10000:
                raise RuntimeError("Could not sample positions (grid too full).")
            x = int(self.rng.integers(0, self.grid_size))
            y = int(self.rng.integers(0, self.grid_size))
            if (x, y) in avoid or (x, y) in positions:
                continue
            positions.append((x, y))
        return positions

    def observe(self, agent):
        return self._get_obs(agent)

    def _get_obs(self, agent):
        x, y = self.drone_pos[agent]
        px, py = self.prev_drone_pos.get(agent, (x, y))

        # velocity normalized to [-1, 1]
        vx = (x - px) / max(1, (self.grid_size - 1))
        vy = (y - py) / max(1, (self.grid_size - 1))
        vx = float(np.clip(vx * 2, -1.0, 1.0))
        vy = float(np.clip(vy * 2, -1.0, 1.0))

        x_n = (x / (self.grid_size - 1)) * 2 - 1
        y_n = (y / (self.grid_size - 1)) * 2 - 1

        surv_dist = self._nearest_dist((x, y), [s for s in self.survivors if s not in self.found_survivors])
        obs_dist = self._nearest_dist((x, y), self.obstacles)
        haz_dist = self._nearest_dist((x, y), self.hazards)

        teammate_dists = []
        for a in self.agents:
            if a == agent:
                continue
            teammate_dists.append(self._manhattan((x, y), self.drone_pos[a]))
        teammate_mean = float(np.mean(teammate_dists)) if teammate_dists else 0.0

        def norm_d(d):
            if np.isinf(d):
                base = 1.0
            else:
                base = (float(d) / (2 * (self.grid_size - 1))) * 2 - 1
            if self.noise_std > 0:
                base += float(self.rng.normal(0.0, self.noise_std))
            return float(np.clip(base, -1.0, 1.0))

        teammate_mean_n = (teammate_mean / (2 * (self.grid_size - 1))) * 2 - 1

        return np.array(
            [
                float(x_n),
                float(y_n),
                vx,
                vy,
                norm_d(surv_dist),
                norm_d(obs_dist),
                norm_d(haz_dist),
                float(np.clip(teammate_mean_n, -1.0, 1.0)),
                float(np.clip(self.last_team_reward, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _manhattan(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _nearest_dist(self, pos, targets):
        if len(targets) == 0:
            return np.inf
        return min(self._manhattan(pos, t) for t in targets)

    def step(self, action):
        agent = self.agent_selection
        self.steps_taken += 1

        if self.terminations[agent] or self.truncations[agent]:
            self.rewards[agent] = 0.0
            self.agent_selection = self._agent_selector.next()
            return

        team_reward = 0.0
        individual_penalty = 0.0  # Track selfish mistakes separately

        x, y = self.drone_pos[agent]
        self.prev_drone_pos[agent] = (x, y)

        nx, ny = x, y
        if action == 1:
            nx -= 1
        elif action == 2:
            nx += 1
        elif action == 3:
            ny -= 1
        elif action == 4:
            ny += 1
        elif action == 5:
            self.scans += 1
            for sx, sy in self.survivors:
                if (sx, sy) in self.found_survivors:
                    continue
                if self._manhattan((x, y), (sx, sy)) <= self.scan_radius:
                    self.found_survivors.add((sx, sy))
                    team_reward += 5.0
                    if self.first_survivor_step is None:
                        self.first_survivor_step = self.t

        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
            cell = self.grid[nx, ny]
            if cell == 1:
                individual_penalty -= 1.0  # Only punish the bad driver
                self.collisions += 1
                nx, ny = x, y
            else:
                self.drone_pos[agent] = (nx, ny)
                self.visited.add((nx, ny))
                if (nx, ny) not in self.visited:
                    team_reward += 0.05
                self.visited.add((nx, ny))
                if cell == 2:
                    individual_penalty -= 2.0  # Only punish the bad driver
                    self.hazard_entries += 1

        # Increased urgency to prevent hovering in place forever
        team_reward -= 0.05

        done_all = len(self.found_survivors) == len(self.survivors)
        self.t += 1
        time_up = self.t >= self.max_steps

        # Track last team reward for observation
        self.last_team_reward = float(np.tanh(team_reward / 5.0))

        # Distribute rewards
        for a in self.agents:
            if a == agent:
                self.rewards[a] = team_reward + individual_penalty
            else:
                self.rewards[a] = team_reward

        if done_all:
            for a in self.agents:
                self.terminations[a] = True
        if time_up:
            for a in self.agents:
                self.truncations[a] = True

        self.agent_selection = self._agent_selector.next()

    def render(self):
        grid = self.grid.copy()
        for a in self.agents:
            x, y = self.drone_pos[a]
            grid[x, y] = 7
        return grid