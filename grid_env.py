import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class WarehouseEnv(gym.Env):
    """Warehouse Robot Environment - A robot collects packages and delivers them to the delivery zone"""
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, size=7, start=(0, 0), delivery_zone=(4, 4), shelves=None, render_mode=None):
        super().__init__()
        self.size = size
        self.start = start
        self.delivery_zone = delivery_zone
        self.shelves = shelves if shelves is not None else []
        self.render_mode = render_mode
        
        # Define action and observation space
        # Actions: 0=Up, 1=Right, 2=Down, 3=Left
        self.action_space = spaces.Discrete(4)
        
        # Observation: Flattened index of the warehouse (0 to size*size - 1)
        self.observation_space = spaces.Discrete(size * size)
        
        self.robot_pos = start
        self.state_values = None # To store values for visualization
        self.current_episode = 0
        self.current_step = 0
        self.fig, self.ax = None, None

    def set_state_values(self, values):
        """
        Set state values to be displayed in the grid.
        values: 1D array of size size*size or 2D array (size, size)
        """
        self.state_values = values

    def set_episode_step(self, episode, step):
        self.current_episode = episode
        self.current_step = step

    def _get_obs(self):
        return self.pos_to_state(self.robot_pos)
    
    def pos_to_state(self, pos):
        return pos[0] * self.size + pos[1]

    def state_to_pos(self, state):
        return (state // self.size, state % self.size)

    def _get_info(self):
        return {"robot_pos": self.robot_pos}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.robot_pos = self.start
        
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), self._get_info()

    def get_transition(self, state, action):
        # Returns (next_state, reward, done)
        pos = self.state_to_pos(state)
        
        # 0=Up, 1=Right, 2=Down, 3=Left
        direction_map = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1)
        }
        
        delta = direction_map[action]
        new_pos = (pos[0] + delta[0], pos[1] + delta[1])
        
        # Check boundaries
        if 0 <= new_pos[0] < self.size and 0 <= new_pos[1] < self.size:
            if new_pos not in self.shelves:
                pos = new_pos
        
        next_state = self.pos_to_state(pos)
        
        done = False
        reward = -1
        
        if pos == self.delivery_zone:
            done = True
            reward = 10
            
        return next_state, reward, done

    def step(self, action):
        current_state = self._get_obs()
        next_state, reward, terminated = self.get_transition(current_state, action)
        
        self.robot_pos = self.state_to_pos(next_state)
        
        if self.render_mode == "human":
            self.render()
            
        return next_state, reward, terminated, False, self._get_info()

    def render(self):
        if self.fig is None:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
            self.fig.patch.set_facecolor('#1a1a2e')
            self.ax.set_xlim(-0.5, self.size - 0.5)
            self.ax.set_ylim(self.size - 0.5, -0.5)
            
        self.ax.clear()
        self.ax.set_facecolor('#16213e')
        self.ax.set_xlim(-0.5, self.size - 0.5)
        self.ax.set_ylim(self.size - 0.5, -0.5)
        self.ax.grid(True, color='#0f3460', linewidth=1.5, alpha=0.7)
        
        # Draw Delivery Zone
        delivery_rect = patches.Rectangle((self.delivery_zone[1] - 0.5, self.delivery_zone[0] - 0.5), 1, 1, linewidth=3, edgecolor='#00ff41', facecolor='#004d1a', alpha=0.8)
        self.ax.add_patch(delivery_rect)
        delivery_circle = patches.Circle((self.delivery_zone[1], self.delivery_zone[0]), 0.25, color='#00ff41', alpha=0.6)
        self.ax.add_patch(delivery_circle)
        self.ax.text(self.delivery_zone[1], self.delivery_zone[0], '⬤', ha='center', va='center', fontsize=20, color='#00ff41')

        # Draw Shelves
        for shelf in self.shelves:
            shelf_rect = patches.Rectangle((shelf[1] - 0.5, shelf[0] - 0.5), 1, 1, linewidth=2, edgecolor='#ff6b35', facecolor='#8b0000', alpha=0.9)
            self.ax.add_patch(shelf_rect)
            # Add X pattern
            self.ax.plot([shelf[1] - 0.3, shelf[1] + 0.3], [shelf[0] - 0.3, shelf[0] + 0.3], color='#ff6b35', linewidth=2)
            self.ax.plot([shelf[1] - 0.3, shelf[1] + 0.3], [shelf[0] + 0.3, shelf[0] - 0.3], color='#ff6b35', linewidth=2)
            
        # Draw Robot
        robot_circle = patches.Circle((self.robot_pos[1], self.robot_pos[0]), 0.35, color='#00d4ff', alpha=0.9, zorder=10)
        self.ax.add_patch(robot_circle)
        robot_border = patches.Circle((self.robot_pos[1], self.robot_pos[0]), 0.35, fill=False, edgecolor='#ffffff', linewidth=3, zorder=11)
        self.ax.add_patch(robot_border)
        self.ax.text(self.robot_pos[1], self.robot_pos[0], '◉', ha='center', va='center', fontsize=18, color='white', fontweight='bold', zorder=12)
        
        # Draw State Values
        if self.state_values is not None:
            flat_values = np.array(self.state_values).flatten()
            for r in range(self.size):
                for c in range(self.size):
                    idx = r * self.size + c
                    if idx < len(flat_values):
                        val = flat_values[idx]
                        # Color gradient based on value
                        color = '#00ff88' if val > 5 else '#00ccff' if val > 0 else '#888888'
                        self.ax.text(c, r - 0.35, f'{val:.1f}', ha='center', va='center', color=color, fontsize=7, fontweight='bold', alpha=0.8)

        # Set Title with Episode and Step
        self.ax.set_title(f"🏭 WAREHOUSE AI ROBOT | Episode: {self.current_episode} | Step: {self.current_step}", 
                         fontsize=14, fontweight='bold', color='#00d4ff', pad=20)

        plt.pause(0.1)

    def close(self):
        if self.fig:
            plt.close(self.fig)
