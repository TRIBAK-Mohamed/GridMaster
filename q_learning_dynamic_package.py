import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
import time
from grid_env import WarehouseEnv
from q_learning_moving_package import MovingPackageEnv, train_q_learning

class DynamicPackageEnv(MovingPackageEnv):
    def step(self, action):
        # Move robot
        obs, reward, terminated, truncated, info = super().step(action)
        
        # Move package randomly with some probability (e.g., 50%)
        if not terminated and random.random() < 0.5:
            # Try to move package to adjacent cell (conveyor belt simulation)
            direction_map = {
                0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)
            }
            move = direction_map[random.randint(0, 3)]
            new_delivery = (self.delivery_zone[0] + move[0], self.delivery_zone[1] + move[1])
            
            # Check bounds and shelves
            if (0 <= new_delivery[0] < self.size and 
                0 <= new_delivery[1] < self.size and 
                new_delivery not in self.shelves and
                new_delivery != self.robot_pos): # Don't move on top of robot
                
                self.delivery_zone = new_delivery
                
        # Re-calculate observation because package moved
        obs = self._get_obs()
        
        # Check termination again in case package moved onto robot or robot moved onto package
        if self.robot_pos == self.delivery_zone:
            terminated = True
            reward = 10
            
        return obs, reward, terminated, truncated, info

def run_dynamic_package_agent():
    size = 7
    start = (0, 0)
    shelves = [(1, 1), (1, 2), (2, 2), (3, 1)]
    
    # Create environment for training
    # Note: Training on a static package environment (MovingPackageEnv) might be enough 
    # if the state space covers all (robot, package) pairs. 
    # The transition dynamics of the package moving might confuse standard Q-learning 
    # if it treats it as a static environment.
    # However, if the package moves randomly, the robot just sees itself in a new state (robot, new_package).
    # So a policy trained on "reach any package" should work even if the package moves, 
    # as long as the robot reacts to the new state.
    
    print("Training Q-Learning Agent (on Moving Package Env)...")
    # We train on the MovingPackageEnv because it explores the state space (robot, package) effectively.
    # If we trained on DynamicPackageEnv, it would also work, but maybe harder to converge if package runs away.
    train_env = MovingPackageEnv(size=size, start=start, shelves=shelves, render_mode=None)
    Q = train_q_learning(train_env, episodes=15000) 
    print("Training Completed.")
    
    # Test with Dynamic Package
    env = DynamicPackageEnv(size=size, start=start, shelves=shelves, render_mode="human")
    
    for i in range(3):
        print(f"Test Episode {i+1}")
        state, info = env.reset()
        
        terminated = False
        steps = 0
        
        while not terminated and steps < 100: # Limit steps
            # Update Value Function visualization for the CURRENT package location
            current_delivery = env.delivery_zone
            delivery_idx = env.pos_to_state(current_delivery)
            
            # Extract V for this package location
            V_grid = np.zeros((size, size))
            for r in range(size):
                for c in range(size):
                    robot_pos = (r, c)
                    robot_idx = env.pos_to_state(robot_pos)
                    # State index in Q-table
                    s_idx = robot_idx * (size * size) + delivery_idx
                    
                    # V(s) = max_a Q(s, a)
                    V_grid[r, c] = np.max(Q[s_idx])
            
            env.set_state_values(V_grid)
            
            steps += 1
            env.set_episode_step(i + 1, steps)

            action = np.argmax(Q[state])
            state, reward, terminated, truncated, info = env.step(action)
            time.sleep(0.2)
            
        if terminated:
            print("Package Delivered!")
        else:
            print("Timeout!")
            
        time.sleep(1)
        
    env.close()

if __name__ == "__main__":
    run_dynamic_package_agent()
