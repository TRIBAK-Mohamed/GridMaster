# GridMaster

**GridMaster** is a Reinforcement Learning project that implements an intelligent warehouse robot using Gymnasium and various RL algorithms. The robot navigates through a warehouse grid to collect and deliver packages while avoiding shelves.

## 🤖 Overview

GridMaster's AI robot operates in a grid-based warehouse environment where it must:
- Navigate from a starting position to delivery zones
- Avoid collision with shelves (obstacles)
- Minimize steps taken (each step costs -1 reward)
- Successfully deliver packages (+10 reward)

## 📁 Files

- `grid_env.py`: Contains the `WarehouseEnv` class, a custom Gymnasium environment for warehouse navigation.
- `random_robot.py`: Runs a random robot with policy evaluation.
- `value_robot.py`: Implements **Value Iteration** (finding optimal $V^*$ via Bellman Optimality).
- `policy_iteration_robot.py`: Implements **Policy Iteration** (evaluating $V^\pi$ using the State Value formula, then improving $\pi$).
- `q_learning_moving_package.py`: Implements **Q-Learning** where the package location is randomized at the start of each episode. The robot learns a policy for every (robot, package) pair.
- `q_learning_dynamic_package.py`: Implements a robot that chases a package that moves *during* the episode (conveyor belt simulation).

## 🚀 How to Run

1.  **Install Dependencies**:
    ```bash
    pip install gymnasium numpy matplotlib
    ```

2.  **Run Robots**:
    ```bash
    python random_robot.py
    python value_robot.py
    python policy_iteration_robot.py
    python q_learning_moving_package.py
    python q_learning_dynamic_package.py
    ```

## 🎯 Algorithms Implemented

GridMaster demonstrates multiple reinforcement learning approaches:

1. **Value Iteration**: Model-based dynamic programming using Bellman optimality
2. **Policy Iteration**: Alternates between policy evaluation and policy improvement
3. **Q-Learning (Moving Package)**: Model-free learning for randomized package locations
4. **Q-Learning (Dynamic Package)**: Handles packages that move during episodes

## 🎨 Features

- **Modern UI**: Futuristic dark theme with neon colors
- **Real-time Visualization**: Watch the robot learn and navigate
- **State Values Display**: See the learned values for each grid position
- **Multiple Scenarios**: Static and dynamic package locations

---

*GridMaster - Master the Grid, Optimize the Path* 🚀
