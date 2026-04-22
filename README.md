# DQN Agent for Ms. Pac-Man

A Deep Q-Network (DQN) implementation that trains an AI agent to play **Ms. Pac-Man** on the Atari platform using reinforcement learning.

## Project Overview

This project implements a DQN agent that learns to play Ms. Pac-Man by interacting with the game environment. The agent uses a convolutional neural network to process game frames and learn optimal actions through experience replay and temporal difference learning.

## What is DQN?

Deep Q-Network (DQN) is a reinforcement learning algorithm that combines:
- **Q-Learning**: A value-based learning method that learns the expected future rewards for each action
- **Deep Neural Networks**: To approximate Q-values for high-dimensional state spaces (game frames)
- **Experience Replay**: Storing and randomly sampling past experiences to break temporal correlations
- **Target Network**: A separate network that stabilizes training

## Project Structure

```
DQN/
├── main.py                          # Main script for training/playing
├── NN.py                           # DQN neural network implementation
├── reshape_observation_space.py    # Image preprocessing utilities
├── dqn_playground.ipynb           # Jupyter notebook for experimentation
├── atari_*.keras                   # Saved trained models
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

### File Descriptions

#### `main.py`
The main execution script that handles both training and testing modes:
- **Training Mode**: Trains the DQN agent on Ms. Pac-Man for multiple episodes
- **Playing Mode**: Loads a pre-trained model and runs it with minimal exploration (greedy policy)

#### `NN.py`
Contains the `DQN` class with the neural network architecture and training logic:
- **Network Architecture**: 3 Conv2D layers followed by dense layers
- **Methods**:
  - `build_network()`: Creates the neural network
  - `epsilon_greedy()`: Balances exploration and exploitation
  - `train()`: Updates the main network using experience replay
  - `update_target_network()`: Syncs target network weights
  - `store_transition()`: Stores experiences in replay buffer
  - `save_network()` / `load_network()`: Model persistence

#### `reshape_observation_space.py`
Preprocesses raw Atari game frames:
- Crops unnecessary parts of the frame
- Converts RGB to grayscale
- Removes background color
- Normalizes pixel values to [-1, 1]
- Reduces dimensionality for faster processing

#### `dqn_playground.ipynb`
Jupyter notebook for experimentation and visualization.

## Installation

### Requirements
- Python 3.8+
- TensorFlow 2.x
- gymnasium
- ale-py (Atari Learning Environment)
- NumPy

### Setup

```bash
# Install required packages from requirements.txt
pip install -r requirements.txt

# Verify ALE environments are available
python -c "import gymnasium; import ale_py; gymnasium.register_envs(ale_py)"
```

## Usage

### Training Mode

To train the agent:

1. Open `main.py` and set:
   ```python
   TRAIN_MODE = True
   EPISODE_TO_LOAD = 0  # Start from scratch or load existing model
   ```

2. Run the script:
   ```bash
   python main.py
   ```

**Training Configuration** (in `main.py`):
- `num_episodes`: Number of episodes to train (default: 12)
- `num_timesteps`: Steps per episode (default: 20000)
- `batch_size`: Experience replay batch size (default: 8)

**Key Hyperparameters** (in `NN.py`):
- `gamma`: Discount factor (0.9) - How much to value future rewards
- `epsilon`: Exploration rate (0.8) - Probability of random action
- `replay_buffer`: Size of experience buffer (5000)
- `update_rate`: Frequency of target network updates (1000 steps)
- `learning_rate`: Neural network learning rate (0.0001)

### Testing/Playing Mode

To test a trained model:

1. Open `main.py` and set:
   ```python
   TRAIN_MODE = False
   EPISODE_TO_LOAD = 15  # Load model from atari_15.keras
   ```

2. Set exploration rate to low (greedy policy):
   ```python
   dqn.epsilon = 0.1  # Lower = more greedy, 0 = fully greedy
   ```

3. Run the script:
   ```bash
   python main.py
   ```

The agent will play the game with visualization and display the total return.

## Neural Network Architecture

The DQN uses a Convolutional Neural Network optimized for processing game frames:

```
Input: (88, 80, 1)  # Preprocessed grayscale image
  ↓
Conv2D(32 filters, 8×8 kernel, stride 4) + ReLU
  ↓
Conv2D(64 filters, 4×4 kernel, stride 2) + ReLU
  ↓
Conv2D(64 filters, 3×3 kernel, stride 1) + ReLU
  ↓
Flatten
  ↓
Dense(512 units) + ReLU
  ↓
Dense(action_size units)  # Q-values for each action
```

## How It Works

### Training Loop
1. **Observe**: Agent receives current game state (preprocessed frame)
2. **Act**: Uses epsilon-greedy strategy to select action
3. **Experience**: Stores (state, action, reward, next_state, done) in replay buffer
4. **Learn**: Samples random batch from buffer and trains the network
5. **Update**: Periodically syncs target network with main network

### Epsilon-Greedy Strategy
- With probability `epsilon`: Choose random action (exploration)
- Otherwise: Choose action with highest Q-value (exploitation)
- Epsilon decays over time for more exploitation as training progresses

### Experience Replay
- Breaks temporal correlations by randomly sampling past experiences
- Improves sample efficiency and training stability
- Buffer size: 5000 transitions

## Model Persistence

Trained models are saved as Keras files:
- **Save**: `dqn.save_network(episode_number)` → `atari_{episode_number}.keras`
- **Load**: `dqn.load_network(episode_number)` → loads from `atari_{episode_number}.keras`

## Tips for Training

1. **Start with short training**: Test with `num_episodes=2` to verify setup works
2. **Monitor performance**: Watch the game render to see agent behavior improve
3. **Adjust hyperparameters**:
   - Lower `epsilon` for more exploitation
   - Increase `batch_size` for more stable training (but slower)
   - Adjust `learning_rate` if training is unstable
4. **Save checkpoints**: Regularly save models during training
5. **Use GPU**: Enable GPU acceleration for faster training

## Expected Behavior

- **Early training**: Agent moves randomly and learns basic game mechanics
- **Mid training**: Agent starts collecting pellets and avoiding ghosts
- **Late training**: Agent develops strategies to navigate and maximize score

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No module named 'ale_py'" | Run `pip install ale-py` and register environments |
| Slow training | Use GPU, reduce `num_timesteps`, or increase `batch_size` |
| Model not loading | Check file path and ensure `atari_{N}.keras` exists |
| Poor performance | Train longer, adjust epsilon decay, or modify network architecture |

## Future Improvements

- Add epsilon decay schedule
- Implement Double DQN for better stability
- Add prioritized experience replay
- Support multiple Atari games
- Add performance metrics and plotting
- Implement Dueling DQN architecture

## References

- Original DQN Paper: [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Atari Learning Environment](https://github.com/mgbellemare/Arcade-Learning-Environment)

## License

This project is provided as-is for educational purposes.
