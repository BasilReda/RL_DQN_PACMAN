from NN import DQN
from reshape_observation_space import preprocess_state
import gymnasium as gym
import ale_py

# Register ALE environments
gym.register_envs(ale_py)

# Create the environment
env = gym.make("ALE/MsPacman-v5", render_mode="human")
state_size = (88, 80, 1)
action_size = env.action_space.n


dqn = DQN(state_size, action_size)

TRAIN_MODE = False
EPISODE_TO_LOAD = 12

if not TRAIN_MODE:
    dqn.load_network(EPISODE_TO_LOAD)
    dqn.epsilon = 0.1  # Set epsilon to 0 for greedy policy (no randomness)
    
    for i in range(1):
        Return = 0
        state = preprocess_state(env.reset()[0])
        
        while True:
            env.render()
            action = dqn.epsilon_greedy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = preprocess_state(next_state)
            
            state = next_state
            Return += reward
            
            if terminated or truncated:
                print(f'Game {i}, Return: {Return}')
                break
    
    env.close()

else:
    # Training mode
    dqn._network(EPISODE_TO_LOAD)
    
    num_episodes = 12
    num_timesteps = 20000
    batch_size = 8
    time_step = 0
    
    for i in range(num_episodes):
        Return = 0
        state = preprocess_state(env.reset()[0])
        
        for t in range(num_timesteps):
            print(t, '/', i)
            env.render()
            time_step += 1
            
            if time_step % dqn.update_rate == 0:
                dqn.update_target_network()
            
            action = dqn.epsilon_greedy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = preprocess_state(next_state)
            
            dqn.store_transition(state, action, reward, next_state, terminated or truncated)
            state = next_state
            Return += reward
            
            if len(dqn.replay_buffer) >= batch_size:
                dqn.train(batch_size)
            
            if terminated or truncated:
                print('Episode: ', i, ', Return: ', Return)
                break
        
        dqn.save_network(i + 4)
    
    env.close()