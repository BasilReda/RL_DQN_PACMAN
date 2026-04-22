from tensorflow.keras.models import Sequential , load_model
from tensorflow.keras.layers import Dense, Activation , Flatten , Conv2D
from tensorflow.keras.optimizers import Adam
from collections import deque
import random
import numpy as np
import gymnasium as gym
from reshape_observation_space import preprocess_state
class DQN():
    def __init__(self , state_size , action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.replay_buffer = deque(maxlen = 5000)
        self.gamma = 0.9
        self.epsilon = 0.8
        self.update_rate = 1000
        self.main_network = self.build_network()
        self.target_network = self.build_network()
        self.target_network.set_weights(self.main_network.get_weights())

    def build_network(self):
        model = Sequential()
        model.add(Conv2D(32, (8, 8), strides=4, padding="same",
                        input_shape=self.state_size, activation='relu'))
        model.add(Conv2D(64, (4, 4), strides=2, padding="same", activation='relu'))
        model.add(Conv2D(64, (3, 3), strides=1, padding="same", activation='relu'))
        model.add(Flatten())
        model.add(Dense(512, activation='relu'))
        model.add(Dense(self.action_size, activation='linear'))
        model.compile(loss="mse", optimizer=Adam(learning_rate=0.0001))
        return model
    
    def store_transition(self ,state , action , reward , next_state , done):
        self.replay_buffer.append((state , action ,reward , next_state , done))
    
    def epsilon_greedy(self , state):
        if random.uniform(0 , 1) < self.epsilon:
            return random.randint(0 ,self.action_size-1)
        else:
            state = np.expand_dims(state, axis=0) if len(state.shape) == 3 else state
            q_values = self.main_network.predict(state , verbose = 0)
            return np.argmax(q_values[0])
    
    def train(self , batch_size):
        mini_batch = random.sample(self.replay_buffer, batch_size)
        states = np.array([transition[0] for transition in mini_batch])
        actions = np.array([transition[1] for transition in mini_batch])
        rewards = np.array([transition[2] for transition in mini_batch])
        next_states = np.array([transition[3] for transition in mini_batch])
        dones = np.array([transition[4] for transition in mini_batch])
        
        # Batch predict
        target_q_values = self.target_network.predict(next_states, verbose=0)
        main_q_values = self.main_network.predict(states, verbose=0)
        
        # Update Q-values
        for i in range(batch_size):
            if not dones[i]:
                main_q_values[i][actions[i]] = rewards[i] + self.gamma * np.amax(target_q_values[i])
            else:
                main_q_values[i][actions[i]] = rewards[i]
        
        # Train with proper batch shapes
        self.main_network.fit(states, main_q_values, epochs=1, verbose=0)

    def update_target_network(self):
        self.target_network.set_weights(self.main_network.get_weights())
        
    def save_network(self , i):
        self.main_network.save(f"atari_{i}.keras")
        
    def play_game(self , i):
        model = load_model(f"atari_{i}.keras")
        done = False
        env = gym.make("ALE/MsPacman-v5", render_mode="human")
        state = env.reset()[0]
        state = int(state)
        env.render()
        while not done:
            action = np.argmax(model.predict(preprocess_state(state))[0])
            next_state , reward ,terminated , truncated ,info = env.step(action)
            env.render()
            state = next_state
            done = terminated or truncated
        env.close()
        
    def load_network(self , i):
        self.main_network = load_model(f"atari_{i}.keras")
        self.target_network = load_model(f"atari_{i}.keras")
    