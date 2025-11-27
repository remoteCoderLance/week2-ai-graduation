import gym
from gym import spaces
import numpy as np
import random
from collections import deque
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

class TrafficOptimizationEnv(gym.Env):
    def __init__(self, city_zones=5):
        super(TrafficOptimizationEnv, self).__init__()
        
        self.city_zones = city_zones
        self.current_zone = 0
        
        # Action space: [traffic_light_adjustment, route_optimization, public_transit_boost]
        self.action_space = spaces.Box(
            low=np.array([-1, 0, 0]), 
            high=np.array([1, 1, 1]), 
            dtype=np.float32
        )
        
        # Observation space: [traffic_density, pollution_level, public_transit_usage, emergency_vehicles]
        self.observation_space = spaces.Box(
            low=0, high=1000, shape=(4,), dtype=np.float32
        )
        
        self.state = None
        self.pollution_base_level = 30
        self.episode_length = 0
        self.max_episode_length = 200
        
        # Zone characteristics
        self.zone_types = ['residential', 'commercial', 'industrial', 'mixed', 'central']
        self.zone_traffic = [300, 800, 400, 600, 900]  # Base traffic per zone
        self.zone_pollution_sensitivity = [0.8, 1.2, 2.0, 1.5, 1.8]  # Pollution multiplier
        
    def reset(self):
        self.current_zone = 0
        self.episode_length = 0
        
        # Initial state: [traffic, pollution, transit_usage, emergency]
        self.state = np.array([
            self.zone_traffic[self.current_zone],
            self.pollution_base_level * self.zone_pollution_sensitivity[self.current_zone],
            0.3,  # 30% public transit usage
            0     # No emergency vehicles
        ])
        
        return self.state
    
    def step(self, action):
        traffic_adj, route_opt, transit_boost = action
        
        # Update traffic based on action
        current_traffic = self.state[0]
        new_traffic = current_traffic * (1 + traffic_adj * 0.2)
        new_traffic = max(100, min(1000, new_traffic))  # Clamp values
        
        # Calculate pollution impact
        pollution_reduction = route_opt * 0.3 + transit_boost * 0.4
        current_pollution = self.state[1]
        traffic_pollution_impact = new_traffic / 500  # Normalize
        new_pollution = current_pollution * (1 + traffic_pollution_impact - pollution_reduction)
        new_pollution = max(10, new_pollution)
        
        # Update public transit usage
        new_transit_usage = min(0.8, self.state[2] + transit_boost * 0.2)
        
        # Random events
        emergency_vehicles = random.choices([0, 1], weights=[0.9, 0.1])[0]
        
        # Calculate reward components
        pollution_penalty = -new_pollution * 0.1
        traffic_efficiency = (1000 - new_traffic) / 1000 * 2
        transit_bonus = new_transit_usage * 1.5
        emergency_penalty = -emergency_vehicles * 2
        
        reward = pollution_penalty + traffic_efficiency + transit_bonus + emergency_penalty
        
        # Update state
        self.state = np.array([
            new_traffic,
            new_pollution,
            new_transit_usage,
            emergency_vehicles
        ])
        
        # Move to next zone
        self.current_zone = (self.current_zone + 1) % self.city_zones
        self.episode_length += 1
        
        done = self.episode_length >= self.max_episode_length
        
        # Additional info
        info = {
            'zone': self.zone_types[self.current_zone],
            'traffic_change_percent': traffic_adj * 100,
            'pollution_reduction': pollution_reduction * 100
        }
        
        return self.state, reward, done, info
    
    def render(self, mode='human'):
        print(f"Zone: {self.zone_types[self.current_zone]}")
        print(f"Traffic: {self.state[0]:.0f} vehicles")
        print(f"Pollution: {self.state[1]:.1f} μg/m³")
        print(f"Transit Usage: {self.state[2]*100:.1f}%")
        print(f"Emergency: {'Yes' if self.state[3] else 'No'}")
        print("-" * 40)

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95  # discount rate
        self.epsilon = 1.0  # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = self._build_model()
        
    def _build_model(self):
        """Build neural network for DQN"""
        model = Sequential()
        model.add(Dense(24, input_dim=self.state_size, activation='relu'))
        model.add(Dense(24, activation='relu'))
        model.add(Dense(self.action_size, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(learning_rate=self.learning_rate))
        return model
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return np.random.uniform(-1, 1, self.action_size)
        act_values = self.model.predict(state.reshape(1, -1), verbose=0)
        return act_values[0]
    
    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        
        minibatch = random.sample(self.memory, batch_size)
        
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                target = reward + self.gamma * np.amax(self.model.predict(next_state.reshape(1, -1), verbose=0)[0])
            
            target_f = self.model.predict(state.reshape(1, -1), verbose=0)
            target_f[0] = action  # This is simplified for continuous action space
            
            self.model.fit(state.reshape(1, -1), target_f, epochs=1, verbose=0)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

def train_rl_agent(env, episodes=1000):
    """Train RL agent for traffic optimization"""
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.shape[0]
    
    agent = DQNAgent(state_size, action_size)
    scores = []
    
    print("Training RL Agent for Traffic Optimization...")
    
    for e in range(episodes):
        state = env.reset()
        total_reward = 0
        
        for time in range(200):
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        agent.replay()
        scores.append(total_reward)
        
        if e % 100 == 0:
            avg_score = np.mean(scores[-100:])
            print(f"Episode: {e}/{episodes}, Score: {total_reward:.2f}, Avg: {avg_score:.2f}, Epsilon: {agent.epsilon:.2f}")
    
    # Save trained model
    agent.model.save('models/traffic_rl_agent.h5')
    
    return {
        'final_avg_score': np.mean(scores[-100:]),
        'best_score': max(scores),
        'episodes_trained': episodes,
        'model_saved': True
    }

if __name__ == "__main__":
    # Test the environment
    env = TrafficOptimizationEnv()
    print("Testing Traffic Optimization Environment:")
    
    state = env.reset()
    for step in range(5):
        action = env.action_space.sample()
        state, reward, done, info = env.step(action)
        env.render()
        print(f"Reward: {reward:.2f}")
        print(f"Info: {info}")
        print()
        
        if done:
            break