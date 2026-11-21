
# agents/q_learning.py
# Algoritmo Q-Learning

import numpy as np

from config import (
    ALPHA,
    GAMMA,
    EPSILON_INITIAL,
    EPSILON_MIN,
    EPSILON_DECAY,
    ACTIONS,
)


class QLearningAgent:

    def __init__(self):
        # Tabla Q: se crean los estados cuando se visitan
        self.q_table = {}

        # Parámetros de aprendizaje
        self.alpha = ALPHA
        self.gamma = GAMMA

        # Parámetros de exploración
        self.epsilon = EPSILON_INITIAL
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY

        # Acciones disponibles
        self.actions = ACTIONS

    
    def get_q_values(self, state):
        """
        Obtiene los valores Q de un estado.
        Si es nuevo, los inicializa en cero.
        """
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))

        return self.q_table[state]

    def choose_action(self, state):
        """
        Selecciona una acción mediante epsilon-greedy.
        """
        # Explorar: elegir una acción aleatoria
        if np.random.random() < self.epsilon:
            action_index = np.random.randint(len(self.actions))

        # Explotar: elegir una de las mejores acciones
        else:
            q_values = self.get_q_values(state)

            best_actions = np.flatnonzero(
                q_values == np.max(q_values)
            )

            action_index = np.random.choice(best_actions)

        return self.actions[action_index]

    
    def update(self, state, action, reward, next_state, done):
        """
        Actualiza la tabla Q utilizando Q-Learning.
        """
        # Obtener el índice de la acción ejecutada
        action_index = self.actions.index(action)

        # Valor Q actual
        q_values = self.get_q_values(state)
        current_q = q_values[action_index]

        # Calcular el objetivo de aprendizaje
        if done:
            target = reward
        else:
            next_q_values = self.get_q_values(next_state)
            target = reward + self.gamma * np.max(next_q_values)

        # Actualizar el valor Q
        q_values[action_index] += self.alpha * (
            target - current_q
        )

    
    def decay_epsilon(self):
        """
        Reduce epsilon después de cada episodio,
        respetando el valor mínimo establecido.
        """
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )


class CompactQLearningAgent(QLearningAgent):

    def compact_state(self, state):
        row, col, package, battery, obstacles = state

        battery_level = min(battery // 10, 4)

        return (
            row,
            col,
            package,
            battery_level,
            obstacles
        )

    def choose_action(self, state):
        compact = self.compact_state(state)
        return super().choose_action(compact)

    def update(self, state, action, reward, next_state, done):
        compact = self.compact_state(state)
        compact_next = self.compact_state(next_state)

        return super().update(
            compact,
            action,
            reward,
            compact_next,
            done
        )

