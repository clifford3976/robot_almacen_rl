
# experiments.py
# Entrenamiento y evaluación de los algoritmos

from config import TOTAL_EPISODES, EVALUATION_EPISODES


def train_episode(env, agent):
    """
    Ejecuta un episodio de entrenamiento.
    El agente aprende y actualiza su tabla Q.
    """
    state = env.reset()
    total_reward = 0
    steps = 0
    done = False
    success = False

    while not done:
        # Seleccionar una acción válida
        action = agent.choose_action(state)

        # Ejecutar acción
        next_state, reward, done = env.step(action)

        # Actualizar tabla Q
        agent.update(state, action, reward, next_state, done)

        total_reward += reward
        steps += 1

        if done and action == "entregar" and reward > 0:
            success = True

        state = next_state

    # Reducir exploración después del episodio
    agent.decay_epsilon()

    return total_reward, steps, success


def train_q_learning(env, agent, num_episodes=TOTAL_EPISODES):
    """
    Entrena Q-Learning durante varios episodios.
    Registra recompensas, pasos y éxitos.
    """
    rewards_history = []
    steps_history = []
    success_history = []

    for episode in range(num_episodes):
        reward, steps, success = train_episode(env, agent)

        rewards_history.append(reward)
        steps_history.append(steps)
        success_history.append(success)

    return rewards_history, steps_history, success_history


def evaluate_episode(env, agent):
    """
    Evalúa una misión sin aprendizaje ni exploración.
    """
    state = env.reset()
    total_reward = 0
    steps = 0
    done = False
    success = False

    original_epsilon = agent.epsilon
    original_states = set(agent.q_table.keys())

    agent.epsilon = 0.0

    try:
        while not done:
            action = agent.choose_action(state)

            next_state, reward, done = env.step(action)

            total_reward += reward
            steps += 1

            if done and action == "entregar" and reward > 0:
                success = True

            state = next_state

    finally:
        # Restaurar exploración
        agent.epsilon = original_epsilon

        # Eliminar estados creados durante la evaluación
        new_states = set(agent.q_table.keys()) - original_states

        for state in new_states:
            del agent.q_table[state]

    return total_reward, steps, success


def evaluate_q_learning(
    env,
    agent,
    num_episodes=EVALUATION_EPISODES
):
    """
    Evalúa el agente durante varios episodios.
    No modifica los valores Q aprendidos.
    """
    rewards_history = []
    steps_history = []
    success_history = []

    for episode in range(num_episodes):
        reward, steps, success = evaluate_episode(env, agent)

        rewards_history.append(reward)
        steps_history.append(steps)
        success_history.append(success)

    return rewards_history, steps_history, success_history
