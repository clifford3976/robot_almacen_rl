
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

        # Seleccionar acción mediante epsilon-greedy
        action = agent.choose_action(state)

        # Ejecutar acción
        next_state, reward, done = env.step(action)

        # Actualizar la tabla Q
        agent.update(
            state,
            action,
            reward,
            next_state,
            done
        )

        total_reward += reward
        steps += 1

        # Verificar si entregó el paquete
        if done and action == "entregar" and reward > 0:
            success = True

        state = next_state

    # Reducir exploración después del episodio
    agent.decay_epsilon()

    return total_reward, steps, success


def train_q_learning(env, agent, num_episodes=TOTAL_EPISODES):
    """
    Entrena Q-Learning durante varios episodios.

    Devuelve los historiales de:
    - Recompensas
    - Acciones
    - Misiones exitosas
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
    Evalúa una misión sin actualizar la tabla Q.

    Se utiliza la política aprendida, sin exploración.
    """

    state = env.reset()
    total_reward = 0
    steps = 0
    done = False
    success = False

    # Guardar epsilon y los estados aprendidos
    original_epsilon = agent.epsilon
    original_states = set(agent.q_table.keys())

    # Evaluar sin exploración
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
        # Restaurar epsilon original
        agent.epsilon = original_epsilon

        # Eliminar estados creados durante la evaluación
        new_states = (
            set(agent.q_table.keys()) - original_states
        )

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

    No actualiza los valores Q aprendidos.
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

