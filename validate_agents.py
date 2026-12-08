"""Pruebas funcionales breves de los tres agentes en entorno dinámico."""
import numpy as np
from environment import WarehouseEnv
from agents.q_learning import QLearningAgent
from agents.dyna_q import DynaQAgent
from agents.prioritized_sweeping import PrioritizedSweepingAgent


def validate(cls):
    np.random.seed(42)
    env = WarehouseEnv(dynamic=True, seed=42)
    agent = cls(env)
    state = env.reset()
    action = env.get_valid_actions(state)[0]
    # Dos resultados sintéticos terminales para verificar el modelo probabilístico.
    for reward in (1, 1, 3):
        agent.update(state, action, reward, state, True)
    if hasattr(agent, 'model'):
        outcomes = agent.model[(agent.compact_state(state), action)]
        assert sorted(outcomes.values()) == [1, 2]
    agent = cls(env)
    steps = 0
    for _ in range(20):
        state = env.reset()
        done = False
        while not done:
            action = agent.choose_action(state)
            assert action in env.get_valid_actions(state)
            nxt, reward, done = env.step(action)
            agent.update(state, action, reward, nxt, done)
            agent.real_update_count += 1
            steps += 1
            state = nxt
            assert env.done or steps < 10000
        agent.decay_epsilon()
    assert agent.q_table and all(np.isfinite(q).all() for q in agent.q_table.values())
    assert agent.real_update_count == steps
    assert agent.q_update_count >= steps
    if hasattr(agent, 'model'):
        assert sum(sum(v.values()) for v in agent.model.values()) == steps
        assert agent.q_update_count > steps
    if hasattr(agent, 'predecessors'):
        for key, outcomes in agent.model.items():
            for (_, _, nxt, done) in outcomes:
                if not done:
                    assert key in agent.predecessors[agent.compact_state(nxt)]
    assert env.dynamic_manager.effective_changes > 0
    print(f'OK {cls.__name__}: 20 episodios, {steps} acciones, {agent.q_update_count} actualizaciones Q')


if __name__ == '__main__':
    for cls in (QLearningAgent, DynaQAgent, PrioritizedSweepingAgent):
        validate(cls)
    print('OK: 3/3 algoritmos')
