"""Carga de aprendizaje oficial, sin modificar los resultados originales."""
from pathlib import Path
import pickle
import numpy as np
from agents.q_learning import QLearningAgent
from agents.dyna_q import DynaQAgent
from agents.prioritized_sweeping import PrioritizedSweepingAgent

ROOT = Path(__file__).resolve().parent / 'resultados_dinamicos'
SEEDS = (42, 123, 456, 789, 2026)
DEMO_SEED = 42
AGENTS = {
    'Q-Learning': ('q_learning', QLearningAgent),
    'Dyna-Q': ('dyna_q', DynaQAgent),
    'Prioritized Sweeping': ('prioritized_sweeping', PrioritizedSweepingAgent),
}


def official_run(root=ROOT):
    """Selecciona la ejecución oficial completa más reciente."""
    root = Path(root)
    for run in sorted(root.glob('ejecucion_*'), reverse=True):
        marker = run / 'COMPLETADO.txt'
        if not marker.is_file():
            continue
        if marker.read_text(encoding='utf-8').strip() != '45 entrenamientos validados; 900000 episodios':
            continue
        required = []
        for seed in SEEDS:
            for slug, _ in AGENTS.values():
                for scenario in (1, 2, 3):
                    folder = run / f'semilla_{seed}' / slug / f'escenario_{scenario}'
                    required.extend(folder / name for name in (
                        f'{slug}.pkl', f'{slug}_historial.csv', 'comparacion_algoritmos.csv'))
        if all(p.is_file() and p.stat().st_size > 0 for p in required):
            return run
    raise FileNotFoundError('No hay entrenamientos definitivos completos. Ejecuta primero los experimentos oficiales.')


def model_path(algorithm, scenario, phase='despues', root=ROOT):
    if algorithm not in AGENTS or scenario not in (1, 2, 3):
        raise ValueError('Algoritmo o escenario incorrecto')
    if phase != 'despues':
        raise ValueError('Fase incorrecta')
    slug, _ = AGENTS[algorithm]
    return official_run(root) / f'semilla_{DEMO_SEED}' / slug / f'escenario_{scenario}' / f'{slug}.pkl'


def restore_agent(env, data, algorithm, scenario, episodes, seed=DEMO_SEED):
    """Reconstruye un agente en memoria a partir de datos ya leídos."""
    expected = dict(version_experimento=2, algoritmo=algorithm, escenario=scenario, semilla=seed,
                    episodios_entrenamiento=episodes)
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f'Metadato incorrecto: {key}')
    _, cls = AGENTS[algorithm]
    agent = cls(env)
    for key in ('alpha', 'gamma', 'epsilon_min', 'epsilon_decay'):
        setattr(agent, key, float(data[key]))
    agent.epsilon = float(data['epsilon_final'])
    agent.q_table = {}
    for key, values in data['q_table'].items():
        arr = np.array(values, dtype=float, copy=True)
        if arr.shape != (len(agent.actions),) or not np.isfinite(arr).all():
            raise ValueError('Tabla Q incorrecta')
        agent.q_table[key] = arr
    if hasattr(agent, 'model'):
        from copy import deepcopy
        agent.model = deepcopy(data['model'])
        agent.planning_steps = int(data['planning_steps'])
    if isinstance(agent, DynaQAgent):
        agent.experience_keys = list(agent.model)
    if isinstance(agent, PrioritizedSweepingAgent):
        agent.theta = float(data['theta'])
        for key, outcomes in agent.model.items():
            for (_, _, next_state, done), count in outcomes.items():
                if not done:
                    agent.predecessors[agent.compact_state(next_state)].add(key)
    return agent


def load_trained_agent(env, algorithm, scenario, phase='despues', root=ROOT):
    """Carga exclusivamente PKL propios y confiables de una ejecución oficial."""
    path = model_path(algorithm, scenario, phase, root)
    with path.open('rb') as file:
        data = pickle.load(file)
    agent = restore_agent(env, data, algorithm, scenario, 20000)
    return agent, path

def load_demo_agent(env, algorithm, scenario, root=ROOT):
    """Carga únicamente la política necesaria para el simulador."""
    path = model_path(algorithm, scenario, root=root)

    with path.open('rb') as file:
        data = pickle.load(file)

    expected = {
        'version_experimento': 2,
        'algoritmo': algorithm,
        'escenario': scenario,
        'semilla': DEMO_SEED,
        'episodios_entrenamiento': 20000
    }

    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f'Metadato incorrecto: {key}')

    _, cls = AGENTS[algorithm]
    agent = cls(env)

    for key in ('alpha', 'gamma', 'epsilon_min', 'epsilon_decay'):
        setattr(agent, key, float(data[key]))

    agent.q_table = data['q_table']
    agent.epsilon = 0.0

    return agent, path

if __name__ == '__main__':
    try:
        print('Resultados oficiales:', official_run())
    except FileNotFoundError as exc:
        print(exc)
