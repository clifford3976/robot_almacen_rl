"""Prueba de persistencia aislada; no modifica resultados oficiales."""
from pathlib import Path
from tempfile import TemporaryDirectory
import pickle
import numpy as np
from environment import WarehouseEnv
from run_experiments import train, SLUGS
from trained_models import restore_agent, official_run


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, slug in SLUGS.items():
            dest = root / slug
            train(name, 3, 42, 20, dest)
            with (dest / f'{slug}.pkl').open('rb') as f:
                data = pickle.load(f)
            agent = restore_agent(WarehouseEnv(dynamic=True, seed=42), data, name, 3, 20)
            assert data['q_table'] and agent.q_table.keys() == data['q_table'].keys()
            for key, values in data['q_table'].items():
                np.testing.assert_array_equal(agent.q_table[key], values)
            for key in ('alpha', 'gamma', 'epsilon_min', 'epsilon_decay'):
                assert getattr(agent, key) == data[key]
            assert agent.epsilon == data['epsilon_final']
            if 'model' in data:
                assert agent.model == data['model'] and agent.model is not data['model']
                assert agent.planning_steps == data['planning_steps']
            if hasattr(agent, 'experience_keys'):
                assert set(agent.experience_keys) == set(agent.model)
            if hasattr(agent, 'predecessors'):
                expected = {}
                for key, outcomes in agent.model.items():
                    for (_, _, next_state, done) in outcomes:
                        if not done:
                            expected.setdefault(agent.compact_state(next_state), set()).add(key)
                assert dict(agent.predecessors) == expected
                assert agent.theta == data['theta']
            try:
                restore_agent(WarehouseEnv(), data, name, 3, 20000)
            except ValueError:
                pass
            else:
                raise AssertionError('Se aceptaron episodios incorrectos')
            print(f'OK {name}: tabla Q, parametros y modelo recuperados')
        incomplete = root / 'ejecucion_incompleta'
        incomplete.mkdir()
        (incomplete / 'COMPLETADO.txt').write_text('45 entrenamientos validados; 900000 episodios', encoding='utf-8')
        try:
            official_run(root)
        except FileNotFoundError:
            print('OK: ejecucion incompleta rechazada')
        else:
            raise AssertionError('Se acepto una ejecucion incompleta')
    print('OK: 3/3 algoritmos; guardado y recuperacion')

if __name__ == '__main__':
    main()
