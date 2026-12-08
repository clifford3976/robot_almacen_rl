"""Pruebas técnicas del simulador; no utiliza ni crea resultados oficiales."""
import os
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
import hashlib
import pickle
from unittest.mock import patch
import numpy as np
import pygame
import trained_models as tm
import run_visualization as rv
from validate_trained_models import find_pair, require


def snapshot(agent):
    return {k: v.copy() for k, v in agent.q_table.items()}


def unchanged(agent, before):
    return agent.q_table.keys() == before.keys() and all(np.array_equal(agent.q_table[k], v) for k, v in before.items())


def mission(sim):
    sim.start_pause()
    require(sim.running, 'No inicia la misión')
    for _ in range(1000):
        sim.advance()
        require(not sim.error, sim.error)
        if sim.finished or sim.failed:
            return
    raise ValueError('La misión no termina')


def main():
    pygame.init()
    count = 0
    try:
        pairs = {name: find_pair(name, slug) for name, (slug, _) in tm.AGENTS.items()}
        original = {p: hashlib.sha256(p.read_bytes()).digest() for pair in pairs.values() for p in pair}
        for name, (slug, _) in tm.AGENTS.items():
            paths = pairs[name]
            # Sustitución local al proceso de prueba: el checkpoint 4000
            # representa un entorno sin obstáculos; 4010, uno con obstáculos.
            # No se afirma que sean modelos oficiales de escenarios 1 y 2.
            def technical_loader(env, algorithm, scenario, phase='despues'):
                require(algorithm in pairs, 'Algoritmo incorrecto')
                index = int(scenario == 2 or (scenario == 3 and phase == 'despues'))
                path = pairs[algorithm][index]
                data = pickle.loads(path.read_bytes())
                return tm.restore_agent(env, data, algorithm, 3, (4000, 4010)[index]), path

            print('\n' + name)
            with patch.object(tm, 'load_trained_agent', side_effect=technical_loader), patch.object(rv.Simulator, 'save_results', side_effect=AssertionError('Una demo intentó guardar resultados')):
                sim = rv.Simulator(seed=42, demo=True)
                require(not sim.model_error and sim.model_path == pairs[sim.selected][0], 'Inicialización incorrecta')
                sim.select_session(0, name)
                sim.toggle_dynamic()
                cell = sorted(sim.experimental_layout)[0]
                require(sim.edit_obstacle(cell), 'No permite editar obstáculos')
                require(cell in sim.env.blocked_positions, 'Obstáculo no agregado')
                sim.start_pause()
                updates = sim.agent.real_update_count
                sim.advance()
                require(not sim.error and sim.agent.real_update_count == updates + 1, 'No aprende en exploratorio')
                before = snapshot(sim.agent)
                sim.reset(preserve=True)
                require(unchanged(sim.agent, before), 'Reinicio perdió aprendizaje')
                print('  OK | Exploratorio: edición, aprendizaje y reinicio')
                count += 1
                for scenario in (1, 2):
                    sim.select_session(scenario, name)
                    require(len(sim.env.blocked_positions) == (0 if scenario == 1 else 5), 'Mapa incorrecto')
                    require(not sim.can_edit(), 'Edición no bloqueada')
                    before = snapshot(sim.agent)
                    mission(sim)
                    require(unchanged(sim.agent, before), 'La política controlada cambió')
                    sim.reset(preserve=True)
                    require(unchanged(sim.agent, before), 'Reinicio perdió política')
                    print(f'  OK | Escenario {scenario}: misión y política conservada')
                    count += 1
                sim.select_session(3, name)
                require(sim.phase == 'antes' and sim.episode == 4000 and not sim.env.blocked_positions, 'Fase inicial incorrecta')
                mission(sim)
                sim.advance_or_reset()
                require(not sim.error and sim.phase == 'despues' and sim.episode == 4001, 'Transición incorrecta')
                require(sim.env.blocked_positions == sim.experimental_layout and sim.model_path == paths[1], 'Mapa o modelo adaptado incorrecto')
                before = snapshot(sim.agent)
                if not sim.running:
                    sim.start_pause()
                for _ in range(1000):
                    sim.advance()
                    require(not sim.error, sim.error)
                    if sim.finished or sim.failed:
                        break
                require(sim.finished or sim.failed, 'Misión adaptada no termina')
                require(unchanged(sim.agent, before), 'Política adaptada cambió')
                print('  OK | Adaptación: transición automática 4000 → 4001')
                count += 1
            require(all(hashlib.sha256(p.read_bytes()).digest() == digest for p, digest in original.items()), 'PKL modificado')
        print(f'\nRESUMEN: {count}/12 combinaciones validadas; PKL intactos')
        return 0 if count == 12 else 1
    finally:
        pygame.quit()


if __name__ == '__main__':
    raise SystemExit(main())
