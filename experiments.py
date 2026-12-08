"""Entrenamiento independiente de la interfaz gráfica."""
import argparse
import csv
import os
import pickle
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter
from statistics import mean
import numpy as np
from config import TOTAL_EPISODES
from environment import WarehouseEnv
from pathfinding import optimal_mission
from agents.q_learning import QLearningAgent
from agents.dyna_q import DynaQAgent
from agents.prioritized_sweeping import PrioritizedSweepingAgent

SEEDS = (42, 123, 456, 789, 2026)
ALGORITHMS = {'Q-Learning': QLearningAgent, 'Dyna-Q': DynaQAgent, 'Prioritized Sweeping': PrioritizedSweepingAgent}
SLUGS = {'Q-Learning': 'q_learning', 'Dyna-Q': 'dyna_q', 'Prioritized Sweeping': 'prioritized_sweeping'}
FIXED = {(2, 7), (3, 2), (4, 5), (5, 3), (5, 9)}

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def train(name, scenario, seed, episodes, dest):
    random.seed(seed); np.random.seed(seed)
    env = WarehouseEnv(dynamic=scenario == 3, seed=seed)
    if scenario == 2:
        env.blocked_positions.update(FIXED)
    agent = ALGORITHMS[name](env)
    manager = env.dynamic_manager
    reference = optimal_mission(env, from_start=True) if scenario != 3 else None
    optimum = reference['total_actions'] if reference else None
    if scenario != 3 and optimum != (33 if scenario == 1 else 43):
        raise RuntimeError('Referencia estática incorrecta')
    rows = []; started = perf_counter()
    for episode in range(1, episodes+1):
        state = env.reset(); done = False; reward_sum = steps = 0
        changes_before = manager.effective_changes if manager else 0
        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            agent.real_update_count += 1
            state = next_state; reward_sum += reward; steps += 1
        success = int(action == 'entregar' and reward == 99)
        agent.decay_epsilon()
        gap = 100*(steps-optimum)/optimum if success and optimum else None
        rows.append(dict(algoritmo=name, escenario=scenario, semilla=seed, episodio=episode,
            recompensa=reward_sum, pasos=steps, exito=success, bateria=env.battery, epsilon=agent.epsilon,
            modo='dinamico' if manager else 'ON' if scenario == 2 else 'OFF',
            max_obstaculos=manager.episode_max if manager else len(env.blocked_positions),
            suma_obstaculos_pasos=manager.episode_obstacle_step_sum if manager else steps*len(env.blocked_positions),
            cambios_efectivos=manager.effective_changes-changes_before if manager else 0,
            acciones_optimas=optimum, brecha_optimalidad_pct=gap,
            estado_optimalidad='comparable' if gap is not None else 'no_aplica' if manager else 'fallido'))
    elapsed = perf_counter()-started
    successes = [r['exito'] for r in rows]; gaps = [r['brecha_optimalidad_pct'] for r in rows if r['brecha_optimalidad_pct'] is not None]
    summary = dict(algoritmo=name, escenario=scenario, semilla=seed, episodios=episodes,
        entregas_exitosas=sum(successes), episodios_fallidos=episodes-sum(successes),
        primera_entrega=next((i for i,x in enumerate(successes,1) if x),None), tasa_exito_pct=100*mean(successes),
        pasos_promedio=mean(r['pasos'] for r in rows), recompensa_promedio=mean(r['recompensa'] for r in rows),
        tiempo_calculo_s=elapsed, brecha_promedio_optimalidad_pct=mean(gaps) if gaps else None,
        episodios_comparables=len(gaps), epsilon_final=agent.epsilon, estados_aprendidos=len(agent.q_table),
        cambios_efectivos=sum(r['cambios_efectivos'] for r in rows) if manager else None,
        obstaculos_activos_promedio=sum(r['suma_obstaculos_pasos'] for r in rows)/sum(r['pasos'] for r in rows) if manager else None,
        tasa_exito_ultimos_1000_pct=100*mean(successes[-1000:]) if manager and episodes>=1000 else None)
    for k in range(6):
        group=[r['exito'] for r in rows if r['max_obstaculos']==k] if manager else []
        summary[f'episodios_max_{k}']=len(group) if manager else None
        summary[f'tasa_exito_max_{k}_pct']=100*mean(group) if group else None
    data=dict(summary, version_experimento=2, episodios_entrenamiento=episodes, q_table=agent.q_table,
        alpha=agent.alpha,gamma=agent.gamma,epsilon_min=agent.epsilon_min,epsilon_decay=agent.epsilon_decay,
        planning_steps=getattr(agent,'planning_steps',None),theta=getattr(agent,'theta',None),
        rewards_train=[r['recompensa'] for r in rows],steps_train=[r['pasos'] for r in rows],successes_train=successes,
        battery_train=[r['bateria'] for r in rows],epsilon_train=[r['epsilon'] for r in rows],tiempo_entrenamiento=elapsed,
        exploration_count=agent.exploration_count,exploitation_count=agent.exploitation_count,real_update_count=agent.real_update_count,
        planning_update_count=agent.q_update_count-agent.real_update_count,obstaculos_finales=tuple(sorted(env.blocked_positions)))
    if hasattr(agent,'model'): data['model']=agent.model
    if manager: data['eventos_dinamicos']=manager.changes
    dest.mkdir(parents=True,exist_ok=False); slug=SLUGS[name]
    write_csv(dest/f'{slug}_historial.csv',rows); write_csv(dest/'comparacion_algoritmos.csv',[summary])
    tmp=dest/f'{slug}.pkl.tmp'
    with tmp.open('wb') as f: pickle.dump(data,f)
    tmp.replace(dest/f'{slug}.pkl')
    with (dest/f'{slug}_historial.csv').open(encoding='utf-8-sig') as f: saved=list(csv.DictReader(f))
    if len(saved)!=episodes or any(int(r['episodio'])!=i or int(r['semilla'])!=seed or not 0<=int(r['max_obstaculos'])<=5 for i,r in enumerate(saved,1)):
        raise RuntimeError('Historial inválido')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__); modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--definitivo',action='store_true'); modes.add_argument('--prueba',action='store_true')
    a=p.parse_args()
    if a.definitivo and os.environ.get('PYTHONHASHSEED')!='42': p.error('Fija PYTHONHASHSEED=42')
    episodes=TOTAL_EPISODES if a.definitivo else 100; seeds=SEEDS if a.definitivo else (42,)
    if a.definitivo and episodes!=20000: p.error('Se requieren 20000 episodios')
    root=Path(__file__).resolve().parent/('resultados_dinamicos' if a.definitivo else 'resultados_dinamicos_prueba')/datetime.now().strftime('ejecucion_%Y%m%d_%H%M%S_%f')
    total=len(seeds)*9; completed=0; started=perf_counter()
    for seed in seeds:
        for scenario in (1,2,3):
            for name in ALGORITHMS:
                print(f'[{completed+1}/{total}] {name} | escenario {scenario} | semilla {seed}',flush=True)
                train(name,scenario,seed,episodes,root/f'semilla_{seed}'/SLUGS[name]/f'escenario_{scenario}')
                completed+=1; print(f'VALIDADO {completed}/{total}',flush=True)
    if a.definitivo: (root/'COMPLETADO.txt').write_text('45 entrenamientos validados; 900000 episodios\n',encoding='utf-8')
    print(f'RESUMEN: {completed}/{total}; {completed*episodes} episodios; {perf_counter()-started:.2f} s\n{root}',flush=True)

if __name__=='__main__': main()
