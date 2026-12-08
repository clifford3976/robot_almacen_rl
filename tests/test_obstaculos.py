# Pruebas de obstáculos manuales. Ejecutar: python tests/test_obstaculos.py
import os
import sys
import tempfile
import pickle
from pathlib import Path
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pygame
import dynamic_obstacles as dyn
import run_visualization as rv
from environment import WarehouseEnv
from config import START, PICKUP, DELIVERY, SHELVES, GRID_SIZE, OBSTACLE_BATTERY_MARGIN
from agents.q_learning import QLearningAgent
from experiments import train_q_learning
OK, BAD = [], []
def check(name, condition):
    (OK if condition else BAD).append(name)
    print(' OK   ' if condition else ' FALLA', name)

def toggle_button(sim):
    """Botón 'Editar obstáculos' de la barra de controles (se busca por nombre, no por posición)."""
    controls = sim.controls()
    assert len(controls) == 7, f"La barra de controles cambió ({len(controls)} botones); actualiza toggle_button()"
    dropdown, scenario_button, play, reset, toggle, slower, faster = controls
    return toggle

def safe_cell(env):
    return next(c for c in dyn.find_candidates(env) if c not in env.blocked_positions and c != env.position and dyn.analyze_mission(env, START, 0, set(env.blocked_positions)|{c})[0])

print('1) Seguridad y persistencia')
env = WarehouseEnv(); mgr = dyn.ObstacleManager(env); mgr.start_episode(1)
check('Ruta base: 33 acciones', dyn.analyze_mission(env, START, 0, ()) == (True, 33))
for cell in [START, PICKUP, DELIVERY, next(iter(SHELVES)), (-1,0), (GRID_SIZE,0), (7,2), (8,2), (0,3)]:
    check(f'Rechazar {cell} sin modificar mapa', not mgr.add(cell)[0] and not mgr.active)
c = safe_cell(env)
check('Proteger desplazamiento', not mgr.add(c, reserved={c})[0])
env.position = c
check('Proteger posición actual', not mgr.add(c)[0])
env.reset(); env.battery = 1
check('Rechazar batería insuficiente', not mgr.add(c)[0])
env.reset()
check('Agregar celda segura', mgr.add(c, 0)[0] and c in mgr.active)
check('Rechazar duplicado', not mgr.add(c)[0])
check('Registrar modificación', mgr.changes[-1]['cell'] == list(c) and mgr.changes[-1]['episode'] == 1 and mgr.changes[-1]['step'] == 0)
for e in range(2, 102):
    env.reset(); mgr.start_episode(e)
    for s in range(100): mgr.before_action(s)
check('Persistencia durante 100 episodios sin eventos automáticos', mgr.active == (c,) and mgr.appeared == 1 and mgr.removed == 0)
check('Retirada manual', mgr.remove(c)[0] and not mgr.active and mgr.removed == 1)
check('Retirada inexistente rechazada', not mgr.remove(c)[0])
# Buscar un conjunto seguro sin imponer un máximo artificial.
for cell in dyn.find_candidates(env): mgr.add(cell)
check('Más de cinco obstáculos simultáneos', len(mgr.active) > 5)
check('Configuración final segura', dyn.analyze_mission(env, START, 0, mgr.active)[0])
print('2) Navegación con obstáculos persistentes')
rng = np.random.default_rng(0); problems = []
layout = mgr.active
for e in range(102, 402):
    env.reset(); mgr.start_episode(e)
    while not env.done:
        valid = env.get_valid_actions()
        if not valid: problems.append((e,'sin acciones')); break
        env.step(valid[int(rng.integers(len(valid)))])
        if env.position in env.blocked_positions or mgr.active != layout: problems.append((e,'mapa o colisión')); break
check('300 episodios: sin colisiones, trampas ni cambios automáticos', not problems)
check('Sin rescates automáticos', mgr.rescued == 0)
print('3) Regresión estática e interfaz')
with tempfile.TemporaryDirectory() as tmp:
    rv.RESULTS = Path(tmp)
    np.random.seed(7); ref_env = WarehouseEnv()
    ref = train_q_learning(ref_env, QLearningAgent(ref_env), 300)[0]
    np.random.seed(7); sim = rv.Simulator()
    for _ in range(31000):
        if len(sim.rewards) >= 300 or sim.error: break
        sim.advance_or_reset()
    check('300 recompensas estáticas idénticas', list(sim.rewards) == list(ref))
    check('Sin obstáculos automáticos', not sim.obstacles.active and sim.obstacles.appeared == 0)
    def snapshot():
        return pickle.dumps((sim.agent.q_table, getattr(sim.agent,'model',None),sim.agent.epsilon,sim.episode,sim.step_count,sim.rewards,sim.steps,sim.successes,sim.agent.real_update_count))
    for name in rv.ALGORITHMS:
        sim.select_algorithm(name); sim.reset()
        check(f'{name}: edición inicialmente apagada', not sim.editing_obstacles)
        sim.advance(); sim.progress = 1.0
        cell = next(c for c in dyn.find_candidates(sim.env) if c != sim.env.position and dyn.analyze_mission(sim.env,START,0,(c,))[0] and dyn.analyze_mission(sim.env,sim.env.position,sim.env.has_package,(c,))[0])
        before = snapshot(); agent = sim.agent; sim.running = True
        sim.handle_click(toggle_button(sim).center)
        size, _, gx, gy, _ = sim.vis._geometry()
        xy = (gx+cell[1]*size+size//2, gy+cell[0]*size+size//2)
        sim.handle_click(xy)
        check(f'{name}: clic agrega sin reiniciar aprendizaje', cell in sim.obstacles.active and sim.agent is agent and snapshot()==before and sim.running)
        sim.toggle_dynamic()
        check(f'{name}: cerrar edición conserva obstáculos', cell in sim.obstacles.active and not sim.editing_obstacles)
        sim.running = False; sim.toggle_dynamic(); sim.handle_click(xy)
        check(f'{name}: clic retira en pausa sin alterar aprendizaje', not sim.obstacles.active and snapshot()==before and not sim.running)
        sim.handle_click(xy); sim.toggle_dynamic()
        for _ in range(350):
            if sim.error: break
            sim.advance_or_reset()
        check(f'{name}: entrenamiento continúa con obstáculos', not sim.error and cell in sim.obstacles.active and len(sim.rewards)>0)
        check(f'{name}: historial registra episodios ON', any(r['modo']=='ON' for r in sim.obstacle_history))
        sim.save_results()
        check(f'{name}: guarda historial y configuración', (rv.RESULTS/(rv.SLUGS[name]+'.pkl')).exists())
    sim.select_algorithm('Q-Learning'); manager = sim.obstacles; active = manager.active
    sim.select_algorithm('Dyna-Q'); check('Sesiones independientes', sim.obstacles is not manager)
    sim.select_algorithm('Q-Learning'); check('Sesión recuperada', sim.obstacles is manager and manager.active==active)
    for size in [(1000,680),(1200,760),(1600,900)]:
        sim.vis.screen = pygame.display.set_mode(size,pygame.RESIZABLE)
        try:
            sim.draw(); sim.open_report('Q-Learning'); sim.draw_report(); sim.page='simulation'
            check(f'Dibujo y reporte {size}', True)
        except Exception as exc:
            print(exc); check(f'Dibujo y reporte {size}', False)
pygame.quit()
print(f'\nRESUMEN: {len(OK)} correctas, {len(BAD)} con fallo')
for name in BAD: print(' FALLO:',name)
sys.exit(1 if BAD else 0)