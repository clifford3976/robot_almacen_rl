"""Entrenamiento interactivo desde cero. Ejecutar: python run_visualization.py."""
# Evitar el reescalado borroso de Windows en pantallas HiDPI.
import sys
if sys.platform == "win32":
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass
import pygame
import csv
import pickle
import numpy as np
from pathlib import Path
from time import perf_counter
from config import INITIAL_BATTERY, TOTAL_EPISODES
from dynamic_obstacles import ObstacleManager
from environment import WarehouseEnv
from pathfinding import optimal_mission, optimality_gap
from visualization import WarehouseRenderer
from agents.q_learning import QLearningAgent
from agents.dyna_q import DynaQAgent
from agents.prioritized_sweeping import PrioritizedSweepingAgent

ALGORITHMS = {
    "Q-Learning": QLearningAgent,
    "Dyna-Q": DynaQAgent,
    "Prioritized Sweeping": PrioritizedSweepingAgent,
}
MOVE = {"arriba": (-1, 0), "abajo": (1, 0),
        "izquierda": (0, -1), "derecha": (0, 1)}
SCENARIOS = ("Exploratorio", "1 · Sin obstáculos", "2 · Obstáculos fijos", "3 · Adaptación")
FPS = 60
SPEEDS = (1, 2, 5, 10, 25, 50, 100, 500,1000, 5000)
BASE_DURATION = 0.38
FADE_SECONDS = 0.35  # aparición y retirada gradual de obstáculos
RESULTS = Path(__file__).resolve().parent / "resultados"
SLUGS = {"Q-Learning": "q_learning", "Dyna-Q": "dyna_q",
         "Prioritized Sweeping": "prioritized_sweeping"}


def stabilization(rewards, steps, successes):
    # Ventanas móviles de 100; 500 verificaciones consecutivas.
    if len(rewards) < 699:
        return None
    r, p, e = [np.convolve(x, np.ones(100)/100, mode="valid")
               for x in (rewards, steps, successes)]
    streak = 0
    for i in range(100, len(r)):
        ok = (e[i] >= 0.95 - 1e-12 and
              abs(r[i]-r[i-100]) <= .05 * max(abs(r[i-100]), 1) and
              abs(p[i]-p[i-100]) <= .05 * max(abs(p[i-100]), 1))
        streak = streak + 1 if ok else 0
        if streak == 500:
            return i + 100  # episodio de confirmación
    return None


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def summarize_optimality(history):
    """Indicadores sobre misiones exitosas con referencia comparable."""
    gaps = [row["brecha_optimalidad_pct"] for row in history
            if row["estado_optimalidad"] == "comparable"
            and row["brecha_optimalidad_pct"] is not None]
    n = len(gaps)
    optimal = sum(gap == 0 for gap in gaps)
    return {
        "episodios_comparables": n,
        "episodios_optimos": optimal,
        "porcentaje_optimalidad_pct": 100 * optimal / n if n else None,
        "brecha_promedio_optimalidad_pct": sum(gaps) / n if n else None,
    }


class Simulator:
    def __init__(self):
        global RESULTS
        self.sessions = {}
        self.summaries = {}
        self.saved_summaries = {}
        self.table_scroll = 0
        self.saved_source = RESULTS / "comparacion_algoritmos.csv"
        if self.saved_source.exists():
            try:
                with self.saved_source.open(encoding="utf-8-sig", newline="") as f:
                    self.saved_summaries = {r["algoritmo"]: r for r in csv.DictReader(f)
                                            if int(r["episodios"]) == TOTAL_EPISODES and "episodios_off" in r}
            except (OSError, ValueError, KeyError) as exc:
                print("No se pudieron leer resultados anteriores:", exc)
        self.page = "simulation"
        self.report_fonts = {}
        self.report_cache = None
        self.report_scroll = 0
        self.report_buttons = []
        self.histories = {}
        if (RESULTS / "comparacion_algoritmos.csv").exists():
            from datetime import datetime
            RESULTS = RESULTS / datetime.now().strftime("ejecucion_%Y%m%d_%H%M%S_%f")
        self.names = list(ALGORITHMS)
        self.selected = self.names[0]
        self.vis = WarehouseRenderer(size=(1200, 760))
        self.font = pygame.font.SysFont("segoeui,arial", 16, bold=True)
        self.small = pygame.font.SysFont("segoeui,arial", 13)
        self.dropdown = False
        self.scenario_dropdown = False
        self.scenario = 0
        self.experimental_layout = {(2, 7), (3, 2), (4, 5), (5, 3), (5, 9)}
        self.layout_locked = False
        self.scenario_results = {}
        self.confirm_reset = False
        self.speed_index = 0
        self.credit = 0.0
        self.editing_obstacles = False
        self.reset()

    def reset(self):
        self.credit = 0.0
        self.editing_obstacles = False
        self.obstacle_message = ""
        self.env = WarehouseEnv()
        self.agent = ALGORITHMS[self.selected](self.env)
        self.obstacles = ObstacleManager(self.env)
        self.obstacle_events = []
        self.obstacle_history = []
        self.optimal_cache = {}
        self.optimality_history = []
        self.obstacle_fx = {"born": {}, "ghosts": {}}
        self.episode = 1
        self.compute_time = 0.0
        self.batteries = []
        self.epsilons = []
        self.rewards = []
        self.steps = []
        self.successes = []
        self.running = False
        self.error = ""
        self.complete = False
        self.started = False
        self.begin_episode()

    def begin_episode(self):
        self.env.reset()
        self.obstacles.start_episode(self.episode)
        if self.scenario == 2 or (self.scenario == 3 and self.episode >= 4001):
            for cell in sorted(self.experimental_layout - self.env.blocked_positions):
                accepted, message, _ = self.obstacles.toggle(cell, 0)
                if not accepted:
                    self.error = message
                    self.running = False
                    break
        self.obstacle_fx["born"].clear()
        self.obstacle_fx["ghosts"].clear()
        self.step_count = 0
        self.obstacle_steps = 0
        self.episode_layouts = set()
        self.reward_total = 0.0
        self.finished = False
        self.failed = False
        self.heading = (0, 1)
        self.start_pos = tuple(self.env.position)
        self.target_pos = self.start_pos
        self.progress = 1.0
        self.elapsed = 0.0
        self.package_taken = False
        self.trajectory = []
        self.status = "Buscando paquete" if self.running else "Listo para iniciar"

    def episode_optimality(self):
        """Referencia independiente del agente, solo para mapas constantes."""
        result = dict(acciones_optimas=None, brecha_optimalidad_pct=None,
                      estado_optimalidad="mapa_variable")
        if len(self.episode_layouts) != 1:
            return result
        layout = next(iter(self.episode_layouts))
        if layout not in self.optimal_cache:
            reference = WarehouseEnv()
            reference.blocked_positions = set(layout)
            route = optimal_mission(reference, from_start=True)
            self.optimal_cache[layout] = (route["total_actions"]
                                         if route is not None and route["feasible"] else None)
        optimum = self.optimal_cache[layout]
        result["acciones_optimas"] = optimum
        if not self.finished:
            result["estado_optimalidad"] = "mision_fallida"
        elif optimum is None:
            result["estado_optimalidad"] = "sin_referencia_factible"
        elif self.step_count < optimum:
            result["estado_optimalidad"] = "inconsistencia"
        else:
            result["brecha_optimalidad_pct"] = optimality_gap(self.step_count, optimum)
            result["estado_optimalidad"] = "comparable"
        return result

    def start_pause(self):
        if self.complete or self.error:
            return
        if not self.running:
            if self.scenario in (2, 3):
                if not self.experimental_layout:
                    self.obstacle_message = "Configura obstáculos en el escenario 2 antes de iniciar."
                    return
                self.layout_locked = True
            self.started = True
            if self.scenario:
                self.editing_obstacles = False
        self.running = not self.running
        self.credit = 0.0
        if not self.running:
            self.status = "En pausa"
        elif self.finished or self.failed:
            self.status = "Entrega completada" if self.finished else "Misión fallida"
        else:
            self.status = "Transportando paquete" if self.env.has_package else "Buscando paquete"

    def advance(self):
        try:
            # Obstáculos dinámicos: se aplican antes de decidir y no cuentan
            # como tiempo de cálculo del algoritmo.
            events = self.obstacles.before_action(self.step_count)
            if events:
                self.note_obstacle_events(events)
            started = perf_counter()
            state = self.env.get_state()
            action = self.agent.choose_action(state)
            old_pos = tuple(self.env.position)
            outcome = self.env.step(action)
            reward, done = outcome[1], bool(outcome[2])
            next_state = self.env.get_state()
            self.agent.update(state, action, reward, next_state, done)
            self.agent.real_update_count += 1
            self.compute_time += perf_counter() - started
            self.step_count += 1
            self.obstacle_steps += int(bool(state[4]))
            self.episode_layouts.add(tuple(state[4]))
            self.reward_total += float(reward)
            self.start_pos = old_pos
            self.target_pos = tuple(self.env.position)
            if old_pos != self.target_pos:
                self.trajectory.append((old_pos, self.target_pos, bool(state[2])))
            self.progress = 0.0
            self.elapsed = 0.0
            if action in MOVE:
                self.heading = MOVE[action]
            if self.env.has_package or (action == "entregar" and done and reward > 0):
                self.package_taken = True
            if done:
                self.finished = action == "entregar" and reward > 0
                self.failed = not self.finished
                self.rewards.append(self.reward_total)
                self.steps.append(self.step_count)
                self.successes.append(int(self.finished))
                self.obstacle_events.append(int(self.obstacle_steps > 0))
                self.obstacle_history.append(dict(
                    pasos_con_obstaculos=self.obstacle_steps,
                    modo="OFF" if not self.obstacle_steps else "ON" if self.obstacle_steps == self.step_count else "mixto",
                    configuraciones=sorted(self.episode_layouts)))
                self.optimality_history.append(self.episode_optimality())
                self.batteries.append(self.env.battery)
                self.epsilons.append(self.agent.epsilon)
                self.agent.decay_epsilon()
                self.status = "Entrega completada" if self.finished else "Misión fallida"
                self.complete = self.episode >= TOTAL_EPISODES
                if self.complete:
                    self.save_results()
                    self.status = "Entrenamiento completado"
                    self.open_report(self.selected)
            else:
                self.status = "Transportando paquete" if self.env.has_package else "Buscando paquete"
        except Exception as exc:
            self.running = False
            self.error = str(exc)
            self.status = "Error de entrenamiento"
            import traceback
            traceback.print_exc()

    def save_results(self):
        n = len(self.rewards)
        successful = [p for p, ok in zip(self.steps, self.successes) if ok]
        summary = {
            "algoritmo": self.selected,
            "episodios": n,
            "entregas_exitosas": sum(self.successes),
            "episodios_fallidos": n - sum(self.successes),
            "tasa_exito_pct": 100 * sum(self.successes) / n,
            "primera_entrega": next((i for i, ok in enumerate(self.successes, 1) if ok), None),
            "estabilizacion": stabilization(self.rewards, self.steps, self.successes),
            "pasos_promedio": float(np.mean(self.steps)),
            "pasos_min_exitosos": min(successful) if successful else None,
            "pasos_max": max(self.steps),
            "recompensa_promedio": float(np.mean(self.rewards)),
            "recompensa_max": max(self.rewards),
            "recompensa_desv_std": float(np.std(self.rewards)),
            "bateria_promedio": float(np.mean(self.batteries)),
            "estados_aprendidos": len(self.agent.q_table),
            "experiencias": len(self.agent.model) if hasattr(self.agent, "model") else None,
            "epsilon_final": self.agent.epsilon,
            "tiempo_calculo_s": self.compute_time,
        }
        summary.update(self.obstacles.summary(self.successes, self.obstacle_events))
        summary.update(summarize_optimality(self.optimality_history))
        for mode in ("OFF", "ON", "mixto"):
            indices = [i for i, row in enumerate(self.obstacle_history) if row["modo"] == mode]
            suffix = mode.lower()
            summary[f"episodios_{suffix}"] = len(indices)
            summary[f"primera_entrega_{suffix}"] = next((i+1 for i in indices if self.successes[i]), None)
            summary[f"tasa_exito_{suffix}_pct"] = 100 * sum(self.successes[i] for i in indices) / len(indices) if indices else None
        if self.scenario == 3:
            for label, lo, hi in (("antes", 0, 4000), ("despues", 4000, n)):
                values = self.successes[lo:hi]
                summary[f"tasa_exito_{label}_pct"] = 100 * sum(values) / len(values) if values else None
                summary[f"brecha_promedio_{label}_pct"] = summarize_optimality(self.optimality_history[lo:hi])["brecha_promedio_optimalidad_pct"]
            summary["primera_entrega_despues"] = next((i for i, ok in enumerate(self.successes[4000:], 1) if ok), None)
        history = [dict(algoritmo=self.selected, episodio=i, recompensa=r,
                        pasos=p, exito=e, bateria=b, epsilon=eps, obstaculos=o,
                         **self.obstacle_history[i-1], **self.optimality_history[i-1])
                   for i, (r,p,e,b,eps,o) in enumerate(zip(self.rewards, self.steps,
                       self.successes, self.batteries, self.epsilons, self.obstacle_events), 1)]
        destination = RESULTS if self.scenario == 0 else RESULTS / f"escenario_{self.scenario}"
        summaries, histories = (self.summaries, self.histories) if self.scenario == 0 else self.scenario_results.setdefault(self.scenario, ({}, {}))
        summary["escenario"] = self.scenario
        destination.mkdir(parents=True, exist_ok=True)
        slug = SLUGS[self.selected]
        data = dict(summary, episodios_entrenamiento=n, rewards_train=self.rewards,
                    steps_train=self.steps, successes_train=self.successes,
                    battery_train=self.batteries, epsilon_train=self.epsilons,
                    q_table=self.agent.q_table, tiempo_entrenamiento=self.compute_time,
                    alpha=self.agent.alpha, gamma=self.agent.gamma,
                    epsilon_min=self.agent.epsilon_min, epsilon_decay=self.agent.epsilon_decay,
                    planning_steps=getattr(self.agent, "planning_steps", None),
                    theta=getattr(self.agent, "theta", None),
                    semilla=None, exploration_count=self.agent.exploration_count,
                    exploitation_count=self.agent.exploitation_count,
                    real_update_count=self.agent.real_update_count,
                    planning_update_count=max(0, self.agent.q_update_count - self.agent.real_update_count),
                    obstaculos_config=self.obstacles.config(),
                    obstaculos_por_episodio=list(self.obstacle_events),
                     historial_obstaculos=list(self.obstacle_history),
                     historial_optimalidad=list(self.optimality_history))
        if hasattr(self.agent, "model"):
            data["model"] = self.agent.model
        with (destination / (slug + ".pkl.tmp")).open("wb") as f:
            pickle.dump(data, f)
        (destination / (slug + ".pkl.tmp")).replace(destination / (slug + ".pkl"))
        write_csv(destination / (slug + "_historial.csv"), history)
        summaries[self.selected] = summary
        histories[self.selected] = history
        write_csv(destination / "comparacion_algoritmos.csv", list(summaries.values()))
        write_csv(destination / "historial_entrenamiento.csv", [row for rows in histories.values() for row in rows])
        print("\nResultados guardados:", self.selected)
        for key, value in summary.items():
            print(f"{key}: {value}")

    def update(self, dt):
        if not self.running:
            return
        speed = SPEEDS[self.speed_index]
        if speed <= 5:
            self.credit = 0.0
            if self.progress < 1.0:
                self.progress = min(1.0, self.progress + dt * speed / BASE_DURATION)
                return
            self.advance_or_reset()
            return

        # Procesar acciones reales por lotes, con presupuesto por fotograma.
        self.credit = min(2000.0 if speed >= 500 else 200.0, self.credit + dt * speed / BASE_DURATION)
        deadline = perf_counter() + (0.030 if speed >= 1000 else 0.016 if speed >= 500 else 0.008)
        self.progress = 1.0
        while self.credit >= 1.0 and self.running and perf_counter() < deadline:
            self.advance_or_reset()
            self.progress = 1.0
            self.credit -= 1.0

    def advance_or_reset(self):
        if self.complete:
            self.running = False
            self.status = "Entrenamiento completado"
        elif self.finished or self.failed:
            self.episode += 1
            self.begin_episode()
        else:
            self.advance()

    def select_algorithm(self, name):
        self.select_session(self.scenario, name)

    def select_session(self, scenario, name):
        if (scenario, name) == (self.scenario, self.selected):
            return
        fields = ("env", "agent", "episode", "rewards", "steps", "successes",
                  "compute_time", "batteries", "epsilons",
                  "error", "complete", "step_count", "reward_total", "finished",
                  "failed", "heading", "start_pos", "target_pos", "progress",
                  "elapsed", "package_taken", "trajectory", "status",
                  "obstacles", "obstacle_events", "obstacle_fx", "editing_obstacles",
                  "obstacle_steps", "episode_layouts", "obstacle_history",
                  "optimal_cache", "optimality_history", "started")
        self.sessions[(self.scenario, self.selected)] = {key: getattr(self, key) for key in fields}
        self.scenario = scenario
        self.selected = name
        self.obstacle_message = ""
        self.credit = 0.0
        if (scenario, name) in self.sessions:
            for key, value in self.sessions.pop((scenario, name)).items():
                setattr(self, key, value)
            self.running = False
            if not self.can_edit():
                self.editing_obstacles = False
            self.status = "En pausa" if not self.complete else "Entrenamiento completado"
        else:
            self.reset()

    def request_reset(self):
        self.running = False
        self.confirm_reset = True
        self.status = "¿Reiniciar? S / N"

    def note_obstacle_events(self, events):
        """Registra la hora de cada evento para animar su aparición o retirada."""
        now = perf_counter()
        born, ghosts = self.obstacle_fx["born"], self.obstacle_fx["ghosts"]
        for kind, cell in events:
            if kind == "add":
                born[cell] = now
                ghosts.pop(cell, None)
            else:
                born.pop(cell, None)
                ghosts[cell] = now

    def current_obstacle_fx(self):
        """Opacidad (0-255) de los obstáculos que aparecen o se retiran."""
        born, ghosts = self.obstacle_fx["born"], self.obstacle_fx["ghosts"]
        if not born and not ghosts:
            return None
        now = perf_counter()
        fx = {}
        for cell, t in list(born.items()):
            fraction = (now - t) / FADE_SECONDS
            if fraction >= 1.0:
                del born[cell]
            else:
                fx[cell] = int(255 * max(0.0, fraction))
        for cell, t in list(ghosts.items()):
            fraction = (now - t) / FADE_SECONDS
            if fraction >= 1.0:
                del ghosts[cell]
            else:
                fx[cell] = int(255 * (1.0 - fraction))
        return fx

    def can_edit(self):
        return not self.complete and self.scenario == 0

    def toggle_dynamic(self):
        """Activa la edición, no cambia los obstáculos existentes."""
        if not self.can_edit():
            self.obstacle_message = "Edición bloqueada en este escenario. "
            return
        self.editing_obstacles = not self.editing_obstacles
        self.obstacle_message = ("Pulsa una celda para agregar o retirar."
                                 if self.editing_obstacles else "Edición desactivada.")

    def edit_obstacle(self, cell):
        if not self.editing_obstacles or not self.can_edit():
            return False
        reserved = {self.start_pos, self.target_pos} if self.progress < 1.0 else {self.target_pos}
        # No modificar un episodio ya contabilizado: esperar al siguiente.
        if self.finished or self.failed:
            self.obstacle_message = "Espera al inicio del siguiente episodio."
            return False
        accepted, message, events = self.obstacles.toggle(
            cell, self.step_count, reserved=reserved, mission_active=True)
        self.obstacle_message = message
        if accepted:
            if self.scenario == 2:
                self.experimental_layout = set(self.env.blocked_positions)
                # Las sesiones fijas aún no iniciadas se recrean con el mapa común.
                for key in list(self.sessions):
                    if key[0] == 2:
                        del self.sessions[key]
            self.note_obstacle_events(events)
        return accepted

    def upper_height(self):
        return self.vis.screen.get_height()

    def metrics(self):
        return [
            ("Episodios", "episodios", 0),
            ("Primera entrega exitosa (episodio)", "primera_entrega", 0),
            ("Tasa de éxito (%)", "tasa_exito_pct", 2),
            ("Pasos promedio", "pasos_promedio", 2),
            ("Mínimo de pasos exitosos", "pasos_min_exitosos", 0),
            ("Recompensa promedio", "recompensa_promedio", 2),
            ("Tiempo de cálculo (s)", "tiempo_calculo_s", 2),
            ("Optimalidad (%)", "porcentaje_optimalidad_pct", 2),
            ("Brecha promedio (%)", "brecha_promedio_optimalidad_pct", 2),
        ]

    def report_rows(self):
        return self.summaries if self.summaries else self.saved_summaries

    def open_report(self, name=None):
        self.running = False
        self.dropdown = False
        self.scenario_dropdown = False
        self.credit = 0
        self.page = "report"
        self.report_name = "compare"
        self.report_scroll = 0
        self.report_cache = None
        self.report_scenario = self.scenario

    def report_value(self, row, key, decimals):
        value = row.get(key)
        if value is None or value == "":
            return "—"
        try:
            return f"{float(value):,.{decimals}f}"
        except (ValueError, TypeError):
            return str(value)

    def draw_report(self):
        screen = self.vis.screen
        pw, ph = screen.get_size()
        scale = min(pw / 1000, ph / 680)
        w, h = pw / scale, ph / scale
        def px(v): return round(v * scale)
        def rect(x, y, width, height):
            return pygame.Rect(px(x), px(y), px(width), px(height))
        bg = (14, 22, 37)
        panel = (27, 40, 59)
        muted = (175, 192, 214)
        white = (245, 248, 252)
        screen.fill(bg)
        def put(label, x, y, size=16, color=white, bold=False, center=False):
            key = (max(1, px(size)), bold)
            if key not in self.report_fonts:
                self.report_fonts[key] = pygame.font.SysFont("segoeui,arial", key[0], bold=bold)
            image = self.report_fonts[key].render(str(label), True, color)
            screen.blit(image, image.get_rect(midtop=(px(x), px(y))) if center else (px(x), px(y)))
        self.report_buttons = []
        def button(label, x, y, width, action, active=False):
            r = rect(x, y, width, 34)
            pygame.draw.rect(screen, (15,118,110) if active else (37,53,78), r, border_radius=px(7))
            put(label, x+width/2, y+7, 14, center=True)
            self.report_buttons.append((r, action))
        rows = self.report_rows()
        scenario = getattr(self, "report_scenario", 0)
        put("REPORTE DE RESULTADOS", 28, 20, 27, bold=True)
        put("Comparación de algoritmos de aprendizaje por refuerzo", 30, 58, 15, muted)
        button("Volver al almacén", w-188, 24, 160, "back")
        labels = ("Sesión exploratoria", "1 · Sin obstáculos", "2 · Obstáculos fijos", "3 · Adaptación")
        for i, label in enumerate(labels):
            button(label, 28+i*(w-56)/4, 96, (w-56)/4-8, f"scenario:{i}", scenario==i)
        # No inferir escenarios controlados a partir de conteos ON/OFF.
        visible = rows if scenario == 0 else self.scenario_results.get(scenario, ({}, {}))[0]
        put((f"{len(rows)}/3 algoritmos con resultados · " + ("Sesión actual" if self.summaries else "Resultados guardados")) if scenario == 0 else f"{len(visible)}/3 algoritmos con resultados", 30, 145, 15, muted)
        x, y, cw = 28, 180, w-56
        labelw = cw*.38
        colw = (cw-labelw)/3
        metrics = self.metrics()
        if scenario == 3:
            metrics += [("Éxito antes del cambio (%)", "tasa_exito_antes_pct", 2),
                        ("Éxito después del cambio (%)", "tasa_exito_despues_pct", 2),
                        ("Primera entrega tras el cambio", "primera_entrega_despues", 0),
                        ("Brecha antes del cambio (%)", "brecha_promedio_antes_pct", 2),
                        ("Brecha después del cambio (%)", "brecha_promedio_despues_pct", 2)]
        rh = min(37, (h - y - 46 - 48) / len(metrics))
        pygame.draw.rect(screen, panel, rect(x,y,cw,46+rh*len(metrics)), border_radius=px(10))
        put("INDICADOR", x+15, y+13, 15, muted, True)
        for i,name in enumerate(self.names):
            put(name, x+labelw+(i+.5)*colw, y+13, 15, ((96,165,250),(74,222,128),(192,132,252))[i], True, True)
        for j,(label,key,dec) in enumerate(metrics):
            yy = y+46+j*rh
            if j%2==0:
                pygame.draw.rect(screen,(22,33,50),rect(x+1,yy,cw-2,rh))
            put(label,x+15,yy+(rh-19)/2,15,muted)
            for i,name in enumerate(self.names):
                put(self.report_value(visible.get(name,{}),key,dec),x+labelw+(i+.5)*colw,yy+(rh-21)/2,17,white,True,True)
        if scenario == 0:
            put("Las sesiones exploratorias no garantizan condiciones idénticas entre algoritmos.", 30, h-38, 14, muted)
        pygame.display.flip()

    def controls(self):
        """Controles en el pie de ventana, fuera del tablero y del panel."""
        w, h = self.vis.screen.get_size()
        widths = (205, 190, 90, 90, 150, 40, 80)
        gap = 10
        total = sum(widths) + gap * (len(widths) - 1)
        x = max(10, (w - total) // 2)
        y = h - 60
        rects = []
        for width in widths:
            rects.append(pygame.Rect(x, y, width, 38))
            x += width + gap
        return tuple(rects)

    def handle_click(self, pos):
        if self.page == "report":
            for rect, action in self.report_buttons:
                if rect.collidepoint(pos):
                    if action == "back": self.page = "simulation"
                    elif action.startswith("scenario:"):
                        self.report_scenario = int(action.split(":")[1])
                    else: self.open_report(action)
                    return
            return
        if self.report_button().collidepoint(pos):
            self.open_report(self.selected)
            return
        if self.confirm_reset:
            return
        dropdown, scenario_button, play, reset, toggle, slower, faster = self.controls()
        if self.scenario_dropdown:
            self.scenario_dropdown = False
            for i, name in enumerate(SCENARIOS):
                item = pygame.Rect(scenario_button.x, scenario_button.top - (len(SCENARIOS) - i) * 34, scenario_button.w, 34)
                if item.collidepoint(pos):
                    self.select_session(i, self.selected)
                    return
            return
        if self.dropdown:
            for i, name in enumerate(self.names):
                item = pygame.Rect(dropdown.x, dropdown.top - (len(self.names) - i) * 34, dropdown.w, 34)
                if item.collidepoint(pos):
                    self.dropdown = False
                    self.select_algorithm(name)
                    return
            self.dropdown = False
        if dropdown.collidepoint(pos):
            self.dropdown = True
        elif scenario_button.collidepoint(pos):
            self.scenario_dropdown = True
        elif play.collidepoint(pos):
            self.start_pause()
        elif reset.collidepoint(pos):
            self.request_reset()
        elif toggle.collidepoint(pos):
            self.toggle_dynamic()
        elif slower.collidepoint(pos):
            self.speed_index = max(0, self.speed_index - 1)
            self.credit = 0.0
        elif faster.collidepoint(pos):
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
            self.credit = 0.0
        elif self.editing_obstacles:
            cell, gsize, gx, gy, _ = self.vis._geometry()
            if pygame.Rect(gx, gy, gsize, gsize).collidepoint(pos):
                self.edit_obstacle(((pos[1] - gy) // cell, (pos[0] - gx) // cell))

    def report_button(self):
        return pygame.Rect(self.vis.screen.get_width()-155, 18, 135, 36)

    def draw_controls(self):
        surf = self.vis.screen
        dropdown, scenario_button, play, reset, toggle, slower, faster = self.controls()
        dynamic_on = self.editing_obstacles
        items = [
            (dropdown, self.selected + "  v", (37, 53, 78)),
            (scenario_button, SCENARIOS[self.scenario] + "  v", (37, 53, 78)),
            (play, "Pausar" if self.running else "Iniciar", (13, 116, 98)),
            (reset, "Reiniciar", (53, 65, 86)),
            (toggle, "Editando" if dynamic_on else "Editar obstáculos", (30, 90, 140) if dynamic_on else (53, 65, 86)),
            (slower, "−", (53, 65, 86)),
            (faster, f"+  {SPEEDS[self.speed_index]}x", (53, 65, 86)),
        ]
        for rect, label, color in items:
            pygame.draw.rect(surf, color, rect, border_radius=7)
            pygame.draw.rect(surf, (88, 111, 142), rect, 1, border_radius=7)
            text = self.font.render(label, True, (245, 248, 252))
            surf.blit(text, text.get_rect(center=rect.center))
        items_rect = self.report_button()
        pygame.draw.rect(surf, (37,53,78), items_rect, border_radius=7)
        label = self.font.render("Ver reporte", True, (245,248,252))
        surf.blit(label,label.get_rect(center=items_rect.center))
        if self.dropdown:
            for i, name in enumerate(self.names):
                rect = pygame.Rect(dropdown.x, dropdown.top - (len(self.names) - i) * 34, dropdown.w, 34)
                pygame.draw.rect(surf, (37, 53, 78), rect)
                pygame.draw.rect(surf, (88, 111, 142), rect, 1)
                label = self.font.render(name, True, (245, 248, 252))
                surf.blit(label, (rect.x + 10, rect.y + 7))
        if self.scenario_dropdown:
            for i, name in enumerate(SCENARIOS):
                rect = pygame.Rect(scenario_button.x, scenario_button.top - (len(SCENARIOS) - i) * 34, scenario_button.w, 34)
                pygame.draw.rect(surf, (15,118,110) if i == self.scenario else (37,53,78), rect)
                pygame.draw.rect(surf, (88,111,142), rect, 1)
                label = self.small.render(name, True, (245,248,252))
                surf.blit(label, (rect.x+10, rect.y+8))
        if self.error:
            # Mostrar la causa completa en la terminal; en pantalla, un aviso breve.
            label = self.small.render("Revisa el error en la terminal", True, (255, 145, 145))
            surf.blit(label, (max(12, surf.get_width() - 515), surf.get_height() - 80))
        pygame.display.flip()  # Única actualización de pantalla por fotograma

    def draw(self):
        t = self.progress
        # Suavizado visual sin cambiar las posiciones discretas del entorno.
        t = t * t * (3 - 2 * t)
        pos = (self.start_pos[0] + (self.target_pos[0] - self.start_pos[0]) * t,
               self.start_pos[1] + (self.target_pos[1] - self.start_pos[1]) * t)
        battery = self.env.battery
        info = {
            "algorithm": self.selected,
            "trajectory": self.trajectory,
            "epsilon": self.agent.epsilon,
            "exploration": self.agent.exploration_count,
            "exploitation": self.agent.exploitation_count,
            "q_states": len(self.agent.q_table),
            "real_updates": self.agent.real_update_count,
            "planning_updates": max(0, self.agent.q_update_count - self.agent.real_update_count) if hasattr(self.agent, "model") else None,
            "model_size": len(self.agent.model) if hasattr(self.agent, "model") else None,
            "queue_size": len(self.agent.pending) if hasattr(self.agent, "pending") else None,
            "max_priority": self.agent.max_pending_priority() if hasattr(self.agent, "max_pending_priority") else None,
            "episode": self.episode,
            "step": self.step_count,
            "reward": self.reward_total,
            "battery": battery,
            "battery_max": INITIAL_BATTERY,
            "status": self.status,
            "status_kind": "success" if self.finished else "fail" if self.failed else None,
            "obstacles": self.obstacles.info(),
            "editing_obstacles": self.editing_obstacles,
            "obstacle_message": self.obstacle_message,
        }
        self.vis.draw(robot_pos=pos, heading=self.heading,
                      has_package=bool(self.env.has_package),
                      blocked=self.env.blocked_positions,
                      info=info, package_taken=self.package_taken, present=False,
                      obstacle_fx=self.current_obstacle_fx())
        self.draw_controls()

    def run(self):
        active = True
        while active:
            dt = min(self.vis.tick(FPS) / 1000.0, 0.1)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    active = False
                elif event.type == pygame.MOUSEWHEEL:
                    if self.page == "report":
                        self.report_scroll = max(0,self.report_scroll-event.y*65)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    if self.page == "report":
                        if event.key == pygame.K_ESCAPE: self.page = "simulation"
                        elif event.key == pygame.K_HOME: self.report_scroll = 0
                        elif event.key == pygame.K_END: self.report_scroll = 100000
                    elif self.confirm_reset:
                        if event.key == pygame.K_s:
                            self.confirm_reset = False
                            if self.scenario == 0:
                                self.summaries.pop(self.selected, None)
                            self.reset()
                        elif event.key in (pygame.K_n, pygame.K_ESCAPE):
                            self.confirm_reset = False
                            self.status = "En pausa"
                    elif event.key == pygame.K_SPACE:
                        self.start_pause()
                    elif event.key == pygame.K_r:
                        self.request_reset()
                    elif event.key == pygame.K_o:
                        self.toggle_dynamic()
                    elif event.key == pygame.K_ESCAPE:
                        self.dropdown = False
                        self.scenario_dropdown = False
                        self.editing_obstacles = False
                elif event.type == pygame.VIDEORESIZE:
                    # Evitar tamaños donde el panel o los controles se solapen.
                    width = max(1000, event.w)
                    height = max(680, event.h)
                    self.vis.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
            if not active:
                break
            if self.page == "simulation":
                self.update(dt)
            if self.page == "report":
                self.draw_report()
            else:
                self.draw()
        pygame.quit()


if __name__ == "__main__":
    Simulator().run()