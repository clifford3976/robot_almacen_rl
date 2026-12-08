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
import random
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
SCENARIOS = ("", "1 · Sin obstáculos", "2 · Obstáculos fijos", "3 · Entorno dinámico")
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
    def __init__(self, seed=None, demo=False):
        global RESULTS
        self.demo = True
        self.phase = "antes"
        self.model_path = None
        self.model_error = ""
        self.seed = seed
        self.sessions = {}
        self.summaries = {}
        self.saved_summaries = {}
        self.table_scroll = 0
        self.saved_source = RESULTS / "comparacion_algoritmos.csv"
        if not self.demo and self.saved_source.exists():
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
        if not self.demo and (RESULTS / "comparacion_algoritmos.csv").exists():
            from datetime import datetime
            RESULTS = RESULTS / datetime.now().strftime("ejecucion_%Y%m%d_%H%M%S_%f")
        self.names = list(ALGORITHMS)
        self.selected = self.names[0]
        self.vis = WarehouseRenderer(size=(1200, 760))
        self.font = pygame.font.SysFont("segoeui,arial", 16, bold=True)
        self.small = pygame.font.SysFont("segoeui,arial", 13)
        self.dropdown = False
        self.scenario_dropdown = False
        self.scenario = 1
        self.experimental_layout = {(2, 7), (3, 2), (4, 5), (5, 3), (5, 9)}
        self.layout_locked = False
        self.scenario_results = {}
        self.confirm_reset = False
        self.speed_index = 0
        self.credit = 0.0
        self.editing_obstacles = False
        self.reset()

    def reset(self, preserve=False):
        self.credit = 0.0
        self.editing_obstacles = False
        self.obstacle_message = ""
        self.model_path = None
        self.model_error = ""
        seed = self.seed if self.seed is not None else 42
        random.seed(seed)
        np.random.seed(seed)
        self.env = WarehouseEnv(dynamic=self.scenario == 3, seed=seed)
        if self.scenario == 2:
            self.env.blocked_positions.update(self.experimental_layout)
        self.agent = ALGORITHMS[self.selected](self.env)
        try:
            from trained_models import load_demo_agent
            self.agent, self.model_path = load_demo_agent(
                 self.env, self.selected, self.scenario
)
            self.agent.epsilon = 0.0
        except Exception as exc:
            self.model_error = str(exc)
            print("Modelo no disponible:", exc)
        self.obstacles = self.env.dynamic_manager or ObstacleManager(self.env)
        self.obstacle_fx = {"born": {}, "ghosts": {}}
        self.episode = 1
        self.compute_time = 0.0
        self.rewards, self.steps, self.successes = [], [], []
        self.running = self.complete = self.started = False
        self.error = ""
        self.begin_episode()
        if self.model_error:
            self.status = "Sin modelo oficial"

    def begin_episode(self):
        self.env.reset()
        self.obstacle_fx = {"born": {}, "ghosts": {}}
        self.step_count = 0
        self.reward_total = 0.0
        self.finished = self.failed = False
        self.heading = (0, 1)
        self.start_pos = self.target_pos = tuple(self.env.position)
        self.progress = 1.0
        self.elapsed = 0.0
        self.package_taken = False
        self.trajectory = []
        self.status = "Listo para iniciar"


    def start_pause(self):
        if not self.model_path:
            self.status = "Sin modelo oficial"
            return
        if self.error:
            return
        if self.finished or self.failed:
            self.episode += 1
            self.begin_episode()
        self.running = not self.running
        self.credit = 0.0
        self.status = ("Transportando paquete" if self.env.has_package else "Buscando paquete") if self.running else "En pausa"

    def advance(self):
        try:
            state = self.env.get_state()
            valid = self.env.get_valid_actions(state)
            indices = [self.agent.actions.index(a) for a in valid]
            values = self.agent.q_table.get(self.agent.compact_state(state), np.zeros(len(self.agent.actions)))
            best = max(values[i] for i in indices)
            action = self.agent.actions[np.random.choice([i for i in indices if values[i] == best])]
            old_pos = tuple(self.env.position)
            before = set(self.env.blocked_positions)
            _, reward, done = self.env.step(action)
            after = set(self.env.blocked_positions)
            events = [("add", c) for c in sorted(after-before)] + [("remove", c) for c in sorted(before-after)]
            self.note_obstacle_events(events)
            if events:
                self.obstacle_message = f"Agregados: {len(after-before)} · Retirados: {len(before-after)}"
            self.step_count += 1
            self.reward_total += float(reward)
            self.start_pos, self.target_pos = old_pos, tuple(self.env.position)
            if old_pos != self.target_pos:
                self.trajectory.append((old_pos, self.target_pos, bool(state[2])))
            self.progress = self.elapsed = 0.0
            if action in MOVE:
                self.heading = MOVE[action]
            self.finished = bool(done and action == "entregar" and reward == 99)
            self.failed = bool(done and not self.finished)
            self.package_taken = self.package_taken or bool(self.env.has_package) or self.finished
            if done:
                self.rewards.append(self.reward_total)
                self.steps.append(self.step_count)
                self.successes.append(int(self.finished))
                self.status = "Entrega completada" if self.finished else "Misión fallida"
                self.running = False
                self.progress = 1.0
            else:
                self.status = "Transportando paquete" if self.env.has_package else "Buscando paquete"
        except Exception as exc:
            self.running = False
            self.error = str(exc)
            self.status = "Error de misión"
            import traceback
            traceback.print_exc()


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
        if self.running and not (self.finished or self.failed):
            self.advance()

    def select_algorithm(self, name):
        self.select_session(self.scenario, name)

    def select_session(self, scenario, name):
        if (scenario, name) != (self.scenario, self.selected):
            self.scenario, self.selected = scenario, name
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




    def upper_height(self):
        return self.vis.screen.get_height()

    def metrics(self):
        return [
            ("Primera entrega exitosa (episodio)", "primera_entrega", 1),
            ("Tasa de éxito (%)", "tasa_exito_pct", 2),
            ("Pasos promedio", "pasos_promedio", 2),
            ("Recompensa promedio", "recompensa_promedio", 2),
            ("Tiempo de entrenamiento (s)", "tiempo_calculo_s", 2),
            ("Brecha de optimalidad (%)", "brecha_promedio_optimalidad_pct", 2),
        ]

    def report_rows(self):
        from trained_models import official_run, SEEDS
        run = official_run()
        result = {}
        for scenario in (1, 2, 3):
            result[scenario] = {}
            for name, slug in SLUGS.items():
                records = []
                for seed in SEEDS:
                    path = run / f"semilla_{seed}" / slug / f"escenario_{scenario}" / "comparacion_algoritmos.csv"
                    with path.open(encoding="utf-8-sig", newline="") as f:
                        matches = [r for r in csv.DictReader(f) if r.get("algoritmo") == name]
                    if len(matches) != 1:
                        raise ValueError(f"Resumen incorrecto: {path}")
                    r = matches[0]
                    if (int(r["semilla"]), int(r["escenario"]), int(r["episodios"])) != (seed, scenario, 20000):
                        raise ValueError(f"Metadatos incorrectos: {path}")
                    records.append(r)
                result[scenario][name] = records
        return result

    def open_report(self, name=None):
        self.running = False
        self.dropdown = False
        self.scenario_dropdown = False
        self.credit = 0
        self.page = "report"
        self.report_name = "compare"
        self.report_scroll = 0
        self.report_scenario = self.scenario if self.scenario in (1, 2, 3) else 1
        self.report_error = ""
        try:
            self.report_cache = self.report_rows()
        except FileNotFoundError:
            self.report_cache = {}
            self.report_error = "Entrenamientos definitivos pendientes o incompletos."
        except (OSError, ValueError, KeyError) as exc:
            self.report_cache = {}
            self.report_error = "Resultados oficiales inválidos. Revisar terminal."
            print(self.report_error, exc)

    def report_value(self, rows, key, decimals):
        values = []
        for row in rows:
            raw = row.get(key)
            if raw is None or raw == "":
                continue
            try:
                value = float(raw)
            except (ValueError, TypeError):
                return "Inválido"
            if not np.isfinite(value):
                return "Inválido"
            values.append(value)
        n = len(values)
        if not n:
            return "—"
        mean = f"{np.mean(values):,.{decimals}f}"
        sd = f"{np.std(values, ddof=1):,.{decimals}f}" if n > 1 else "—"
        return f"{mean} ± {sd}" + (f" ({n}/5)" if n < 5 else "")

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
        scenario = getattr(self, "report_scenario", 1)
        put("REPORTE DE RESULTADOS EXPERIMENTALES", 28, 20, 25, bold=True)
        put("20 000 episodios por entrenamiento · 5 repeticiones por algoritmo y escenario", 30, 58, 15, muted)
        button("Volver al almacén", w-188, 24, 160, "back")
        for i, label in enumerate(SCENARIOS[1:], 1):
            button(label, 28+(i-1)*(w-56)/3, (96), (w-56)/3-8, f"scenario:{i}", scenario==i)
        visible = (self.report_cache or {}).get(scenario, {})
        put(self.report_error or "Resultados oficiales · 5 semillas por algoritmo", 30, 145, 15, muted)
        x, y, cw = 28, 180, w-56
        labelw = cw*.36
        colw = (cw-labelw)/3
        metrics = self.metrics()
        if scenario == 3:
            metrics = [m for m in metrics if m[1] != "brecha_promedio_optimalidad_pct"]
            metrics += [("Cambios efectivos", "cambios_efectivos", 1),
                        ("Obstáculos activos promedio", "obstaculos_activos_promedio", 2),
                        ("Éxito últimos 1 000 episodios (%)", "tasa_exito_ultimos_1000_pct", 2)]
            metrics += [(f"Éxito con máximo {k} obstáculos (%)", f"tasa_exito_max_{k}_pct", 2) for k in range(6)]
        rh = min(37, (h - y - 46 - 24) / len(metrics))
        pygame.draw.rect(screen, panel, rect(x,y,cw,46+rh*len(metrics)), border_radius=px(10))
        put("INDICADOR", x+15, y+13, 15, muted, True)
        for i,name in enumerate(self.names):
            put(name, x+labelw+(i+.5)*colw, y+13, 14, ((96,165,250),(74,222,128),(192,132,252))[i], True, True)
        for j,(label,key,dec) in enumerate(metrics):
            yy = y+46+j*rh
            if j%2==0:
                pygame.draw.rect(screen,(22,33,50),rect(x+1,yy,cw-2,rh))
            put(label,x+15,yy+(rh-16)/2,min(14, int(rh-3)),muted)
            for i,name in enumerate(self.names):
                put(self.report_value(visible.get(name,[]),key,dec),x+labelw+(i+.5)*colw,yy+(rh-16)/2,min(14, int(rh-3)),white,True,True)
        pygame.display.flip()

    def controls(self):
        """Controles en el pie de ventana, fuera del tablero y del panel."""
        w, h = self.vis.screen.get_size()
        _, gsize, gx, gy, _ = self.vis._geometry()
        available = gsize + 24
        gap = 5
        weights = (205, 210, 90, 90, 40, 80)
        widths = [max(1, int((available - gap * 5) * v / sum(weights))) for v in weights]
        total = sum(widths) + gap * 5
        x = gx + (gsize - total) // 2
        y = min(h - 42, gy + gsize + 18)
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
        dropdown, scenario_button, play, reset, slower, faster = self.controls()
        if self.scenario_dropdown:
            self.scenario_dropdown = False
            choices = self.scenario_choices()
            for i, (scenario, phase, name) in enumerate(choices):
                item = pygame.Rect(scenario_button.x, scenario_button.top - (len(choices) - i) * 34, scenario_button.w, 34)
                if item.collidepoint(pos):
                    if self.demo:
                        self.scenario, self.phase = scenario, phase
                        self.reset()
                    else:
                        self.select_session(scenario, self.selected)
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
        elif slower.collidepoint(pos):
            self.speed_index = max(0, self.speed_index - 1)
            self.credit = 0.0
        elif faster.collidepoint(pos):
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
            self.credit = 0.0

    def report_button(self):
        return pygame.Rect(self.vis.screen.get_width()-155, 18, 135, 36)

    def scenario_choices(self):
        return [(i, "antes", name) for i, name in enumerate(SCENARIOS) if i]

    def draw_controls(self):
        surf = self.vis.screen
        dropdown, scenario_button, play, reset, slower, faster = self.controls()
        dynamic_on = self.editing_obstacles
        items = [
            (dropdown, self.selected + "  v", (37, 53, 78)),
            (scenario_button, (next(name for sc, phase, name in self.scenario_choices() if sc == self.scenario)) + "  v", (37, 53, 78)),
            (play, "Pausar" if self.running else "Iniciar", (53, 65, 86) if self.demo and not self.model_path else (13, 116, 98)),
            (reset, "Reiniciar", (53, 65, 86)),
            (slower, "−", (53, 65, 86)),
            (faster, f"+  {SPEEDS[self.speed_index]}x", (53, 65, 86)),
        ]
        for rect, label, color in items:
            pygame.draw.rect(surf, color, rect, border_radius=7)
            pygame.draw.rect(surf, (88, 111, 142), rect, 1, border_radius=7)
            size = 16
            font = self.font
            while font.size(label)[0] > rect.w - 6 and size > 8:
                size -= 1
                font = pygame.font.SysFont("arial", size, bold=True)
            text = font.render(label, True, (245, 248, 252))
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
            choices = self.scenario_choices()
            for i, (scenario, phase, name) in enumerate(choices):
                rect = pygame.Rect(scenario_button.x, scenario_button.top - (len(choices) - i) * 34, scenario_button.w, 34)
                pygame.draw.rect(surf, (15,118,110) if scenario == self.scenario else (37,53,78), rect)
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
            "demo": self.demo,
            "scenario": self.scenario,
            "scenario_name": SCENARIOS[self.scenario],
            "model_ready": bool(self.model_path),
            "trained_episodes": 20000 if self.model_path else None,
            "demo_seed": 42,
            "extra_episodes": len(self.successes) if self.scenario == 0 and self.model_path else 0,
            "package_status": "Entregado" if self.finished else "Recogido" if self.env.has_package else "Pendiente",
            "active_obstacles": len(self.env.blocked_positions),
            "effective_changes": getattr(self.obstacles, "effective_changes", 0),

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
            "obstacles": self.obstacles.info() if self.scenario == 3 else None,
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
                            self.reset(preserve=self.demo)
                        elif event.key in (pygame.K_n, pygame.K_ESCAPE):
                            self.confirm_reset = False
                            self.status = "En pausa"
                    elif event.key == pygame.K_SPACE:
                        self.start_pause()
                    elif event.key == pygame.K_r:
                        self.request_reset()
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
    Simulator(demo=True).run()