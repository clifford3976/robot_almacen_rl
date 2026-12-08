"""
visualization.py
Visualización del almacén con Pygame, dibujada 100 % por código
"""
import random
from collections import deque

import pygame

from config import GRID_SIZE, START, PICKUP, DELIVERY, SHELVES, INITIAL_BATTERY


# ------------------------------------------------------------
# PALETA
# ------------------------------------------------------------
BG_TOP = (11, 17, 32)
BG_BOTTOM = (13, 20, 35)
PANEL = (24, 34, 54)
PANEL_EDGE = (51, 65, 92)
FLOOR_A = (46, 58, 80)
FLOOR_B = (51, 64, 88)
FLOOR_LINE = (38, 48, 68)
WHITE = (241, 245, 249)
MUTED = (190, 203, 220)
ACCENT = (56, 189, 248)

C_START = (59, 130, 246)
C_PICKUP = (250, 190, 30)
C_DELIVERY = (16, 185, 129)
C_RACK = (234, 120, 40)
C_ROBOT = (56, 189, 248)
C_DANGER = (239, 68, 68)

CARDBOARD = [(196, 154, 108), (178, 136, 92), (214, 176, 128), (188, 146, 100)]


# ------------------------------------------------------------
# UTILIDADES DE DIBUJO
# ------------------------------------------------------------
def shade(color, factor):
    return tuple(max(0, min(255, int(v * factor))) for v in color)


def lerp_color(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def blit_alpha_rect(surf, rect, color, radius=0):
    tmp = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(tmp, color, tmp.get_rect(), border_radius=radius)
    surf.blit(tmp, rect.topleft)


def soft_shadow(surf, rect, radius, strength=80, offset=None, spread=3):
    """Sombra suave: varias capas translúcidas superpuestas."""
    off = offset if offset is not None else max(2, rect.w // 14)
    for i in range(spread, 0, -1):
        r = rect.move(off, off).inflate(i * 2, i * 2)
        blit_alpha_rect(surf, r, (0, 0, 0, strength // (spread + 1)), radius + i)


def vertical_gradient(size, top, bottom):
    w, h = size
    surf = pygame.Surface(size)
    for y in range(h):
        pygame.draw.line(surf, lerp_color(top, bottom, y / max(1, h - 1)), (0, y), (w, y))
    return surf


def hazard_ring(size, thickness, stripe=(250, 204, 21), base=(24, 24, 27)):
    """Marco con rayas diagonales amarillo/negro (zona de seguridad)."""
    w, h = size
    surf = pygame.Surface(size, pygame.SRCALPHA)
    surf.fill(base)
    step = max(8, thickness * 2)
    for x in range(-h, w + h, step):
        pygame.draw.polygon(
            surf, stripe,
            [(x, h), (x + step // 2, h), (x + step // 2 + h, 0), (x + h, 0)],
        )
    # Vaciar el centro de verdad: dibujar alfa 0 no borra píxeles previos.
    center = pygame.Rect(thickness, thickness, max(1, w - 2 * thickness), max(1, h - 2 * thickness))
    surf.fill((0, 0, 0, 0), center)
    return surf


def draw_box(surf, rect, color, tape=True):
    """Caja de cartón vista desde arriba."""
    r = rect
    pygame.draw.rect(surf, shade(color, 0.72), r, border_radius=max(2, r.w // 9))
    inner = r.inflate(-max(2, r.w // 12), -max(2, r.w // 12))
    pygame.draw.rect(surf, color, inner, border_radius=max(2, r.w // 10))
    if tape and r.w >= 10:
        tape_w = max(2, r.w // 6)
        t = pygame.Rect(0, 0, tape_w, inner.h)
        t.center = inner.center
        pygame.draw.rect(surf, shade(color, 1.18), t)
    hl = pygame.Rect(inner.x + 2, inner.y + 2, max(1, inner.w // 3), max(1, inner.h // 7))
    blit_alpha_rect(surf, hl, (255, 255, 255, 50), radius=2)


def draw_badge(surf, center, radius, color, letter, font):
    pygame.draw.circle(surf, (0, 0, 0, 90), (center[0] + 1, center[1] + 2), radius)
    pygame.draw.circle(surf, color, center, radius)
    pygame.draw.circle(surf, shade(color, 1.25), center, radius, width=max(1, radius // 7))
    txt = font.render(letter, True, (15, 23, 42))
    surf.blit(txt, txt.get_rect(center=center))


# ------------------------------------------------------------
# ELEMENTOS DEL ALMACÉN
# ------------------------------------------------------------
def draw_floor_tile(surf, rect, row, col):
    base = FLOOR_A if (row + col) % 2 == 0 else FLOOR_B
    pygame.draw.rect(surf, base, rect)
    pygame.draw.rect(surf, FLOOR_LINE, rect, width=1)
    # leve brillo en el borde superior para dar relieve
    pygame.draw.line(surf, shade(base, 1.12), (rect.left + 1, rect.top + 1), (rect.right - 2, rect.top + 1))


def draw_shelf(surf, rect, seed):
    """Estante industrial: marco naranja con cajas de cartón."""
    rnd = random.Random(seed)
    pad = max(2, rect.w // 14)
    body = rect.inflate(-pad * 2, -pad * 2)
    rad = max(3, rect.w // 9)

    soft_shadow(surf, body, rad, strength=110)
    pygame.draw.rect(surf, shade(C_RACK, 0.78), body, border_radius=rad)
    frame = body.inflate(-2, -2)
    pygame.draw.rect(surf, C_RACK, frame, border_radius=rad)

    bay = frame.inflate(-max(4, rect.w // 7), -max(4, rect.w // 7))
    pygame.draw.rect(surf, (22, 28, 42), bay, border_radius=max(2, rad - 2))

    cols, rows = (3, 2) if rect.w >= 54 else (2, 2)
    gap = max(2, rect.w // 22)
    cw = (bay.w - gap * (cols + 1)) // cols
    ch = (bay.h - gap * (rows + 1)) // rows
    for i in range(rows):
        for j in range(cols):
            if rnd.random() < 0.12:
                continue  # hueco vacío
            b = pygame.Rect(bay.x + gap + j * (cw + gap), bay.y + gap + i * (ch + gap), cw, ch)
            draw_box(surf, b, rnd.choice(CARDBOARD))

    # travesaño superior con reflejo
    hl = pygame.Rect(frame.x + rad, frame.y + 1, frame.w - 2 * rad, max(1, rect.w // 30))
    blit_alpha_rect(surf, hl, (255, 255, 255, 70), radius=2)


def draw_pad(surf, rect, color, font, letter, kind):
    """Zona especial (inicio, recogida o entrega)."""
    pad = max(2, rect.w // 14)
    r = rect.inflate(-pad * 2, -pad * 2)
    rad = max(3, rect.w // 9)
    th = max(3, rect.w // 9)

    blit_alpha_rect(surf, r.inflate(2, 2), (*color, 55), radius=rad + 2)  # resplandor
    pygame.draw.rect(surf, shade(color, 0.28), r, border_radius=rad)

    if kind == "pickup":
        surf.blit(hazard_ring(r.size, th), r.topleft)
    elif kind == "delivery":
        surf.blit(hazard_ring(r.size, th, stripe=(16, 185, 129), base=(10, 40, 34)), r.topleft)
        c = r.center
        for k, a in ((0.34, 255), (0.22, 220), (0.10, 255)):
            pygame.draw.circle(surf, (*C_DELIVERY, a)[:3], c, int(r.w * k), width=max(2, r.w // 18))
    else:  # inicio
        pygame.draw.rect(surf, color, r, width=max(2, r.w // 16), border_radius=rad)
        inner = r.inflate(-th * 2, -th * 2)
        pygame.draw.rect(surf, shade(color, 0.5), inner, width=1, border_radius=rad // 2)
        c = r.center
        s = r.w // 5
        pygame.draw.polygon(surf, shade(color, 1.1),
                            [(c[0] - s, c[1] + s // 2), (c[0], c[1] - s // 2), (c[0] + s, c[1] + s // 2),
                             (c[0] + s, c[1] + s), (c[0], c[1]), (c[0] - s, c[1] + s)])

    rb = max(9, rect.w // 6)
    draw_badge(surf, (rect.left + rb + 3, rect.top + rb + 3), rb, color, letter, font)


def draw_package(surf, rect, lifted=False):
    s = int(rect.w * (0.42 if lifted else 0.46))
    b = pygame.Rect(0, 0, s, s)
    b.center = rect.center
    if not lifted:
        soft_shadow(surf, b, max(2, s // 8), strength=100, spread=2)
    draw_box(surf, b, (214, 176, 128))


def draw_barrier(surf, rect, alpha=255):
    """Barrera de pasillo bloqueado (rojo y blanco).
    alpha < 255 la dibuja semitransparente (aparición o retirada gradual)."""
    if alpha < 255:
        tmp = pygame.Surface(rect.size, pygame.SRCALPHA)
        draw_barrier(tmp, tmp.get_rect(), 255)
        tmp.set_alpha(max(0, int(alpha)))
        surf.blit(tmp, rect.topleft)
        return
    pad = max(2, rect.w // 12)
    r = rect.inflate(-pad * 2, -pad * 2)
    rad = max(3, rect.w // 10)
    blit_alpha_rect(surf, r.inflate(4, 4), (*C_DANGER, 70), radius=rad + 2)
    tmp = pygame.Surface(r.size, pygame.SRCALPHA)
    tmp.fill((245, 245, 245))
    step = max(10, rect.w // 4)
    for x in range(-r.h, r.w + r.h, step):
        pygame.draw.polygon(tmp, C_DANGER,
                            [(x, r.h), (x + step // 2, r.h), (x + step // 2 + r.h, 0), (x + r.h, 0)])
    mask = pygame.Surface(r.size, pygame.SRCALPHA)
    pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=rad)
    tmp.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    surf.blit(tmp, r.topleft)
    pygame.draw.rect(surf, (127, 29, 29), r, width=max(2, rect.w // 22), border_radius=rad)


# ------------------------------------------------------------
# ROBOT
# ------------------------------------------------------------
def build_robot_surface(size, carrying):
    """Robot visto desde arriba, mirando hacia arriba."""
    s = size
    surf = pygame.Surface((s, s), pygame.SRCALPHA)
    body = pygame.Rect(0, 0, int(s * 0.64), int(s * 0.74))
    body.center = (s // 2, s // 2)

    # ruedas
    ww, wh = max(3, int(s * 0.12)), int(s * 0.26)
    for sx in (body.left - ww // 2 - 1, body.right - ww // 2 + 1):
        for sy in (body.top + int(s * 0.07), body.bottom - int(s * 0.07) - wh):
            pygame.draw.rect(surf, (15, 23, 42), pygame.Rect(sx, sy, ww, wh), border_radius=ww // 2)

    rad = max(4, s // 6)
    pygame.draw.rect(surf, shade(C_ROBOT, 0.55), body, border_radius=rad)
    inner = body.inflate(-max(2, s // 14), -max(2, s // 14))
    pygame.draw.rect(surf, C_ROBOT, inner, border_radius=rad - 1)

    plate = inner.inflate(-int(s * 0.14), -int(s * 0.16))
    plate.y += int(s * 0.03)
    pygame.draw.rect(surf, shade(C_ROBOT, 1.18), plate, border_radius=max(3, rad - 2))

    # sensor frontal y faros
    bar = pygame.Rect(0, 0, int(body.w * 0.62), max(3, s // 14))
    bar.midtop = (body.centerx, body.top + max(2, s // 28))
    pygame.draw.rect(surf, (226, 232, 240), bar, border_radius=bar.h // 2)
    for dx in (-1, 1):
        pygame.draw.circle(surf, (254, 240, 138), (body.centerx + dx * int(body.w * 0.36), body.top + max(3, s // 18)),
                           max(2, s // 26))

    if carrying:
        b = pygame.Rect(0, 0, int(plate.w * 0.78), int(plate.w * 0.78))
        b.center = plate.center
        draw_box(surf, b, (214, 176, 128))
    else:
        pygame.draw.circle(surf, (74, 222, 128), plate.center, max(3, s // 12))
        pygame.draw.circle(surf, (21, 128, 61), plate.center, max(3, s // 12), width=1)
    return surf


# ------------------------------------------------------------
# RENDERIZADOR
# ------------------------------------------------------------
class WarehouseRenderer:
    HUD_W = 350

    def __init__(self, title="Robot de almacén · Aprendizaje por refuerzo", size=(1200, 760)):
        pygame.init()
        self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        names = "segoeui,helveticaneue,sfprodisplay,inter,arial,dejavusans"
        self.f_title = pygame.font.SysFont(names, 32, bold=True)
        self.f_sub = pygame.font.SysFont(names, 15)
        self.f_header_sub = pygame.font.SysFont(names, 22)
        self.f_text = pygame.font.SysFont(names, 17)
        self.f_bold = pygame.font.SysFont(names, 17, bold=True)
        self.f_big = pygame.font.SysFont(names, 30, bold=True)
        self._key = None
        self._grid_surf = None
        self._bg = None
        self._bg_size = None
        self._robot_cache = {}

    # ---------------- geometría ----------------
    def _geometry(self):
        w, h = self.screen.get_size()
        margin = 24
        top = 160
        footer = 78
        avail_h = max(100, h - top - footer - 12)
        # Mantener el tablero en la zona original y el HUD junto al borde derecho.
        base_hud = min(350, w // 3) if w >= 900 else 0
        avail_w = max(100, w - base_hud - margin * 3 if base_hud else w - margin * 2)
        cell = max(8, min(avail_w // GRID_SIZE, avail_h // GRID_SIZE))
        gsize = cell * GRID_SIZE
        gx = margin + max(0, (avail_w - gsize) // 2)
        gy = top + max(12, (avail_h - gsize) // 2)
        room = max(0, w - margin - (gx + gsize + 60))
        hud = min(room, round(w * .25), round(avail_h * 380 / 510)) if base_hud else 0
        hud_rect = pygame.Rect(w - margin - hud, top, hud, avail_h) if hud >= 220 else None
        return cell, gsize, gx, gy, hud_rect

    def _build_grid(self, cell):
        gsize = cell * GRID_SIZE
        surf = pygame.Surface((gsize, gsize), pygame.SRCALPHA)
        badge_font = pygame.font.SysFont("segoeui,arial,dejavusans", max(12, cell // 3), bold=True)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                rect = pygame.Rect(c * cell, r * cell, cell, cell)
                draw_floor_tile(surf, rect, r, c)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                rect = pygame.Rect(c * cell, r * cell, cell, cell)
                p = (r, c)
                if p in SHELVES:
                    draw_shelf(surf, rect, seed=r * 31 + c)
                elif p == START:
                    draw_pad(surf, rect, C_START, badge_font, "I", "start")
                elif p == PICKUP:
                    draw_pad(surf, rect, C_PICKUP, badge_font, "R", "pickup")
                elif p == DELIVERY:
                    draw_pad(surf, rect, C_DELIVERY, badge_font, "E", "delivery")
        return surf

    def _robot_surface(self, cell, carrying, heading):
        key = (cell, carrying, heading)
        if key not in self._robot_cache:
            base = build_robot_surface(cell, carrying)
            angle = {(-1, 0): 0, (0, -1): 90, (1, 0): 180, (0, 1): -90}.get(heading, -90)
            self._robot_cache[key] = pygame.transform.rotate(base, angle)
        return self._robot_cache[key]

    # ---------------- fondo y HUD ----------------
    def _background(self):
        size = self.screen.get_size()
        if self._bg_size != size:
            self._bg = vertical_gradient(size, BG_TOP, BG_BOTTOM)
            self._bg_size = size
        self.screen.blit(self._bg, (0, 0))

    def _header(self):
        w = self.screen.get_width()
        t = self.f_title.render("SISTEMA INTELIGENTE DE NAVEGACIÓN ROBÓTICA", True, WHITE)
        self.screen.blit(t, (30, 8))
        s = self.f_header_sub.render("Q-Learning · Dyna-Q · Prioritized Sweeping", True, MUTED)
        self.screen.blit(s, (32, 45))
        pygame.draw.line(self.screen, ACCENT, (32, 76), (32 + s.get_width(), 76), 2)

    def _obstacle_strip(self, frame, info):
        """Estado del entorno dinámico y última modificación automática."""
        data = info.get("obstacles")
        if data is None:
            return
        # Panel alineado con el tablero, sin modificar su geometría.
        rect = pygame.Rect(frame.x, 82, frame.w, 66)
        pygame.draw.rect(self.screen, PANEL, rect, border_radius=10)
        pygame.draw.rect(self.screen, PANEL_EDGE, rect, width=1, border_radius=10)
        color = (74, 222, 128)
        x = rect.x + 12
        pygame.draw.circle(self.screen, color, (x + 4, rect.y + 12), 4)
        self.screen.blit(self.f_sub.render("Cambios automáticos", True, color), (x + 15, rect.y + 3))
        title = self.f_sub.render("Entorno dinámico", True, MUTED)
        self.screen.blit(title, (rect.right - 12 - title.get_width(), rect.y + 3))
        metrics = (("Presentes", len(data.get("active", ()))),
                   ("Agregados", data.get("appeared", 0)),
                   ("Retirados", data.get("removed", 0)))
        for i, (label, value) in enumerate(metrics):
            cx = rect.x + (2*i+1)*rect.w//6
            txt = self.f_bold.render(f"{label}: {value}", True, WHITE)
            self.screen.blit(txt, txt.get_rect(center=(cx, rect.y + 30)))
        pygame.draw.line(self.screen, PANEL_EDGE, (x, rect.y + 42), (rect.right - 12, rect.y + 42))
        message = info.get("obstacle_message") or "Cambios aleatorios cada 5 a 15 pasos."
        font = self.f_sub
        if font.size(message)[0] > rect.w - 24:
            font = pygame.font.SysFont("segoeui,arial,dejavusans", 12)
        words = message.split()
        lines = []
        line = ""
        for word in words:
            candidate = (line + " " + word).strip()
            if line and font.size(candidate)[0] > rect.w - 24:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        for i, line in enumerate(lines[:2]):
            self.screen.blit(font.render(line, True, WHITE), (x, rect.y + 44 + i * 10))

    def _hud(self, rect, info):
        # Dibujar directamente a resolución de pantalla, sin ampliar un bitmap.
        height, logical_w = 510, 380
        scale = min(rect.w / logical_w, rect.h / height)
        def px(v): return round(v * scale)
        def point(v): return tuple(px(i) for i in v)
        def rr(v): return pygame.Rect(*(px(i) for i in v))
        surface = pygame.Surface((px(logical_w), px(height)), pygame.SRCALPHA)
        def dr(color, r, width=0, border_radius=0):
            pygame.draw.rect(surface, color, rr(r), width=max(1,px(width)) if width else 0, border_radius=px(border_radius))
        def dl(color, a, b):
            pygame.draw.line(surface, color, point(a), point(b), max(1,px(1)))
        def alpha(r, color, radius=0):
            blit_alpha_rect(surface, rr(r), color, radius=px(radius))
        dr(PANEL, (0,0,logical_w,height), border_radius=18)
        dr(PANEL_EDGE, (0,0,logical_w,height), width=1, border_radius=18)
        x, right = 18, logical_w - 18
        width = right - x
        if not hasattr(self, '_hud_fonts'): self._hud_fonts = {}
        def put(text, y, font=None, color=WHITE, align="left", xx=None):
            size = 15 if font is None or font is self.f_sub else 17 if font is self.f_bold else 30 if font is self.f_big else 17
            bold = True
            key = (max(9,px(size)),bold)
            if key not in self._hud_fonts:
                self._hud_fonts[key] = pygame.font.SysFont("arial,dejavusans", key[0], bold=bold)
            f = self._hud_fonts[key]
            image = f.render(str(text), True, color)
            anchor = px(x if xx is None else xx)
            if align == "right": anchor = px(right) - image.get_width()
            elif align == "center": anchor = (surface.get_width() - image.get_width()) // 2
            surface.blit(image, (anchor, px(y)))
        def label(text, y):
            put(text.upper(), y, color=(147, 197, 253))
        def separator(y):
            dl(PANEL_EDGE, (x,y), (right,y))

        if info.get("demo"):
            def pair(name, value, y):
                put(name, y, color=(220, 230, 242))
                put(value, y, align="right")

            label("Modelo entrenado", 14)
            put(info.get("algorithm", "—"), 34, self.f_bold)
            put(info.get("scenario_name", "—"), 56)
            ready = info.get("model_ready", False)
            pair("Episodios entrenados", f'{info["trained_episodes"]:,}'.replace(",", " ") if ready else "—", 80)
            pair("Semilla", info.get("demo_seed") if ready else "—", 100)
            separator(124)
            label("Misión actual", 132)
            pair("Pasos", info.get("step", 0), 153)
            pair("Recompensa", f'{info.get("reward", 0):+.1f}', 173)
            pair("Paquete", info.get("package_status", "—"), 193)
            pair("Obstáculos activos", info.get("active_obstacles", 0), 213)
            battery = info.get("battery", 0)
            capacity = max(1, info.get("battery_max", 1))
            frac = max(0, min(1, battery/capacity))
            pair("Batería", f"{battery} / {capacity}", 235)
            dr((15, 23, 42), (x, 257, width, 12), border_radius=6)
            if frac > 0:
                dr(lerp_color(C_DANGER, (34, 197, 94), min(1, frac*1.6)), (x, 257, max(1, int(width*frac)), 12), border_radius=6)
            sc = {"success": C_DELIVERY, "fail": C_DANGER}.get(info.get("status_kind"), ACCENT)
            chip = pygame.Rect(x, 281, width, 30)
            alpha(chip, (*sc, 40), radius=8)
            dr(sc, chip, width=1, border_radius=8)
            put(info.get("status", ""), 287, self.f_bold, align="center")
            separator(322)
            if info.get("scenario") == 3:
                label("Entorno dinámico", 330)
                put("Aprendizaje protegido" if ready else "Modelo pendiente", 350)
                put("Cambios cada 5 a 15 pasos", 370)
                pair("Cambios efectivos", info.get("effective_changes", "—"), 390)
            else:
                label("Política fija", 330)
                put("Aprendizaje protegido" if ready else "Modelo pendiente", 350)
            separator(410)
            label("Leyenda", 418)
            items = [("Inicio", C_START), ("Recogida", C_PICKUP), ("Entrega", C_DELIVERY), ("Estantes", C_RACK), ("Obstáculos", C_DANGER)]
            for i, (name, color) in enumerate(items):
                xx = x + (i % 2)*(width//2)
                yy = 438 + (i//2)*22
                dr(color, pygame.Rect(xx, yy+3, 12, 12), border_radius=3)
                put(name, yy, xx=xx+18)
        else:
            label("Algoritmo", 14)
            put(info.get("algorithm", "—"), 32, self.f_bold)
            reward = float(info.get("reward", 0))
            put("RECOMPENSA", 14, color=MUTED, align="right")
            put(f"{reward:+.0f}" if reward.is_integer() else f"{reward:+.1f}", 32,
                self.f_bold, (74, 222, 128) if reward >= 0 else (248, 113, 113), "right")
            label("Episodio", 62)
            put("PASO", 62, color=MUTED, xx=x + width//2)
            put(info.get("episode", 0), 78, self.f_big)
            put(info.get("step", 0), 78, self.f_big, xx=x + width//2)
            battery = info.get("battery", 0)
            capacity = max(1, info.get("battery_max", 1))
            frac = max(0, min(1, battery/capacity))
            label("Batería", 118)
            put(f"{battery} / {capacity}", 116, self.f_bold, align="right")
            bar = pygame.Rect(x, 140, width, 12)
            dr((15, 23, 42), bar, border_radius=6)
            if frac > 0:
                fill = pygame.Rect(x, 140, max(1, int(width*frac)), 12)
                dr(lerp_color(C_DANGER, (34, 197, 94), min(1, frac*1.6)), fill, border_radius=6)
            sc = {"success": C_DELIVERY, "fail": C_DANGER}.get(info.get("status_kind"), ACCENT)
            chip = pygame.Rect(x, 164, width, 30)
            alpha(chip, (*sc, 40), radius=8)
            dr(sc, chip, width=1, border_radius=8)
            put(info.get("status", ""), 170, self.f_bold, align="center")
            separator(206)
            label("Aprendizaje", 214)
            exploration = info.get("exploration", 0)
            exploitation = info.get("exploitation", 0)
            total = exploration + exploitation
            epsilon = info.get("epsilon")
            rows = [("Epsilon", f"{epsilon:.4f}" if epsilon is not None else "—"),
                    ("Exploración", f"{100*exploration/total:.1f}%" if total else "—"),
                    ("Explotación", f"{100*exploitation/total:.1f}%" if total else "—"),
                    ("Estados Q", info.get("q_states", "—"))]
            for i, (name, value) in enumerate(rows):
                put(name, 234 + i*18)
                put(value, 234 + i*18, align="right")
            separator(310)
            label("Actualizaciones", 318)
            rows = [("Reales", info.get("real_updates")),
                    ("Planificadas", info.get("planning_updates")),
                    ("Experiencias", info.get("model_size"))]
            for i, (name, value) in enumerate(rows):
                put(name, 338 + i*18)
                put(value if value is not None else "—", 338 + i*18, align="right")
            separator(398)
            label("Leyenda", 406)
            items = [("Inicio", C_START), ("Recogida", C_PICKUP), ("Entrega", C_DELIVERY),
                     ("Estantes", C_RACK), ("Obstáculos", C_DANGER)]
            for i, (name, color) in enumerate(items):
                xx = x + (i % 2)*(width//2)
                yy = 428 + (i//2)*22
                dr(color, pygame.Rect(xx, yy+3, 12, 12), border_radius=3)
                put(name, yy, xx=xx+18)
        target = surface.get_rect(midtop=(rect.centerx, rect.y))
        self.screen.blit(surface, target)

    # ---------------- API pública ----------------
    def draw(self, robot_pos=START, heading=(0, 1), has_package=False, blocked=(), info=None,
             package_taken=None, present=True, obstacle_fx=None):
        """
        robot_pos: (fila, columna), puede ser decimal para animar.
        heading:   (dfila, dcol) hacia donde mira el robot.
        blocked:   celdas bloqueadas (barreras).
        info:      dict con algorithm, episode, step, reward, battery, battery_max, status, status_kind.
        package_taken: si None, se usa has_package para decidir si el paquete sigue en A.
        obstacle_fx: {celda: opacidad 0-255} para animar la aparición (celdas bloqueadas)
                     y la retirada (celdas que ya no están bloqueadas) de obstáculos.
        """
        info = info or {}
        cell, gsize, gx, gy, hud_rect = self._geometry()
        key = (cell,)
        if self._key != key:
            self._grid_surf = self._build_grid(cell)
            self._key = key
            self._robot_cache.clear()

        self._background()
        self._header()

        # marco del tablero
        frame = pygame.Rect(gx - 12, gy - 12, gsize + 24, gsize + 24)
        blit_alpha_rect(self.screen, frame.move(5, 8), (0, 0, 0, 90), radius=22)
        pygame.draw.rect(self.screen, PANEL, frame, border_radius=20)
        pygame.draw.rect(self.screen, PANEL_EDGE, frame, width=1, border_radius=20)
        self.screen.blit(self._grid_surf, (gx, gy))
        self._obstacle_strip(frame, info)

        # Trayectoria real del episodio, debajo del robot y las barreras.
        segments = info.get("trajectory", ())
        for i, (a, b, carrying) in enumerate(segments):
            if i == len(segments) - 1 and tuple(b) != tuple(robot_pos):
                # Solo interpolar si el robot está animando este segmento.
                if (min(a[0], b[0]) <= robot_pos[0] <= max(a[0], b[0])
                    and min(a[1], b[1]) <= robot_pos[1] <= max(a[1], b[1])):
                    b = robot_pos
            color = (74, 222, 128) if carrying else (96, 165, 250)
            def center(pos):
                return (round(gx + (pos[1] + .5) * cell),
                        round(gy + (pos[0] + .5) * cell))
            start, end = center(a), center(b)
            width = max(2, cell // 12)
            pygame.draw.line(self.screen, color, start, end, width)
            pygame.draw.aaline(self.screen, color, start, end)
            pygame.draw.circle(self.screen, color, start, max(1, width // 2))

        # elementos dinámicos
        taken = has_package if package_taken is None else package_taken
        if not taken:
            pr, pc = PICKUP
            draw_package(self.screen, pygame.Rect(gx + pc * cell, gy + pr * cell, cell, cell))

        fx = obstacle_fx or {}
        blocked_cells = set(blocked)
        for (br, bc) in blocked_cells:
            draw_barrier(self.screen, pygame.Rect(gx + bc * cell, gy + br * cell, cell, cell),
                         fx.get((br, bc), 255))
        for (br, bc), alpha in fx.items():      # obstáculos que se están retirando
            if (br, bc) not in blocked_cells:
                draw_barrier(self.screen, pygame.Rect(gx + bc * cell, gy + br * cell, cell, cell), alpha)

        rr, rc = robot_pos
        rpx = int(gx + rc * cell)
        rpy = int(gy + rr * cell)
        sh = pygame.Rect(rpx + cell // 6, rpy + cell // 6, int(cell * 0.7), int(cell * 0.7))
        blit_alpha_rect(self.screen, sh.move(3, 5), (0, 0, 0, 90), radius=cell // 4)
        rs = self._robot_surface(cell, has_package, tuple(heading))
        self.screen.blit(rs, rs.get_rect(center=(rpx + cell // 2, rpy + cell // 2)))

        if hud_rect:
            self._hud(hud_rect, info)
        if present:
            pygame.display.flip()

    def tick(self, fps=30):
        return self.clock.tick(fps)


# ------------------------------------------------------------
# DEMOSTRACIÓN (solo al ejecutar este archivo)
# ------------------------------------------------------------
def _bfs_path(start, goal, blocked):
    q = deque([start])
    prev = {start: None}
    while q:
        cur = q.popleft()
        if cur == goal:
            break
        for d in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (cur[0] + d[0], cur[1] + d[1])
            if (0 <= n[0] < GRID_SIZE and 0 <= n[1] < GRID_SIZE and n not in SHELVES
                    and n not in blocked and n not in prev):
                prev[n] = cur
                q.append(n)
    if goal not in prev:
        return None
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return path[::-1]


def demo(save_frame=None):
    vis = WarehouseRenderer()
    blocked = set()
    capacity = INITIAL_BATTERY
    episode = 1
    running = True

    while running:
        path = _bfs_path(START, PICKUP, blocked)
        path2 = _bfs_path(PICKUP, DELIVERY, blocked)
        if path is None or path2 is None:
            blocked.clear()
            continue
        route = path + path2[1:]
        pick_idx = len(path) - 1
        battery, step = capacity, 0
        heading = (0, 1)

        # La demostración usa BFS; NO ejecuta ninguna política Q aprendida.
        for i in range(len(route) - 1):
            a, b = route[i], route[i + 1]
            heading = (b[0] - a[0], b[1] - a[1])
            for k in range(8):  # animación fluida entre celdas
                for e in pygame.event.get():
                    if e.type == pygame.QUIT:
                        running = False
                    elif e.type == pygame.KEYDOWN and e.key == pygame.K_b:
                        blocked = set() if blocked else {(2, 2), (5, 5)}
                if not running:
                    break
                t = (k + 1) / 8
                pos = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                carrying = i >= pick_idx
                vis.draw(pos, heading, carrying, blocked, {
                    "algorithm": "BFS (solo demostración)", "episode": episode, "step": step,
                    "battery": battery, "battery_max": capacity,
                    "status": "Transportando paquete" if carrying else "Buscando paquete",
                })
                if save_frame and i == 14 and k == 7:
                    pygame.image.save(vis.screen, save_frame)
                    return
                vis.tick(60)
            if not running:
                break
            battery -= 1
            step += 1

        if not running:
            break
        for _ in range(60):
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
            vis.draw(route[-1], heading, False, blocked, {
                "algorithm": "BFS (solo demostración)", "episode": episode, "step": step,
                "battery": battery, "battery_max": capacity,
                "status": "Entrega completada", "status_kind": "success",
            }, package_taken=True)
            vis.tick(30)
        if not running:
            break
        episode += 1

    pygame.quit()


if __name__ == "__main__":
    demo()