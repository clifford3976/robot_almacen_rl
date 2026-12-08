
import pygame


# ============================================================
# ELEMENTOS VISUALES DEL ALMACÉN
# ============================================================

def draw_shelf(surface, rect):
    """Dibuja una estantería con tres niveles."""

    if rect.width < 20 or rect.height < 20:
        pygame.draw.rect(
            surface, (71, 85, 105), rect,
            border_radius=3
        )
        return

    shelf = rect.inflate(-6, -6)

    pygame.draw.rect(
        surface, (51, 65, 85),
        shelf,
        border_radius=5
    )

    # Estructura vertical
    for x in (shelf.left + 5, shelf.right - 5):
        pygame.draw.line(
            surface, (148, 163, 184),
            (x, shelf.top + 3),
            (x, shelf.bottom - 3),
            2
        )

    # Tres niveles
    for fraction in (0.28, 0.52, 0.76):
        y = shelf.top + int(shelf.height * fraction)

        pygame.draw.line(
            surface, (148, 163, 184),
            (shelf.left + 5, y),
            (shelf.right - 5, y),
            2
        )

    # Cajas almacenadas
    box_width = max(3, shelf.width // 5)
    box_height = max(3, shelf.height // 7)

    for i, fraction in enumerate((0.13, 0.37, 0.61)):
        y = shelf.top + int(shelf.height * fraction)

        for j in range(2):
            x = shelf.left + 10 + j * (box_width + 4)

            pygame.draw.rect(
                surface,
                (203, 154, 92) if (i + j) % 2 == 0
                else (180, 125, 75),
                (x, y, box_width, box_height),
                border_radius=2
            )


def draw_package(surface, center, size=24):
    """Dibuja una caja de mercancía."""

    size = max(8, int(size))
    x = int(center[0] - size / 2)
    y = int(center[1] - size / 2)

    rect = pygame.Rect(x, y, size, size)

    pygame.draw.rect(
        surface, (245, 158, 11),
        rect, border_radius=3
    )

    pygame.draw.rect(
        surface, (180, 83, 9),
        rect, 2, border_radius=3
    )

    # Cinta adhesiva
    pygame.draw.rect(
        surface, (254, 215, 170),
        (
            x + size // 2 - max(1, size // 10),
            y + 2,
            max(2, size // 5),
            max(2, size - 4)
        )
    )


def draw_robot(surface, center, size=40, carrying=False):
    """Dibuja un robot móvil visto desde arriba."""

    size = max(12, int(size))

    cx, cy = int(center[0]), int(center[1])

    body = pygame.Rect(
        cx - size // 2,
        cy - size // 2,
        size,
        size
    )

    # Ruedas
    wheel_width = max(3, size // 7)
    wheel_height = max(5, size // 3)

    for dx in (-size // 2, size // 2 - wheel_width):
        pygame.draw.rect(
            surface,
            (30, 41, 59),
            (
                cx + dx,
                cy - wheel_height // 2,
                wheel_width,
                wheel_height
            ),
            border_radius=3
        )

    # Cuerpo
    pygame.draw.rect(
        surface,
        (37, 99, 235),
        body.inflate(-6, -4),
        border_radius=9
    )

    # Panel central
    pygame.draw.circle(
        surface,
        (191, 219, 254),
        (cx, cy),
        max(3, size // 5)
    )

    # Sensores frontales
    for dx in (-size // 5, size // 5):
        pygame.draw.circle(
            surface,
            (125, 249, 255),
            (cx + dx, cy - size // 3),
            max(2, size // 14)
        )

    # Paquete transportado
    if carrying:
        draw_package(
            surface,
            (cx, cy),
            max(8, size // 3)
        )
