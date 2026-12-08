
from pathlib import Path
from PIL import Image

# Carpeta de imágenes
ASSETS = Path(__file__).resolve().parent / "assets"

# Imágenes que queremos limpiar
FILES = ["robot.png", "shelf.png", "package.png"]


def clean_background(filename):
    path = ASSETS / filename

    if not path.exists():
        print(f"No se encontró: {path}")
        return

    image = Image.open(path).convert("RGBA")

    # Detectar fondos claros y convertirlos en transparencia
    pixels = image.load()
    width, height = image.size

    for y in range(height):
        for x in range(width):
            r, g, b, a = pixels[x, y]

            # Eliminar blanco y gris muy claro
            if min(r, g, b) > 215 and max(r, g, b) - min(r, g, b) < 18:
                pixels[x, y] = (r, g, b, 0)

    output = ASSETS / filename.replace(".png", "_clean.png")
    image.save(output)

    print(f"Imagen creada: {output.name}")


for filename in FILES:
    clean_background(filename)

print("Proceso terminado.")