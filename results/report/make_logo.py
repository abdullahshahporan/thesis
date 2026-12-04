"""Place the supplied KUET logo artwork on a clean white canvas."""
from collections import deque
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
source = Image.open(HERE / "assets" / "kuet_logo.png").convert("RGB")
width, height = source.size
pixels = source.load()
visited = bytearray(width * height)
queue = deque()
for x in range(width):
    queue.extend(((x, 0), (x, height - 1)))
for y in range(height):
    queue.extend(((0, y), (width - 1, y)))
while queue:
    x, y = queue.popleft()
    position = y * width + x
    if visited[position] or max(pixels[x, y]) > 48:
        continue
    visited[position] = 1
    pixels[x, y] = (255, 255, 255)
    if x:
        queue.append((x - 1, y))
    if x + 1 < width:
        queue.append((x + 1, y))
    if y:
        queue.append((x, y - 1))
    if y + 1 < height:
        queue.append((x, y + 1))

canvas = Image.new("RGB", (600, 600), "white")
art = source.resize((495, 565), Image.Resampling.LANCZOS)
canvas.paste(art, ((600 - art.width) // 2, (600 - art.height) // 2))
output = HERE / "assets" / "kuet_logo_white.png"
canvas.save(output, dpi=(300, 300))
print(output)
