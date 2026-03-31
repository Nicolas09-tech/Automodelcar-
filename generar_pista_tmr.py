import cv2
import numpy as np
import shutil

print("Generando textura procedural de la pista TMR 1:10 (Canvas Ampliado)...")

# Canvas gigante (Fondo asfalto)
W, H = 12000, 8000
img = np.full((H, W, 3), (30, 30, 30), dtype=np.uint8)

# Medidas lógicas de la pista TMR
W_track, H_track = 8000, 3600
sc = 1000 # 1m = 1000px

# Offsets para centrar la pista de 8x3.6m dentro de los 12x8m
ox = int((W - W_track)/2)
oy = int((H - H_track)/2)

# Colores
BLANCO = (255, 255, 255)
ASFALTO = (30, 30, 30)

# Centros de las curvas principales (ahora con Offset)
cx_L = int(ox + 1.8 * sc)
cx_R = int(ox + W_track - 1.8 * sc)
cy = int(oy + H_track / 2)

top_y = oy
bot_y = oy + H_track
mid_x = int(W / 2)

def draw_dashed_ellipse(img, center, radius, ang_start, ang_end, color, thickness):
    for a in range(int(ang_start), int(ang_end), 10):
        if (a // 10) % 2 == 0:
            cv2.ellipse(img, center, (radius, radius), 0, a, a+10, color, thickness)

# 1. PINTAR ASFALTO BASE (Óvalo exterior)
cv2.ellipse(img, (cx_L, cy), (int(1.8*sc), int(1.8*sc)), 0, 90, 270, BLANCO, 40)
cv2.ellipse(img, (cx_R, cy), (int(1.8*sc), int(1.8*sc)), 0, -90, 90, BLANCO, 40)
cv2.line(img, (cx_L, top_y), (cx_R, top_y), BLANCO, 40)
cv2.line(img, (cx_L, bot_y), (cx_R, bot_y), BLANCO, 40)

# 2. ISLA CENTRAL (Bordes internos)
cv2.ellipse(img, (cx_L, cy), (int(1.0*sc), int(1.0*sc)), 0, 90, 270, BLANCO, 40)
cv2.ellipse(img, (cx_R, cy), (int(1.0*sc), int(1.0*sc)), 0, -90, 90, BLANCO, 40)

# 3. INTERSECCIÓN CENTRAL (Cruz limpia del usuario)
cross_w = int(0.8 * sc)
# Rectas horizontales cortadas
cv2.line(img, (cx_L, int(cy - 1.0*sc)), (int(mid_x - cross_w/2), int(cy - 1.0*sc)), BLANCO, 40)
cv2.line(img, (int(mid_x + cross_w/2), int(cy - 1.0*sc)), (cx_R, int(cy - 1.0*sc)), BLANCO, 40)
cv2.line(img, (cx_L, int(cy + 1.0*sc)), (int(mid_x - cross_w/2), int(cy + 1.0*sc)), BLANCO, 40)
cv2.line(img, (int(mid_x + cross_w/2), int(cy + 1.0*sc)), (cx_R, int(cy + 1.0*sc)), BLANCO, 40)
# Líneas verticales de la cruz
cv2.line(img, (int(mid_x - cross_w/2), int(cy - 1.0*sc)), (int(mid_x - cross_w/2), int(cy + 1.0*sc)), BLANCO, 40)
cv2.line(img, (int(mid_x + cross_w/2), int(cy - 1.0*sc)), (int(mid_x + cross_w/2), int(cy + 1.0*sc)), BLANCO, 40)

# 4. LÍNEA PUNTEADA CENTRAL
draw_dashed_ellipse(img, (cx_L, cy), int(1.4*sc), 90, 270, BLANCO, 20)
draw_dashed_ellipse(img, (cx_R, cy), int(1.4*sc), -90, 90, BLANCO, 20)
for y_off in [-1.4, 1.4]:
    for x in range(cx_L, cx_R, 200):
        if (x // 100) % 2 == 0:
            cv2.line(img, (x, int(cy + y_off*sc)), (x+100, int(cy + y_off*sc)), BLANCO, 20)

# Guardar y mover al workspace
output_path = "/tmp/pista_textura.png"
success = cv2.imwrite(output_path, img)
print(f"Textura generada en {output_path}: {success}")

try:
    destino = "/home/nicolas_rosas/proyecto_hailo/ros2_ws/src/auto_model_car_sim/worlds/pista_textura.png"
    shutil.copy(output_path, destino)
    print(f"Textura copiada exitosamente a: {destino}")
except Exception as e:
    print(f"No se pudo copiar al workspace: {e}")