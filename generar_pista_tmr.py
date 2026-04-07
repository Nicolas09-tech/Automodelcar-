import cv2
import numpy as np
import shutil

print("Generando textura procedural de la pista TMR 1:10 (Curvas más amplias)...")

# Canvas gigante (Fondo asfalto)
W, H = 12000, 8000
img = np.full((H, W, 3), (30, 30, 30), dtype=np.uint8)

sc = 1000 # 1m = 1000px

# --- NUEVOS RADIOS PARA HACER LAS CURVAS MÁS ABIERTAS ---
# Antes: Exterior 1.8, Interior 1.0 (Ancho = 0.8m)
# Ahora: Exterior 2.6, Interior 1.8 (Ancho = 0.8m)
R_out = int(2.6 * sc)
R_in = int(1.8 * sc)
R_mid = int(2.2 * sc) # Línea punteada justo en el medio

# Medidas lógicas de la pista actualizadas al nuevo radio
W_track = 8000
H_track = R_out * 2

# Offsets para centrar la pista de forma dinámica
ox = int((W - W_track)/2)
oy = int((H - H_track)/2)

# Colores
BLANCO = (255, 255, 255)
ASFALTO = (30, 30, 30)

# Centros de las curvas principales
cx_L = ox + R_out
cx_R = ox + W_track - R_out
cy = int(H / 2)

top_y = cy - R_out
bot_y = cy + R_out
mid_x = int(W / 2)

def draw_dashed_ellipse(img, center, radius, ang_start, ang_end, color, thickness):
    for a in range(int(ang_start), int(ang_end), 10):
        if (a // 10) % 2 == 0:
            cv2.ellipse(img, center, (radius, radius), 0, a, a+10, color, thickness)

# 1. PINTAR ASFALTO BASE (Óvalo exterior)
cv2.ellipse(img, (cx_L, cy), (R_out, R_out), 0, 90, 270, BLANCO, 40)
cv2.ellipse(img, (cx_R, cy), (R_out, R_out), 0, -90, 90, BLANCO, 40)
cv2.line(img, (cx_L, top_y), (cx_R, top_y), BLANCO, 40)
cv2.line(img, (cx_L, bot_y), (cx_R, bot_y), BLANCO, 40)

# 2. ISLA CENTRAL (Bordes internos)
cv2.ellipse(img, (cx_L, cy), (R_in, R_in), 0, 90, 270, BLANCO, 40)
cv2.ellipse(img, (cx_R, cy), (R_in, R_in), 0, -90, 90, BLANCO, 40)

# 3. INTERSECCIÓN CENTRAL (Cruz limpia del usuario adaptada)
cross_w = int(0.8 * sc)
# Rectas horizontales cortadas
cv2.line(img, (cx_L, cy - R_in), (int(mid_x - cross_w/2), cy - R_in), BLANCO, 40)
cv2.line(img, (int(mid_x + cross_w/2), cy - R_in), (cx_R, cy - R_in), BLANCO, 40)
cv2.line(img, (cx_L, cy + R_in), (int(mid_x - cross_w/2), cy + R_in), BLANCO, 40)
cv2.line(img, (int(mid_x + cross_w/2), cy + R_in), (cx_R, cy + R_in), BLANCO, 40)
# Líneas verticales de la cruz
cv2.line(img, (int(mid_x - cross_w/2), cy - R_in), (int(mid_x - cross_w/2), cy + R_in), BLANCO, 40)
cv2.line(img, (int(mid_x + cross_w/2), cy - R_in), (int(mid_x + cross_w/2), cy + R_in), BLANCO, 40)

# 4. LÍNEA PUNTEADA CENTRAL
draw_dashed_ellipse(img, (cx_L, cy), R_mid, 90, 270, BLANCO, 20)
draw_dashed_ellipse(img, (cx_R, cy), R_mid, -90, 90, BLANCO, 20)
for y_offset in [-R_mid, R_mid]:
    for x in range(cx_L, cx_R, 200):
        if (x // 100) % 2 == 0:
            cv2.line(img, (x, cy + y_offset), (x+100, cy + y_offset), BLANCO, 20)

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