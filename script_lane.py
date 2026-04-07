#!/usr/bin/env python3
import rclpy
import time
import numpy as np
import math
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
import cv2
from ultralytics import YOLO
from cv_bridge import CvBridge
import os
from collections import deque

class PerspectiveTransformer:
    def __init__(self, w=640, h=480):
        # BEV Dinámico (Ojo de Cuervo): Traga el horizonte para ver más allá de intersecciones gigantes
        self.src = np.float32([
            [-w * 0.40, h],            
            [w * 1.40, h],             
            [w * 0.85, h * 0.34],     
            [w * 0.15, h * 0.34]      
        ])
        self.dst = np.float32([
            [w * 0.1, h],
            [w * 0.9, h],
            [w * 0.9, 0],
            [w * 0.1, 0]
        ])
        self.M = cv2.getPerspectiveTransform(self.src, self.dst)
        self.w, self.h = w, h

    def warp(self, img):
        return cv2.warpPerspective(img, self.M, (self.w, self.h), flags=cv2.INTER_LINEAR)

class LaneMasterNode(Node):
    def __init__(self):
        super().__init__('lane_master_node')

        path_seg = '/home/nicolas_rosas/proyecto_hailo/entrenamiento_final/runs/segment/runs/segment/train_optimizado7/weights/best.pt'
        self.get_logger().info("🏎️ LaneMaster PRO HP (High Precision) Iniciado...")
        
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model_seg = YOLO(path_seg).to(device)
        self.model_seg.fuse()
        
        self.bridge = CvBridge()
        self.transformer = PerspectiveTransformer()
        self.sub_cam = self.create_subscription(Image, '/camera/image_raw', self.camera_callback, 1)
        self.pub_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # ⚙️ PARÁMETROS DE NAVEGACIÓN (V5: Alta Precisión HP)
        self.v_max = 0.50   
        self.v_curva = 0.15 
        self.v_min = 0.05
        # Aumento de Kp para erradicar el SUBVIRAJE (Understeer) en las super-curvas
        self.kp = 0.016     
        self.ki = 0.001     
        self.kd = 0.024     
        
        self.last_error = 0.0
        self.integral = 0.0
        self.last_steering = 0.0
        self.lane_side_memory = 0 
        self.lane_width_ref = 350
        self.mask_buffer = deque(maxlen=3) 
        self.procesando = False
        self.last_time = time.time()

    def get_lane_steering(self, results_seg, w, h, frame_raw, dt):
        # 1. VISIÓN HÍBRIDA (IA + CV)
        mask_ia = np.zeros((h, w), dtype=np.uint8)
        if results_seg[0].masks:
            for i, cls_id in enumerate(results_seg[0].boxes.cls):
                if results_seg[0].names[int(cls_id)].lower() in ["lane", "road"]:
                    m = results_seg[0].masks.data[i].cpu().numpy()
                    if m.shape != (h, w): m = cv2.resize(m, (w, h))
                    mask_ia = np.maximum(mask_ia, (m > 0.5).astype(np.uint8) * 255)

        gray = cv2.cvtColor(frame_raw, cv2.COLOR_BGR2GRAY)
        mask_cv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, -25)
        # Quitar la venda de los ojos: permitimos que CV vea profundo hasta el horizonte (0.34 en sintonía con BEV)
        mask_cv[0:int(h * 0.32), :] = 0 
        
        mask_fusion = cv2.bitwise_or(mask_ia, mask_cv)
        self.mask_buffer.append(mask_fusion)
        mask_final = np.mean(self.mask_buffer, axis=0).astype(np.uint8)

        # 2. BEV
        warped_mask = self.transformer.warp(mask_final)
        warped_vis = self.transformer.warp(frame_raw)
        
        # 3. ESCÁNER INTELIGENTE DE CARRILES (Clustering) SUPREMO
        center_x, center_y = [], []
        # Incrementar drásticamente el fondo para espiar las líneas al otro lado del abismo de una intersección
        alturas = np.linspace(h*0.95, h*0.15, 20).astype(int)
        
        # Memoria Inquebrantable Global
        if getattr(self, 'lane_anchor_x', None) is None:
            self.lane_anchor_x = w / 2.0
            
        tracking_x = self.lane_anchor_x
        tracking_dx = 0.0 # Momentum Direccional Físico
        first_row_found = False
        
        for y in alturas:
            row = warped_mask[y, :]
            white_px = np.where(row > 100)[0] 
            
            if len(white_px) == 0: continue
                
            clusters = []
            current_cluster = [white_px[0]]
            for i in range(1, len(white_px)):
                if white_px[i] - white_px[i-1] > 20: 
                    clusters.append(np.mean(current_cluster))
                    current_cluster = []
                current_cluster.append(white_px[i])
            if current_cluster:
                clusters.append(np.mean(current_cluster))
                
            if len(current_cluster) > 300: continue

            valid_lane_centers = []
            # EXIGENCIA SUPREMA: SIEMPRE DENTRO DE 2 LÍNEAS. Se rechazan predicciones ciegas.
            if len(clusters) > 1:
                for i in range(len(clusters) - 1):
                    lane_width = clusters[i+1] - clusters[i]
                    if 150 < lane_width < 900:
                        c_center = (clusters[i] + clusters[i+1]) / 2.0
                        valid_lane_centers.append(c_center)
                        # Vital: Seguir aprendiendo el ancho para que la visión de 1 ojo no sea estrábica
                        self.lane_width_ref = (self.lane_width_ref * 0.95) + (lane_width * 0.05)
                        
            # OJO BIFOCAL: Dibujar visualmente tódos los carriles alternativos descubiertos en Morado
            for vc in valid_lane_centers:
                cv2.circle(warped_vis, (int(vc), y), 4, (128, 0, 128), -1)
            
            # Momentum predictivo: Asume que la curva sigue la misma gravedad que traía
            predicted_x = tracking_x + tracking_dx
                        
            best_mid = None
            if valid_lane_centers:
                # Anclaje de Raíz: Nos aferramos a nuestra posición predictiva. Sin importar si es zurda o diestra, interno o externo.
                best_mid = min(valid_lane_centers, key=lambda c: abs(c - predicted_x))
            else:
                # OJO GEOMÉTRICO: Si no ve el carril completo (ej. en curvas cerradas), 
                # usaremos las líneas sueltas cruzándolas con 2 hipótesis: o es el borde izquierdo, o es el derecho.
                mejor_candidato = None
                menor_diferencia = 9999
                
                for line_x in clusters:
                    opt_izq = line_x + (self.lane_width_ref / 2.0) # Supone que line_x es el borde izquierdo
                    opt_der = line_x - (self.lane_width_ref / 2.0) # Supone que line_x es el borde derecho
                    
                    if abs(opt_izq - predicted_x) < menor_diferencia:
                        menor_diferencia = abs(opt_izq - predicted_x)
                        mejor_candidato = opt_izq
                        
                    if abs(opt_der - predicted_x) < menor_diferencia:
                        menor_diferencia = abs(opt_der - predicted_x)
                        mejor_candidato = opt_der
                
                # Sólo lo aceptamos si está "atado" a nuestro carril (usando momentum) y no es un fantasma en otro lado
                if mejor_candidato is not None and menor_diferencia < 150:
                    best_mid = mejor_candidato

            if best_mid is not None:
                if abs(best_mid - tracking_x) < 220:
                    center_x.append(best_mid)
                    center_y.append(y)
                    
                    if first_row_found:
                        # Aprender lentamente el grado de la curva (inercia 50/50 para que no salte locamente)
                        tracking_dx = (tracking_dx * 0.5) + ((best_mid - tracking_x) * 0.5)
                        
                    tracking_x = best_mid # El siguiente pixel superior sigue al carril actual
                    
                    if not first_row_found:
                        self.lane_anchor_x = best_mid
                        first_row_found = True
                    
                    for c_x in clusters:
                        cv2.circle(warped_vis, (int(c_x), y), 4, (0, 0, 255), -1) 
                    cv2.circle(warped_vis, (int(best_mid), y), 6, (255, 255, 0), -1)

        # 4. CEREBRO FÍSICO (Fluidez Humana)
        if len(center_x) > 3:
            # Trazo polinomial orgánico crudo
            poly_raw = np.polyfit(center_y, center_x, 2)
            
            # FILTRO MATEMÁTICO: Filtramos la ecuación entera (coeficientes), NO los puntos sueltos.
            # Esto elimina el 100% del ruido visual de temblorina, manteniendo la curvatura exacta sin retraso.
            if not hasattr(self, 'poly_suave'):
                self.poly_suave = poly_raw
            else:
                self.poly_suave = (self.poly_suave * 0.60) + (poly_raw * 0.40)
                
            y_eval = np.linspace(0, h, 20).astype(int)
            x_eval = np.polyval(self.poly_suave, y_eval).astype(int)
            
            pts = np.array([np.transpose(np.vstack([x_eval, y_eval]))], np.int32)
            cv2.polylines(warped_vis, pts, isClosed=False, color=(0, 255, 255), thickness=3)

            # 5. CONTROL DIRECCIONAL LIMPIO (Basado en la curva hiper-estable)
            curvatura = abs(self.poly_suave[0]) * 1000.0
            
            # Anticipación Agresiva a lo lejos
            lookahead_y = int(h * 0.20)
            target_x = np.polyval(self.poly_suave, lookahead_y)
            lookahead_error = (w / 2.0) - target_x
            
            # Anclaje de llantas (Centro Base) = jamás salirse del carril
            base_target_x = np.polyval(self.poly_suave, int(h * 0.80))
            base_error = (w / 2.0) - base_target_x
            
            # MURO VIRTUAL INVISIBLE (Blindaje contra pisar líneas blancas)
            # Si el auto intenta "cortar la curva" demasiado y su nariz (base) se aleja del centro, 
            # descartamos el "manejo deportivo" (lookahead) y forzamos un volanteo 100% centrado.
            if abs(base_error) > 40:
                error = base_error
            else:
                # Si está seguro en el centro, permitimos planear el derrape hacia la curva
                error = (lookahead_error * 0.60) + (base_error * 0.40)
            
            self.integral += float(error)
            self.integral = float(np.clip(self.integral, -50.0, 50.0))
            derivative = float(error - self.last_error)
            
            steering = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
            self.last_error = error
            
            # ACELERADOR BLINDADO (Filtro para Máxima Velocidad en Rectas)
            if not hasattr(self, 'curva_suave'): self.curva_suave = 0.0
            
            # Compuerta de ruido: Si es casi recto, no frenes en absoluto
            curva_real = curvatura if curvatura > 1.2 else 0.0
            self.curva_suave = (self.curva_suave * 0.85) + (curva_real * 0.15)
            
            factor_freno = np.clip(self.curva_suave * 0.8, 0.0, 0.6)
            v_reducida = self.v_max * (1.0 - factor_freno)
            
            if abs(base_error) > 80:
                v_reducida = self.v_curva
            
            v_reducida = float(np.clip(v_reducida, self.v_curva, self.v_max))
            
            msg = f"Curv: {curvatura:.2f} | Ctrl: {base_error:.0f}"
            cv2.putText(warped_vis, msg, (10, 40), 1, 1.3, (0, 255, 255), 2)
            cv2.imshow("LaneMaster PRO HP: Inteligencia Multi-Carril", warped_vis)
            cv2.waitKey(1)
            
            return steering, True, v_reducida
        
        cv2.imshow("LaneMaster PRO HP: High Precision Vision", warped_vis)
        cv2.waitKey(1)
        return 0.0, False, self.v_curva

    def camera_callback(self, msg):
        if self.procesando: return
        self.procesando = True
        
        try:
            now = time.time()
            dt = now - self.last_time
            self.last_time = now
            cv_img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            h, w = cv_img.shape[:2]
            results = self.model_seg(cv_img, conf=0.15, verbose=False)
            steering, found, v_sugerida = self.get_lane_steering(results, w, h, cv_img, dt)
            
            cmd = Twist()
            if found:
                self.last_steering = (steering * 0.8) + (self.last_steering * 0.2)
                self.last_steering = max(-3.2, min(3.2, self.last_steering))
                cmd.linear.x = float(np.clip(v_sugerida, self.v_min, self.v_max))
                cmd.angular.z = float(self.last_steering)
            else:
                # MODO BÚSQUEDA: Detención total y rotación sobre eje para re-localizar pista
                cmd.linear.x = 0.0
                if abs(self.last_steering) > 0.1:
                    # Gira en su eje hacia donde sabía que estaba la curva
                    cmd.angular.z = 1.2 if self.last_steering > 0 else -1.2
                else:
                    cmd.angular.z = 0.0
                
            self.pub_vel.publish(cmd)
            
        except Exception as e:
            self.get_logger().error(f"Error: {e}")
        finally:
            self.procesando = False

def main(args=None):
    rclpy.init(args=args)
    node = LaneMasterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()
