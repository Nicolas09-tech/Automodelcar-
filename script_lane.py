#!/usr/bin/env python3
import rclpy
import time
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
import cv2
from ultralytics import YOLO
from cv_bridge import CvBridge
import os

class PilotoRebaseNode(Node):
    def __init__(self):
        super().__init__('piloto_rebase_node')

        path_seg = '/home/nicolas_rosas/proyecto_hailo/entrenamiento_final/runs/segment/runs/segment/train_optimizado7/weights/best.pt'
        self.get_logger().info("🔍 Cargando Cerebro Avanzado (Navegación + Rebase)...")
        
        if not os.path.exists(path_seg):
            self.get_logger().error(f"❌ No existe el modelo: {path_seg}")
            # Fallback a un modelo genérico si no existe el optimizado7
            path_seg = 'yolov8n-seg.pt'
        
        # 🚀 USAMOS LA RTX 4050 (CUDA) Y FUSIONAMOS CAPAS
        self.model_seg = YOLO(path_seg).to('cuda')
        self.model_seg.fuse()
        self.get_logger().info("✅ Modelo Cargado en GPU con Fusión de Capas")

        self.bridge = CvBridge()
        self.sub_cam = self.create_subscription(Image, '/camera/image_raw', self.camera_callback, 1)
        self.pub_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_vision = self.create_publisher(Image, '/camera/yolo_vision_lane', 1)
        
        # --- ESTADOS Y MEMORIA ---
        self.estado = "NORMAL" # NORMAL, ESQUIVANDO
        self.last_obstacle_time = 0
        self.last_steering = 0.0
        self.last_error = 0.0
        self.lane_lost_counter = 0
        self.max_lane_lost_frames = 20 
        self.procesando_frame = False 
        
        # ⚙️ PARÁMETROS DE COMPETICIÓN
        self.v_max = 0.45
        self.v_curva = 0.18
        self.memoria_lejos_x = 250
        self.memoria_cerca_x = 250

        # FIX: Agregando tracking de curvatura para mejor deteccion en curvas
        self.last_curvature = 0.0
        self.curvature_memory = []
        self.memoria_lejos_time = time.time()
        self.memoria_cerca_time = time.time()

    def cazar_punteada_en_franja(self, lane_mask, img_w, y_top, y_bot, frame_vis, color_caja, nombre):
        """Busca manchas amarillas (carriles) en una franja específica"""
        franja = lane_mask[y_top:y_bot, :]
        franja_uint8 = (franja > 0).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(franja_uint8, connectivity=8)

        mejor_x = None
        max_y_global = -1

        cv2.rectangle(frame_vis, (0, y_top), (img_w, y_bot), color_caja, 1)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            # FIX: Reducido umbral de area de 12 a 8 para detectar lineas mas delgadas en curvas
            if area > 8:
                cx = int(centroids[i][0])
                cy_local = int(centroids[i][1])
                cy_global = y_top + cy_local

                cv2.circle(frame_vis, (cx, cy_global), 3, (0, 255, 255), -1)

                # Buscamos la línea punteada (normalmente a la izquierda del centro en el carril derecho)
                if cx < (img_w * 0.75):
                    if cy_global > max_y_global:
                        max_y_global = cy_global
                        mejor_x = cx

        if mejor_x is not None:
            cv2.circle(frame_vis, (int(mejor_x), max_y_global), 10, color_caja, 2)
            return mejor_x
        return None

    def calcular_curvatura(self, punteada_lejos, punteada_cerca, img_w):
        """
        FIX: Nueva funcion para calcular la curvatura del camino
        Calcula la diferencia entre la linea lejana y cercana
        Valores altos indican curvas cerradas
        """
        if punteada_lejos is None or punteada_cerca is None:
            return self.last_curvature

        # Diferencia entre linea lejana y cercana indica la curvatura
        diferencia = abs(punteada_cerca - punteada_lejos)
        curvatura_actual = diferencia / img_w

        # Suavizar curvatura con memoria para evitar saltos
        self.curvature_memory.append(curvatura_actual)
        if len(self.curvature_memory) > 5:
            self.curvature_memory.pop(0)

        curvatura_suavizada = np.mean(self.curvature_memory)
        self.last_curvature = curvatura_suavizada
        return curvatura_suavizada

    def detectar_obstaculos(self, results_seg, img_w, img_h):
        """Escanea el centro del carril para detectar objetos"""
        if not results_seg[0].boxes: return False
        
        for box in results_seg[0].boxes:
            cls = int(box.cls[0])
            nombre = results_seg[0].names[cls].lower()
            
            # Si detecta algo que NO sea carril en el centro-abajo
            if "lane" not in nombre:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                # Zona de colisión: Mitad inferior y carril central/derecho
                if y2 > (img_h * 0.6) and (x1 < img_w * 0.8 and x2 > img_w * 0.3):
                    return True
        return False

    def get_lane_steering(self, results_seg, img_w, img_h, frame_vis):
        if not results_seg[0].masks:
            return self.last_steering, False, self.last_curvature
            
        lane_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        found_lane = False
        
        for i, cls_id in enumerate(results_seg[0].boxes.cls):
            if "lane" in results_seg[0].names[int(cls_id)].lower():
                mask_data = results_seg[0].masks.data[i].cpu().numpy()
                if mask_data.shape != (img_h, img_w):
                    mask_data = cv2.resize(mask_data, (img_w, img_h))
                lane_mask = np.maximum(lane_mask, (mask_data > 0.5).astype(np.uint8))
                found_lane = True
        
        if not found_lane: return self.last_steering, False, self.last_curvature

        # Radar de lineas - RADAR MEJORADO CON MEJORES RANGOS
        # FIX: Expandiendo rango de busqueda para curvas dinamicas
        punteada_lejos = self.cazar_punteada_en_franja(lane_mask, img_w, int(img_h * 0.35), int(img_h * 0.55), frame_vis, (0, 255, 255), "FAR")
        punteada_cerca = self.cazar_punteada_en_franja(lane_mask, img_w, int(img_h * 0.65), int(img_h * 0.90), frame_vis, (255, 0, 255), "NEAR")
        
        # Memoria
        tiempo_actual = time.time()
        # FIX: Mejorando memoria - limitar tiempo de uso de memoria antigua
        if punteada_lejos is None:
            # FIX: Si la memoria es muy antigua (>0.5 segundos), resetear
            if (tiempo_actual - self.memoria_lejos_time) > 0.5:
                punteada_lejos = img_w * 0.25
            else:
                punteada_lejos = self.memoria_lejos_x
        else:
            self.memoria_lejos_x = punteada_lejos
            self.memoria_lejos_time = tiempo_actual

        if punteada_cerca is None:
            if (tiempo_actual - self.memoria_cerca_time) > 0.5:
                punteada_cerca = img_w * 0.25
            else:
                punteada_cerca = self.memoria_cerca_x
        else:
            self.memoria_cerca_x = punteada_cerca
            self.memoria_cerca_time = tiempo_actual

        # 🏎️ OFFSET DINÁMICO (Lógica de Rebase)
        # FIX: Calcular curvatura del camino para adaptar comportamiento
        curvatura = self.calcular_curvatura(punteada_lejos, punteada_cerca, img_w)

        if self.estado == "ESQUIVANDO":
            # Si estamos esquivando, nos movemos MUCHO a la izquierda (-150 px de la punteada)
            offset_final = -130
            cv2.putText(frame_vis, "!!! REBASANDO OBSTACULO !!!", (img_w//4, 100), 1, 2, (0, 0, 255), 3)
        else:
            # FIX: Offset adaptativo basado en curvatura
            # En rectas (curvatura baja), mantener offset normal
            # En curvas cerradas (curvatura alta), reducir offset para seguir mejor la curva
            offset_base = 190
            offset_adaptativo = offset_base * (1.0 - (curvatura * 0.4))
            offset_final = max(100, min(offset_base, offset_adaptativo))
            
        target_lejos = punteada_lejos + offset_final
        # FIX: Ajuste dinamico del offset cercano basado en curvatura
        target_cerca = punteada_cerca + (offset_final + 20) # Abre más cerca

        # FIX: Ponderacion rebalanceada para mejor precision en curvas
        # Antes: 85% lejos, 15% cerca
        # Ahora: Variable basada en curvatura
        # En rectas: 70% lejos, 30% cerca (mas peso a lo cercano)
        # En curvas: 60% lejos, 40% cerca (aun mas peso a lo cercano)
        peso_lejos = 0.70 - (curvatura * 0.10)
        peso_cerca = 1.0 - peso_lejos

        target_final = (target_lejos * peso_lejos) + (target_cerca * peso_cerca)
        img_center_x = img_w / 2.0
        
        # Visualización zanahoria
        cv2.circle(frame_vis, (int(target_final), int(img_h*0.75)), 12, (0, 0, 255), -1)
        cv2.line(frame_vis, (int(img_center_x), img_h), (int(target_final), int(img_h*0.75)), (255, 0, 255), 3)

        # CONTROL PD
        error = img_center_x - target_final
        derivative = error - self.last_error
        self.last_error = error

        # FIX: Aumentados los parametros PD para mejor respuesta
        # Antes: kp=0.0042, kd=0.0150
        # Ahora: kp=0.010, kd=0.025 para mayor sensibilidad
        kp, kd = 0.010, 0.025
        steering_prop = (kp * error) + (kd * derivative)
        
        # Suavizado
        # FIX: REDUCIDO suavizado para respuesta mas rapida en curvas
        # Antes: 35% nuevo, 65% anterior
        # Ahora: 55% nuevo, 45% anterior - mas responsivo
        steering = (steering_prop * 0.55) + (self.last_steering * 0.45)
        self.last_steering = steering
        
        return max(-1.0, min(1.0, steering)), True, curvatura

    def camera_callback(self, msg):
        if self.procesando_frame: return
        self.procesando_frame = True 
        
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            h, w = cv_image.shape[:2]
            res_seg = self.model_seg(cv_image, conf=0.25, verbose=False)
            
            # --- MÁQUINA DE ESTADOS REBASE ---
            obstaculo = self.detectar_obstaculos(res_seg, w, h)
            if obstaculo:
                self.estado = "ESQUIVANDO"
                self.last_obstacle_time = time.time()
            elif self.estado == "ESQUIVANDO" and (time.time() - self.last_obstacle_time > 2.5):
                # Regresa a la normalidad 2.5 segundos después de no ver obstáculos
                self.estado = "NORMAL"

            frame_vis = res_seg[0].plot()
            cv2.putText(frame_vis, f"ESTADO: {self.estado}", (20, 40), 1, 1.5, (0, 255, 0), 2)

            steering, target_locked, curvatura = self.get_lane_steering(res_seg, w, h, frame_vis)

            # FIX: Debug information para monitorear curvatura
            cv2.putText(frame_vis, f"Curvatura: {curvatura:.3f}", (20, 70), 1, 1, (255, 255, 0), 2)
            
            comando = Twist()
            if not target_locked:
                self.lane_lost_counter += 1
                if self.lane_lost_counter < self.max_lane_lost_frames:
                    comando.linear.x = 0.12 
                    comando.angular.z = self.last_steering
                else:
                    comando.linear.x = 0.0 ; comando.angular.z = 0.0
            else:
                self.lane_lost_counter = 0
                self.last_steering = steering

                # FIX: VELOCIDAD DINAMICA MEJORADA basada en curvatura
                # Ahora toma en cuenta la curvatura real, no solo el steering
                factor_giro = abs(steering)
                factor_curvatura = curvatura

                # Velocidad objetivo ajustada por curvatura detectada
                v_target = self.v_max if self.estado == "NORMAL" else 0.25

                # FIX: Mejor calculo de velocidad adaptativa
                # Combina factor de giro (respuesta del steering) y curvatura (geometria del camino)
                velocidad_giro = v_target - (factor_giro * (v_target - self.v_curva) * 1.8)
                velocidad_curvatura = v_target - (factor_curvatura * (v_target - self.v_curva) * 2.5)

                # Tomar el minimo de ambas consideraciones
                velocidad = min(velocidad_giro, velocidad_curvatura)
                velocidad = max(self.v_curva, velocidad)

                comando.linear.x = velocidad
                comando.angular.z = steering

            self.pub_vel.publish(comando)
            cv2.imshow("Piloto Inteligente - Radar Rebase", frame_vis)
            cv2.waitKey(1)
                
        except Exception as e:
            self.get_logger().error(f"Error en callback: {e}")
        finally:
            self.procesando_frame = False

def main(args=None):
    rclpy.init(args=args)
    node = PilotoRebaseNode()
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