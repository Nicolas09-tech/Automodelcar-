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
from collections import deque

class PerspectiveTransformer:
    def __init__(self, w=640, h=480):
        # 📐 CALIBRACIÓN MÁS ABIERTA PARA CURVAS
        self.src = np.float32([
            [-w * 0.3, h],            # BL (Más abierto a la izquierda)
            [w * 1.3, h],             # BR (Más abierto a la derecha)
            [w * 0.85, h * 0.55],     # TR (Baja un poco el horizonte)
            [w * 0.15, h * 0.55]      # TL
        ])
        self.dst = np.float32([
            [w * 0.15, h],
            [w * 0.85, h],
            [w * 0.85, 0],
            [w * 0.15, 0]
        ])
        self.M = cv2.getPerspectiveTransform(self.src, self.dst)
        self.Minv = cv2.getPerspectiveTransform(self.dst, self.src)
        self.w, self.h = w, h

    def warp(self, img):
        return cv2.warpPerspective(img, self.M, (self.w, self.h), flags=cv2.INTER_LINEAR)

    def unwarp_points(self, pts):
        """Proyecta puntos de BEV de vuelta a la cámara normal"""
        if len(pts) == 0: return []
        pts_fmt = np.array([pts], dtype=np.float32)
        unwarped = cv2.perspectiveTransform(pts_fmt, self.Minv)
        return unwarped[0].astype(np.int32)

class PilotoRebaseNode(Node):
    def __init__(self):
        super().__init__('piloto_rebase_node')

        path_seg = '/home/nicolas_rosas/proyecto_hailo/entrenamiento_final/runs/segment/runs/segment/train_optimizado7/weights/best.pt'
        self.get_logger().info("🧪 Iniciando Radar 3D Híbrido (IA + OpenCV)...")
        
        self.model_seg = YOLO(path_seg).to('cuda')
        self.model_seg.fuse()
        
        self.bridge = CvBridge()
        self.transformer = PerspectiveTransformer()
        self.sub_cam = self.create_subscription(Image, '/camera/image_raw', self.camera_callback, 1)
        self.pub_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        
        self.estado = "NORMAL" 
        self.memoria_st = deque(maxlen=8)
        self.last_steering = 0.0
        self.last_error = 0.0
        self.kernel = np.ones((5,5), np.uint8)
        self.procesando_frame = False 
        
        # ⚙️ PARÁMETROS
        self.v_max = 0.45
        self.v_curva = 0.18
        self.kp = 0.0038
        self.kd = 0.0165
        
        # Offset por si la cámara no está perfectamente centrada en el chasis
        self.offset_camara = 0 

    def get_lane_steering_bev(self, results_seg, w, h, frame_raw, frame_vis):
        # 1. DIBUJAR EL TRAPECIO EN LA CÁMARA NORMAL
        pts_src = self.transformer.src.astype(np.int32)
        cv2.polylines(frame_vis, [pts_src], True, (0, 255, 0), 2)
        cv2.putText(frame_vis, "ZONA DE RADAR BEV", (pts_src[3][0], pts_src[3][1]-10), 1, 1, (0, 255, 0), 2)

        # 2. PROCESAR MÁSCARA DE IA (YOLO)
        lane_mask_ia = np.zeros((h, w), dtype=np.uint8)
        if results_seg[0].masks:
            for i, cls_id in enumerate(results_seg[0].boxes.cls):
                if "lane" in results_seg[0].names[int(cls_id)].lower():
                    m = results_seg[0].masks.data[i].cpu().numpy()
                    if m.shape != (h, w): m = cv2.resize(m, (w, h))
                    lane_mask_ia = np.maximum(lane_mask_ia, (m > 0.5).astype(np.uint8) * 255)
        
        # 🧠 VISIÓN TRADICIONAL DE RESPALDO (Filtro Blanco)
        gray = cv2.cvtColor(frame_raw, cv2.COLOR_BGR2GRAY)
        # Filtra colores muy claros (líneas de Gazebo). Ajusta el 200 si es necesario.
        _, mask_cv2 = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        # Borra el horizonte para no agarrar el cielo
        mask_cv2[0:int(h * 0.50), :] = 0 

        # 🔥 FUSIÓN: IA + Filtro Clásico
        mask_fusion = cv2.bitwise_or(lane_mask_ia, mask_cv2)

        # Operación morfológica (Cerrar huecos)
        kernel_close = np.ones((9, 9), np.uint8)
        mask_fusion = cv2.morphologyEx(mask_fusion, cv2.MORPH_CLOSE, kernel_close)
        
        # 🐛 DEBUG: Muestra la máscara híbrida INTACTA
        cv2.imshow("DEBUG: Mascara HIBRIDA", mask_fusion)
        
        # Mandamos la máscara fusionada al transformador
        warped_mask = self.transformer.warp(mask_fusion)
        warped_vis = self.transformer.warp(frame_raw)
        
        # 3. SCANNER INTELIGENTE
        pts_izq, pts_der, pts_cen = [], [], []
        for y in range(0, h, 20): 
            fila = warped_mask[y, :]
            idxs = np.where(fila > 0)[0]
            if len(idxs) > 0:
                x_iz, x_de = idxs[0], idxs[-1]
                ancho = x_de - x_iz
                
                # Lógica de carril completo vs línea única
                if ancho > 150: 
                    centro = (x_iz + x_de) // 2
                else:
                    if x_iz < (w / 2):
                        centro = x_iz + 170 
                    else:
                        centro = x_iz - 170 
                        
                pts_izq.append([x_iz, y])
                pts_der.append([x_de, y])
                pts_cen.append([int(centro), y])

        locked = False
        if len(pts_cen) > 2:
            target_x = pts_cen[0][0] # Toma el punto central más cercano
            error = (w / 2) - (target_x + self.offset_camara)
            derivative = error - self.last_error
            self.last_error = error
            steering = (self.kp * error) + (self.kd * derivative)
            self.memoria_st.append(steering)
            locked = True
            
            # DIBUJAR EN RADAR (BEV)
            cv2.polylines(warped_vis, [np.array(pts_izq)], False, (255, 0, 0), 2)
            cv2.polylines(warped_vis, [np.array(pts_der)], False, (0, 0, 255), 2)
            cv2.polylines(warped_vis, [np.array(pts_cen)], False, (0, 255, 255), 2)
            
            # PROYECCIÓN 3D DE VUELTA
            pts_normal_izq = self.transformer.unwarp_points(pts_izq)
            pts_normal_der = self.transformer.unwarp_points(pts_der)
            cv2.polylines(frame_vis, [pts_normal_izq], False, (255, 0, 0), 2)
            cv2.polylines(frame_vis, [pts_normal_der], False, (0, 0, 255), 2)

        else:
            # 🔥 PLANO CARTESIANO EN LA CÁMARA PRINCIPAL 🔥
            # Usamos la mask_fusion (cámara normal) en lugar de la warped_mask
            if cv2.countNonZero(mask_fusion) > 500: 
                M = cv2.moments(mask_fusion)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    # Dibujamos tu Plano Cartesiano en la cámara de YOLO (frame_vis)
                    cv2.line(frame_vis, (int(w/2), 0), (int(w/2), h), (255, 255, 255), 2)
                    cv2.line(frame_vis, (0, int(h/2)), (w, int(h/2)), (255, 255, 255), 2)
                    
                    if cx < w/2:
                        cuadrante = "IZQ"
                        color = (255, 0, 0) # Azul en OpenCV (BGR)
                    else:
                        cuadrante = "DER"
                        color = (0, 0, 255) # Rojo en OpenCV (BGR)
                        
                    error = (w / 2) - cx
                    # Multiplicador: Gira más fuerte si la mancha está en la mitad de abajo
                    multiplicador = 2.5 if cy > h/2 else 1.5 
                    
                    steering = (self.kp * error * multiplicador)
                    
                    # Todo se dibuja en la "pinche cámara" (frame_vis)
                    cv2.putText(frame_vis, f"EMERGENCIA CARTESIANA: {cuadrante}", (20, 100), 1, 2, color, 3)
                    cv2.circle(frame_vis, (cx, cy), 15, color, -1)
                    cv2.line(frame_vis, (int(w/2), h), (cx, cy), color, 4)
                    
                    self.memoria_st.append(steering)
                    locked = True
            elif len(self.memoria_st) > 0:
                steering = sum(self.memoria_st) / len(self.memoria_st)
                cv2.putText(frame_vis, "MODO MEMORIA CIEGA", (20, 100), 1, 2, (0, 255, 255), 3)
                locked = True
            else:
                steering = 0.0

        if locked:
            self.last_steering = (steering * 0.4) + (self.last_steering * 0.6)
            cv2.line(warped_vis, (int(w/2), h), (int(w/2 - self.last_steering*250), 100), (255, 0, 255), 4)

        cv2.imshow("🦅 RADAR BEV (3 LINEAS)", warped_vis)
        return max(-1.0, min(1.0, self.last_steering)), locked

    def camera_callback(self, msg):
        if self.procesando_frame: return
        self.procesando_frame = True 
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            h, w = cv_img.shape[:2]
            
            # Si en Gazebo no detecta, puedes bajar el conf=0.15 a 0.10 temporalmente
            res = self.model_seg(cv_img, conf=0.15, verbose=False)
            
            frame_vis = res[0].plot()
            steering, locked = self.get_lane_steering_bev(res, w, h, cv_img, frame_vis)
            
            cmd = Twist()
            if not locked:
                cmd.linear.x = 0.0 ; cmd.angular.z = 0.0
            else:
                v = self.v_max if abs(steering) < 0.15 else self.v_curva
                cmd.linear.x = v ; cmd.angular.z = steering

            self.pub_vel.publish(cmd)
            cv2.imshow("Vision Original YOLO", frame_vis)
            cv2.waitKey(1)
        except Exception as e:
            self.get_logger().error(f"Error Visualizacion: {e}")
        finally:
            self.procesando_frame = False

def main(args=None):
    rclpy.init(args=args)
    node = PilotoRebaseNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__': main()