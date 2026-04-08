#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
import cv2
from ultralytics import YOLO
from cv_bridge import CvBridge
import os
import time

class StopSimpleNode(Node):
    def __init__(self):
        super().__init__('stop_simple_node')

        path_det = '/home/nicolas_rosas/proyecto_hailo/entrenamiento_final/runs/detect/runs/detect/train_optimizado/weights/best.pt'
        self.get_logger().info("🚀 Detector Simple Activado. Solo frena si VE el Stop.")
        
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model_det = YOLO(path_det).to(device)
        self.model_det.fuse()
        
        self.bridge = CvBridge()
        self.pub_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.sub_cam = self.create_subscription(Image, '/camera/image_raw', self.camera_callback, 1)

        # ⚙️ CONFIGURACIÓN DE PARADA PRECISA (V2)
        self.is_waiting = False
        self.stop_start_time = 0.0
        self.wait_duration = 5.0        # 5 segundos exactos
        self.cooldown_duration = 10.0   # Segundos de inmunidad tras reanudar
        self.cooldown_until = 0.0   
        self.objs_count = 0             # Conteo de semáforos/carros pasados
        self.v_avance = 0.20 

    def camera_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            h, w = frame.shape[:2]
            ahora = time.time()

            # 1. ESTADO DE ESPERA (STOP ACTUAL)
            if self.is_waiting:
                self.pub_vel.publish(Twist()) 
                restante = self.wait_duration - (ahora - self.stop_start_time)
                if restante > 0:
                    cv2.rectangle(frame, (w//4, h//3), (3*w//4, 2*h//3), (0,0,0), -1)
                    cv2.putText(frame, "ALTO TOTAL", (w//4+20, h//2-20), 2, 1.0, (0,0,255), 3)
                    cv2.putText(frame, f"RESTA: {restante:.1f}s", (w//4+40, h//2+30), 2, 0.8, (255,255,255), 2)
                    cv2.imshow("DETECTOR PRO", frame)
                    cv2.waitKey(1)
                    return
                else:
                    self.is_waiting = False
                    self.cooldown_until = ahora + self.cooldown_duration
                    self.get_logger().info(f"🟢 Avanzando (Total Superados: {self.objs_count})")
                    return

            # 2. ESCÁNER DE OBSTÁCULOS (Model: STOP, CARROS)
            res = self.model_det(frame, conf=0.55, verbose=False)
            
            for box in res[0].boxes:
                label = self.model_det.names[int(box.cls[0])].lower()
                
                # Detectamos tanto STOP como CARROS
                if "stop" in label or "carro" in label:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    current_h = (y2 - y1) / h
                    
                    # Filtros de ruido para evitar detecciones lejanas o falsas
                    if y2 < (h * 0.40): continue 
                    if current_h < 0.07: continue

                    # Dibujar BBox
                    color = (0, 255, 255) # AMARILLO (Visto)
                    
                    # Umbral de frenado (Calibrado para ~10cm de distancia)
                    # El stop suele ser más pequeño que el frente de un carro
                    umbral_freno = 0.18 if "stop" in label else 0.22 

                    if current_h > umbral_freno:
                        color = (0, 0, 255) # ROJO (Frenando)
                        if ahora > self.cooldown_until:
                            self.is_waiting = True
                            self.stop_start_time = ahora
                            self.objs_count += 1
                            self.get_logger().warning(f"🛑 DETENIDO POR {label.upper()} (#{self.objs_count})")
                            for _ in range(20): self.pub_vel.publish(Twist()) # Freno de motor
                            return

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(frame, f"{label.upper()} H:{current_h:.2f}", (x1, y1-10), 0, 0.7, color, 2)

            # 3. CONTROL DE AVANCE NORMAL
            cmd = Twist()
            cmd.linear.x = self.v_avance
            self.pub_vel.publish(cmd)
            
            # HUD Superior
            cv2.rectangle(frame, (0,0), (w, 50), (40, 40, 40), -1)
            cv2.putText(frame, f"HISTORIAL: {self.objs_count} PASADOS", (20, 33), 0, 0.7, (255, 255, 255), 2)
            
            status_color = (0, 255, 0) if ahora > self.cooldown_until else (0, 255, 255)
            status_text = "READY" if ahora > self.cooldown_until else "COOLDOWN (SAFE)"
            cv2.putText(frame, f"STATUS: {status_text}", (300, 33), 0, 0.6, status_color, 2)
                
            cv2.imshow("DETECTOR PRO", frame)
            cv2.waitKey(1)

        except Exception as e:
            self.get_logger().error(f"Error: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = StopSimpleNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__':
    main()
