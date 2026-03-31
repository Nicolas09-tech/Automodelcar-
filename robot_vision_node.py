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

class DualVisionNode(Node):
    def __init__(self):
        super().__init__('dual_vision_node')
        
        import os
        # Path Det (Detección Stop)
        path_det = '/home/nicolas_rosas/proyecto_hailo/MODELO IA/runs/detect/AutoModelCar_TMR/cerebro_obstaculos/weights/best.pt'
        # Path Seg (Segmentación Carril) - Usamos la ruta más confiable encontrada por find
        path_seg = '/home/nicolas_rosas/proyecto_hailo/entrenamiento_final/runs/segment/runs/segment/train_optimizado/weights/best.pt'
        
        self.get_logger().info("🔍 Verificando archivos de IA...")
        self.model_det = None
        self.model_seg = None
        
        try:
            if not os.path.exists(path_det):
                self.get_logger().error(f"❌ No existe el modelo de Detección en: {path_det}")
            else:
                self.model_det = YOLO(path_det).to('cpu')
                self.get_logger().info("✅ Modelo DETECCION Cargado")

            if not os.path.exists(path_seg):
                self.get_logger().error(f"❌ No existe el modelo de Segmentación en: {path_seg}")
            else:
                self.model_seg = YOLO(path_seg).to('cpu')
                self.get_logger().info("✅ Modelo SEGMENTACION Cargado")
        except Exception as e:
            self.get_logger().error(f"❌ ERROR durante la carga de pesos: {e}")
        
        self.bridge = CvBridge()
        
        # 2. CONEXIONES ROS
        self.sub_cam = self.create_subscription(Image, '/camera/image_raw', self.camera_callback, 10)
        self.pub_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_vision = self.create_publisher(Image, '/camera/yolo_vision', 10)
        
        # Variables de estado
        self.is_waiting_at_stop = False
        self.stop_timer_start = 0
        self.stop_cooldown_until = 0
        self.last_steering = 0.0
        
        self.get_logger().info("🔥 IA DUAL conectada y lista...")

    def get_lane_steering(self, results_seg, img_w, img_h):
        """Calcula el error de dirección basado en la máscara de carril"""
        if not results_seg[0].masks:
            return self.last_steering * 0.8 # Sin carril, suavizamos el giro anterior
            
        # Combinamos todas las máscaras que correspondan a la clase 'lane' (id 0)
        full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        found_lane = False
        
        for i, cls_id in enumerate(results_seg[0].boxes.cls):
            # Verificamos si la clase es 'lane' o 'road' (ambas sirven para no salirse)
            nombre_clase = results_seg[0].names[int(cls_id)].lower()
            if "lane" in nombre_clase or "road" in nombre_clase:
                mask_data = results_seg[0].masks.data[i].cpu().numpy()
                if mask_data.shape != (img_h, img_w):
                    mask_data = cv2.resize(mask_data, (img_w, img_h))
                full_mask = np.maximum(full_mask, (mask_data > 0.5).astype(np.uint8))
                found_lane = True
        
        if not found_lane:
            return self.last_steering * 0.8
        
        # ROI: Franja inferior de la imagen (camino próximo)
        roi_start, roi_end = int(img_h * 0.65), int(img_h * 0.95)
        roi = full_mask[roi_start:roi_end, :]
        
        # Encontrar centro de masa horizontal de los píxeles del carril
        column_indices = np.where(roi > 0)[1]
        if len(column_indices) == 0:
            return self.last_steering * 0.8
            
        lane_center_x = np.mean(column_indices)
        img_center_x = img_w / 2.0
        
        # Steering (Kp negativo: si el carril está a la derecha, giramos a la derecha/negativo)
        error = lane_center_x - img_center_x
        # Aumentamos Kp a 0.008 para respuesta estable (Ajustado post-fix bridge)
        steering = -0.008 * error 
        
        # Limitar giro máximo para evitar trompos
        steering = max(-1.0, min(1.0, steering))
        
        self.get_logger().info(f"📍 Lane Error: {error:.1f} | Steering: {steering:.2f}")
        return steering

    def camera_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            h, w, _ = cv_image.shape
        except Exception as e:
            self.get_logger().error(f"Error imagen: {e}")
            return
        
        ahora = time.time()
        comando = Twist()

        # 1. ESTADO DE ESPERA (STOP)
        if self.is_waiting_at_stop:
            t = ahora - self.stop_timer_start
            if t < 10.0:
                self.get_logger().info(f"⏳ ESPERANDO: {10.0-t:.1f}s", once=False)
                self.pub_vel.publish(Twist()) # Freno total
                return
            else:
                self.is_waiting_at_stop = False
                self.stop_cooldown_until = ahora + 6.0

        # 2. INFERENCIA DUAL (Detección + Segmentación)
        res_det = self.model_det(cv_image, conf=0.5, verbose=False)
        res_seg = self.model_seg(cv_image, conf=0.4, verbose=False)
        
        # Dibujar resultados para el usuario (Mezclamos visualmente)
        frame_vis = res_seg[0].plot() # Fondo con segmentación
        # Pintar cajas de detección encima
        for b in res_det[0].boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"{self.model_det.names[int(b.cls[0])]}"
            cv2.putText(frame_vis, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

        # 3. LÓGICA DE FRENADO (STOP)
        stop_cerca = False
        for box in res_det[0].boxes:
            if "stop" in self.model_det.names[int(box.cls[0])].lower():
                box_h = float(box.xyxy[0][3] - box.xyxy[0][1])
                if (box_h / h) > 0.18 and ahora > self.stop_cooldown_until:
                    self.is_waiting_at_stop = True
                    self.stop_timer_start = ahora
                    self.get_logger().warning("🛑 ¡STOP DETECTADO! Frenando 10 segundos...")
                    self.pub_vel.publish(Twist())
                    return
                stop_cerca = True

        # 4. DIRECCIÓN (Lane Keeping)
        steering = self.get_lane_steering(res_seg, w, h)
        self.last_steering = steering
        
        # 5. INTEGRACIÓN FINAL
        comando.linear.x = 0.25 if not stop_cerca else 0.15 # Reducir si hay señal a la vista
        comando.angular.z = steering
        
        self.pub_vel.publish(comando)
        self.mostrar_video(frame_vis)

    def mostrar_video(self, frame):
        try:
            self.pub_vision.publish(self.bridge.cv2_to_imgmsg(frame, "bgr8"))
        except:
            pass

def main(args=None):
    rclpy.init(args=args)
    node = DualVisionNode()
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