#!/usr/bin/env python3
import rclpy
import time
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
import cv2
from ultralytics import YOLO
from cv_bridge import CvBridge

class StopAbsolutoNode(Node):
    def __init__(self):
        super().__init__('stop_absoluto_node')
        import os

        # SOLO USAMOS EL MODELO DE DETECCIÓN (Obstáculos / Stop)
        path_det = '/home/nicolas_rosas/proyecto_hailo/MODELO IA/runs/detect/AutoModelCar_TMR/cerebro_obstaculos/weights/best.pt'

        self.get_logger().info("🔍 Cargando cerebro SOLO para Detección de Stop...")
        
        if not os.path.exists(path_det):
            self.get_logger().error(f"❌ No existe el modelo en: {path_det}")
        else:
            self.model_det = YOLO(path_det).to('cpu')
            self.get_logger().info("✅ Modelo DETECCION Cargado al 100%")

        self.bridge = CvBridge()
        
        # Conexiones ROS
        self.sub_cam = self.create_subscription(Image, '/camera/image_raw', self.camera_callback, 10)
        self.pub_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_vision = self.create_publisher(Image, '/camera/yolo_vision', 10)
        
        # Variables de estado
        self.is_waiting_at_stop = False
        self.stop_timer_start = 0
        self.stop_cooldown_until = 0
        
        self.get_logger().info("🔥 IA conectada. ¡Avanzando recto a 0.2 m/s y respetando altos!")

    def camera_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            h, w, _ = cv_image.shape
        except Exception as e:
            self.get_logger().error(f"Error imagen: {e}")
            return
        
        ahora = time.time()

        # 1. ESTADO DE ESPERA (STOP TOTAL ABSOLUTO POR 10 SEGUNDOS)
        if self.is_waiting_at_stop:
            t = ahora - self.stop_timer_start
            if t < 10.0:
                self.get_logger().info(f"⏳ ALTO TOTAL ABSOLUTO: Esperando {10.0-t:.1f}s")
                
                # Freno de mano bien puesto: 0.0 absoluto
                freno = Twist()
                freno.linear.x = 0.0
                freno.angular.z = 0.0
                self.pub_vel.publish(freno)
                return # No procesamos visión ni avanzamos mientras esperamos
            else:
                self.get_logger().info("🟢 AVANZANDO...")
                self.is_waiting_at_stop = False
                self.stop_cooldown_until = ahora + 4.0 # 4 segundos de inmunidad para cruzar

        # 2. INFERENCIA (Detección de YOLO con confianza segura)
        res_det = self.model_det(cv_image, conf=0.4, verbose=False)
        frame_vis = cv_image.copy()
        
        # Dibujar cajas y buscar el Stop
        for box in res_det[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            label_name = self.model_det.names[int(box.cls[0])].lower()
            cv2.putText(frame_vis, label_name, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

            if "alto" in label_name or "stop" in label_name:
                box_h = float(y2 - y1)
                altura_relativa = box_h / h
                
                # AQUÍ ESTÁ LA CLAVE: Bajé el umbral a 0.15 (15% de la pantalla).
                # Ya no se le va a escapar antes de salir de la cámara.
                if altura_relativa > 0.15 and ahora > self.stop_cooldown_until:
                    self.is_waiting_at_stop = True
                    self.stop_timer_start = ahora
                    self.get_logger().warning(f"🛑 ¡STOP DETECTADO! CLAVANDO FRENOS 10s")
                    
                    # Mandar comando de freno Inmediato
                    freno_inmediato = Twist()
                    freno_inmediato.linear.x = 0.0
                    freno_inmediato.angular.z = 0.0
                    self.pub_vel.publish(freno_inmediato)
                    
                    self.mostrar_video(frame_vis)
                    return

        # 3. CONTROL DE MOVIMIENTO (Avanzar derecho como tren)
        comando_avanzar = Twist()
        comando_avanzar.linear.x = 0.2  # Velocidad constante
        comando_avanzar.angular.z = 0.0 # Cero giros
        self.pub_vel.publish(comando_avanzar)
            
        self.mostrar_video(frame_vis)

    def mostrar_video(self, frame):
        try:
            cv2.imshow("Vision: Solo Stop", frame)
            cv2.waitKey(1)
            self.pub_vision.publish(self.bridge.cv2_to_imgmsg(frame, "bgr8"))
        except:
            pass

def main(args=None):
    rclpy.init(args=args)
    node = StopAbsolutoNode()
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