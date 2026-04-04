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
        # BEV Dinámico: Ampliado para una visión periférica total
        self.src = np.float32([
            [-w * 0.40, h],            
            [w * 1.40, h],             
            [w * 0.85, h * 0.50],     
            [w * 0.15, h * 0.50]      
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
        self.kp = 0.010     # Menor Kp porque el Polinomio es más estable
        self.ki = 0.001     
        self.kd = 0.018     
        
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
        mask_cv[0:int(h * 0.50), :] = 0 
        
        mask_fusion = cv2.bitwise_or(mask_ia, mask_cv)
        self.mask_buffer.append(mask_fusion)
        mask_final = np.mean(self.mask_buffer, axis=0).astype(np.uint8)

        # 2. BEV
        warped_mask = self.transformer.warp(mask_final)
        warped_vis = self.transformer.warp(frame_raw)
        
        # 3. ESCANEO DENSO (10 Alturas)
        center_x, center_y = [], []
        alturas = np.linspace(h*0.9, h*0.2, 10).astype(int)
        
        for y in alturas:
            row = warped_mask[y, :]
            white_px = np.where(row > 100)[0] 
            if len(white_px) > 10:
                mid = (white_px[0] + white_px[-1]) / 2
                center_x.append(mid); center_y.append(y)
                cv2.circle(warped_vis, (int(mid), y), 4, (255, 255, 0), -1)
                self.lane_side_memory = 0
            elif len(white_px) > 2:
                edge = white_px[0]
                mid = edge + (self.lane_width_ref/2 if edge < w/2 else -self.lane_width_ref/2)
                center_x.append(mid); center_y.append(y)
                self.lane_side_memory = -1 if edge < w/2 else 1

        # 4. CEREBRO MATEMÁTICO (Ajuste Polinomial)
        if len(center_x) > 3:
            poly = np.polyfit(center_y, center_x, 2)
            
            # Dibujar ruta ideal amarilla
            y_eval = np.linspace(0, h, 20).astype(int)
            x_eval = np.polyval(poly, y_eval).astype(int)
            pts = np.array([np.transpose(np.vstack([x_eval, y_eval]))], np.int32)
            cv2.polylines(warped_vis, pts, isClosed=False, color=(0, 255, 255), thickness=3)

            # 5. CONTROL HP
            curvatura = abs(poly[0]) * 1000.0
            curve_factor = float(np.clip(curvatura / 0.12, 0.0, 1.0))
            lookahead_ratio = 0.45 + (0.25 * curve_factor)
            target_x = float(np.polyval(poly, h * lookahead_ratio))
            error = (w / 2.0) - target_x

            dt_safe = max(1e-3, float(dt))
            self.integral += error * dt_safe
            self.integral = max(-50.0, min(50.0, self.integral))
            derivative = (error - self.last_error) / dt_safe
            steering = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

            steering *= (1.0 + (0.8 * curve_factor))
            self.last_error = error
            v_base = self.v_max * (1.0 - (0.80 * curve_factor))
            steer_factor = float(np.clip(abs(steering) / 3.2, 0.0, 1.0))
            v_reducida = v_base * (1.0 - (0.55 * steer_factor))
            v_reducida = float(np.clip(v_reducida, self.v_min, self.v_max))
            
            cv2.putText(warped_vis, f"CURVATURA: {curvatura:.3f}", (10, 40), 1, 1.2, (0, 255, 255), 2)
            cv2.imshow("LaneMaster PRO HP: High Precision Vision", warped_vis)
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
                cmd.linear.x = self.v_min
                if self.lane_side_memory != 0:
                    cmd.angular.z = -2.0 * self.lane_side_memory
                else:
                    cmd.angular.z = self.last_steering * 0.5
                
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
