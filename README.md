# 🏎️ Proyecto VisionPilot 1:10 (Autónomo TMR) 🦾

Bienvenido al sistema de control autónomo de alto desempeño para vehículos a escala 1:10. Este proyecto integra **Percepción Híbrida** mediante YOLOv8 y lógica de control en ROS 2 Jazzy, diseñado para navegar en circuitos complejos de la TMR.

---

## 🦅 Arquitectura del Sistema

El sistema utiliza una arquitectura dual de percepción para gestionar la navegación y la seguridad simultáneamente:

```mermaid
graph TD
    A[Cámara /camera/image_raw] --> B{Inferencia IA YOLOv8}
    B -->|Segmentación| C[Lane Following Logic]
    B -->|Detección| D[Stop Sign Logic]
    C --> E[Control PID de Dirección]
    D --> F[Gestor de Frenado 10s]
    E --> G[Publicador /cmd_vel]
    F --> G
```

### 1. Navegación (Lane Following) 🧠
Módulo que utiliza segmentación de carril para calcular el error de trayectoria.
- **Bird's Eye View (BEV)**: Transforma la vista frontal en una vista cenital para un cálculo preciso del centro del carril.
- **Control Proporcional-Derivativo (PD)**: Ajusta el volante (`angular.z`) con suavidad y precisión.

### 2. Seguridad (Stop Detection) 🛑
Módulo de detección de señales de tránsito que implementa el reglamento de la TMR.
- **Detección por Proximidad**: Mide el tamaño relativo de la señal "Alto" para frenar a ~15cm.
- **Temporizador de Alto**: Frenado absoluto garantizado por 10 segundos antes de reanudar la marcha.

---

## 🛠️ Requisitos e Instalación

### 📋 Requisitos Previos
- **Ubuntu 24.04** + **ROS 2 Jazzy Jalisco**.
- **Gazebo Harmonic** (GZ Sim 8).
- **Python 3.12** dentro de un entorno virtual.

### 📦 Configuración del Entorno (Directo y Seguro)
```bash
# 1. Clonar (si aplica) y entrar al workspace
cd ~/proyecto_hailo

# 2. Crear venv con acceso a librerías de sistema (VITAL para ROS 2)
python3 -m venv venv --system-site-packages
source venv/bin/activate

# 3. Instalar dependencias IA + Visión
pip install -r requirements.txt

# 4. Instalar dependencias nativas de ROS 2 Jazzy (Simulación + Vision)
sudo apt update
sudo apt install ros-jazzy-cv-bridge ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge
```

---

## ⚡ Instalación Rápida (One-Liner)
Si tienes prisa, copia y pega esto:
```bash
python3 -m venv venv --system-site-packages && source venv/bin/activate && pip install -r requirements.txt && sudo apt install -y ros-jazzy-cv-bridge ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge && cd ros2_ws && colcon build --packages-select auto_model_car_sim
```

---

## 🔍 Verificación Previa (Checklist de Pesos)
Antes de correr el piloto, asegúrese de que los modelos de IA estén en estas rutas:
- `/MODELO IA/runs/detect/.../best.pt` (Detección de Stop)
- `/entrenamiento_final/runs/segment/.../best.pt` (Segmentación de Carril)

---

## 🚀 Guía de Ejecución

### 🛰️ 1. Lanzar Simulación (Gazebo)
```bash
source /opt/ros/jazzy/setup.bash
cd ~/proyecto_hailo/ros2_ws
source install/setup.bash

# Lanzar pista TMR
LIBGL_ALWAYS_SOFTWARE=1 ros2 launch auto_model_car_sim simular.launch.py
```

### 🏎️ 2. Lanzar Piloto Autónomo
En una terminal nueva:
```bash
source venv/bin/activate
# Para seguimiento de carril con BEV:
python3 script_lane.py

# O para el sistema unificado (si aplica):
# python3 robot_vision_node.py
```

---

## ⚙️ Calibración y Tuning

Puedes ajustar el comportamiento del vehículo modificando los parámetros en `script_lane.py`:

| Parámetro | Descripción | Valor Ideal |
| :--- | :--- | :--- |
| `v_max` | Velocidad crucero en rectas | `0.45` |
| `v_curva` | Velocidad mínima en giros | `0.18` |
| `kp` | Sensibilidad del volante | `0.0038` |
| `kd` | Estabilidad (Damping) | `0.0165` |

> [!TIP]
> **Modo Emergencia:** Si el carro pierde el carril, el sistema entra en "Modo Cartesiano", guiándose por el centro de masa de la última visión para evitar colisiones.

---

## 🏁 Créditos
Desarrollado para el equipo de **Automodelcar TMR**. Integración de modelos YOLOv8 entrenados específicamente para detección de pista y señalamientos.

> [!IMPORTANT]
> Asegúrese de que las rutas de los modelos `.pt` en los scripts apunten correctamente a las carpetas `entrenamiento_final` y `MODELO IA`.
