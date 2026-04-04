# Análisis de Control (Dirección/Velocidad) y Fixes Aplicados

Este documento resume los archivos principales que controlan el movimiento del carro, los problemas encontrados relacionados con “se sale en curvas / no gira correctamente” y las modificaciones aplicadas.

## Archivos principales revisados

- Control de carril (dirección + velocidad): [script_lane.py](file:///d:/Projects/Automodelcar-/script_lane.py)
- Detección de STOP (seguridad): [script_stop.py](file:///d:/Projects/Automodelcar-/script_stop.py)
- Lanzamiento de simulación y puente ROS↔Gazebo: [simular.launch.py](file:///d:/Projects/Automodelcar-/ros2_ws/src/auto_model_car_sim/launch/simular.launch.py)
- Modelo del vehículo (consume `/cmd_vel`): [coche.xacro](file:///d:/Projects/Automodelcar-/ros2_ws/src/auto_model_car_sim/urdf/coche.xacro)

## Problemas encontrados

### 1) Bloqueo de reducción de velocidad en curva (subviraje)

En el control de carril, la velocidad final se fijaba con un mínimo duro `v_curva`, lo que impedía bajar más en curvas fuertes. Con un modelo tipo diff-drive, el radio de giro depende de `v/ω`. Si `v` no baja lo suficiente para un `ω` dado, el carro “abre” la curva y se sale.

- Archivo: [script_lane.py](file:///d:/Projects/Automodelcar-/script_lane.py)
- Zona crítica: publicación de `cmd.linear.x` cuando `found=True` ([script_lane.py](file:///d:/Projects/Automodelcar-/script_lane.py#L162-L173))

### 2) Derivada del controlador dependiente del FPS (giro inconsistente)

La derivada se calculaba como `error - last_error` sin normalizar por `dt`. Si cambia el FPS (por carga de CPU/GPU), el término derivativo cambia y puede producir giro tardío o sobre/infra-corrección.

- Archivo: [script_lane.py](file:///d:/Projects/Automodelcar-/script_lane.py)
- Zona: cálculo de PID/PD dentro de `get_lane_steering` ([script_lane.py](file:///d:/Projects/Automodelcar-/script_lane.py#L120-L139))

### 3) Contención de `/cmd_vel` entre nodos (carro no gira aunque “detecte bien”)

`script_stop.py` publicaba continuamente en `/cmd_vel` un avance recto con `angular.z = 0.0`. Si se ejecuta al mismo tiempo que `script_lane.py`, ambos compiten por el mismo tópico; el resultado típico es que el carro no gira, gira de forma errática o “pierde” giros.

- Archivo: [script_stop.py](file:///d:/Projects/Automodelcar-/script_stop.py)
- Zona: “CONTROL DE MOVIMIENTO (Avanzar derecho…)” (se eliminó) ([script_stop.py](file:///d:/Projects/Automodelcar-/script_stop.py#L100-L106))

### 4) Typo en el puente `/cmd_vel` ROS↔Gazebo (riesgo de que no se apliquen comandos)

En el launch de simulación, el argumento del bridge para `/cmd_vel` tenía un `]` donde debía ir `[` (`Twist]gz.msgs.Twist`). Esto puede romper el bridge o dejar `/cmd_vel` sin traducirse correctamente.

- Archivo: [simular.launch.py](file:///d:/Projects/Automodelcar-/ros2_ws/src/auto_model_car_sim/launch/simular.launch.py#L53-L65)

## Cambios aplicados

### A) Control de carril más consistente en curva

- Se agregó `v_min` (mínimo real de avance) para permitir bajar de `v_curva` cuando el giro lo exige.
- Se normalizó el término derivativo por `dt` y la integral pasó a integrar con `dt`.
- Se ajustó el “lookahead” (altura de evaluación del polinomio) según curvatura para anticipar mejor el giro en curvas.
- Se reforzó la reducción de velocidad por curvatura y por magnitud de `steering`.

Referencia: [script_lane.py](file:///d:/Projects/Automodelcar-/script_lane.py#L53-L139)

### B) Nodo STOP sin interferir con el giro (solo frena cuando corresponde)

- Se dejó de publicar un comando de avance recto constante en `/cmd_vel`.
- Se agregó guard para evitar fallo si el modelo no carga (`self.model_det is None`).
- Comportamiento esperado al ejecutar junto con `script_lane.py`: el nodo de carril conduce; el nodo de stop solo manda freno (0,0) cuando detecta STOP y durante el tiempo de espera.

Referencia: [script_stop.py](file:///d:/Projects/Automodelcar-/script_stop.py#L11-L116)

### C) Fix en el bridge de simulación

- Se corrigió el argumento de `parameter_bridge` para `/cmd_vel`:
  - Antes: `.../Twist]gz.msgs.Twist`
  - Ahora: `.../Twist[gz.msgs.Twist`

Referencia: [simular.launch.py](file:///d:/Projects/Automodelcar-/ros2_ws/src/auto_model_car_sim/launch/simular.launch.py#L53-L65)

## Recomendaciones de operación (para evitar que vuelva el problema)

- No ejecutar dos nodos que “conduzcan” en `/cmd_vel` al mismo tiempo. Con los cambios, `script_stop.py` ya no conduce, solo frena; aun así, el patrón ideal es un único publicador final de movimiento o un multiplexor.
- Si se requiere arquitectura robusta: usar un multiplexor de `cmd_vel` (p. ej. `twist_mux`) con prioridades (STOP > carril) y timeouts.
- Para curvas más cerradas, ajustar en [script_lane.py](file:///d:/Projects/Automodelcar-/script_lane.py#L53-L60):
  - `v_min` (bajar si sigue abriendo curva),
  - `kp/kd` (subir ligeramente si el giro llega tarde),
  - reducción por curvatura (factores en `v_base` y `v_reducida`).

