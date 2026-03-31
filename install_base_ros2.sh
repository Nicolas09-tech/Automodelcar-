#!/bin/bash
set -e

echo "============================================="
echo " Instalando ROS 2 Jazzy, Gazebo Harmonic y uv "
echo " (Se te pedirá tu contraseña 'sudo')"
echo "============================================="

# 1. Asegurar UTF-8 Locale (Requerido por ROS2)
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# 2. Habilitar Repositorio Ubuntu Universe
sudo apt install -y software-properties-common
sudo add-apt-repository -y universe

# 3. Descargar Llave GPG Oficial de ROS 2
sudo apt update && sudo apt install -y curl gnupg lsb-release vim wget cmake python3-pip python3-pytest-cov python3-flake8
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg

# 4. Añadir el Repositorio de ROS 2 al Source List
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# 5. Instalar ROS 2 Jazzy (Recomendado para Ubuntu 24.04 Noble)
echo "----------------------------------------"
echo "Descargando e Instalando ROS 2 Jazzy Desktop..."
echo "Aviso: Esto descargará aprox. 3GB, puede tardar unos minutos."
echo "----------------------------------------"
sudo apt update
sudo apt install -y ros-jazzy-desktop

# 6. Instalar herramientas de compilación de ROS y el simulador moderno (Gazebo Harmonic)
sudo apt install -y python3-colcon-common-extensions python3-rosdep ros-jazzy-ros-gz
sudo rosdep init || true
rosdep update

# 7. Instalar herramienta 'uv' (Astral) para super-velocidad en Python
echo "----------------------------------------"
echo "Instalando gestor súper-rápido de Python 'uv'..."
echo "----------------------------------------"
curl -LsSf https://astral.sh/uv/install.sh | sh

echo "=========================================================="
echo "✅ Instalación Completa."
echo "=========================================================="
echo "Añadiendo ROS 2 a tu archivo local .bashrc para que cargue siempre..."
if ! grep -q "source /opt/ros/jazzy/setup.bash" ~/.bashrc; then
  echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
fi

# Aplicar los cambios inmediatamente para el entorno que lo llame
source ~/.bashrc
echo "Por favor, CIERRA esta terminal y ABRE UNA NUEVA para aplicar todos los cambios de ROS y uv."
