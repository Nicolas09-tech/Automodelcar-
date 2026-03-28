
from roboflow import Roboflow
rf = Roboflow(api_key="5ii1Jb7WDSimjRzTFC4f")
project = rf.workspace("liuxiaohua").project("cars-tr8ij")
version = project.version(3)
dataset = version.download("yolov8")
                