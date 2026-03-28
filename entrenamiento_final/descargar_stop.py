
from roboflow import Roboflow
rf = Roboflow(api_key="5ii1Jb7WDSimjRzTFC4f")
project = rf.workspace("sign-detection-h24ey").project("stop-sign-h0vwm")
version = project.version(2)
dataset = version.download("yolov8")
                