
from roboflow import Roboflow
rf = Roboflow(api_key="5ii1Jb7WDSimjRzTFC4f")
project = rf.workspace("yolov8-msui1").project("lane-oa4y4")
version = project.version(6)
dataset = version.download("yolov8")
                