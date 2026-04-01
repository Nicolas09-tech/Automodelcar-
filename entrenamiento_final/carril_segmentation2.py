from roboflow import Roboflow
rf = Roboflow(api_key="5ii1Jb7WDSimjRzTFC4f")
project = rf.workspace("autonomous-driving-zcjs8").project("autonomous-driving-zr04e")
version = project.version(3)
dataset = version.download("yolov8")
                