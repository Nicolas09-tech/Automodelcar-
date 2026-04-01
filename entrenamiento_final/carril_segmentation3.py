from roboflow import Roboflow
rf = Roboflow(api_key="5ii1Jb7WDSimjRzTFC4f")
project = rf.workspace("chj-marfe").project("autonomous-driving-tth7r")
version = project.version(3)
dataset = version.download("yolov8")