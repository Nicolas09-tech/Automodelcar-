
from roboflow import Roboflow
rf = Roboflow(api_key="5ii1Jb7WDSimjRzTFC4f")
project = rf.workspace("jk-nanu0").project("final2-xiiin")
version = project.version(4)
dataset = version.download("yolov8")
                