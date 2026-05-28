from pathlib import Path

from roboflow import Roboflow

rf = Roboflow(api_key="unauthorized")
project = rf.workspace("anton-althoff").project("dirty-kitchen")
version = project.version(2)
download_dir = Path(__file__).resolve().parents[3] / "datasets" / "tableware"
dataset = version.download("yolov11", location=str(download_dir))
