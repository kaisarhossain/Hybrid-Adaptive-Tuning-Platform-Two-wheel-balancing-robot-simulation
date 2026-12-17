"""Open the PyBullet 3D window and replay one throw: python gui/replay3d.py job.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time, pybullet as p
import algorithms, plants
from plants.base import PLANTS
job = json.load(open(sys.argv[1]))
plant = PLANTS[job["plant"]](job["spec"], job.get("weights"))
ids = plant._world(gui=True)
p.resetDebugVisualizerCamera(0.7, 40, -18, [0, 0, 0.1], physicsClientId=ids[0])
sim = plant.simulate(job["params"], job["seed"], gui=True, realtime=True, cid_body=ids)
print("fell" if sim["fell"] else "stayed upright", "- cost", round(plant.cost_of(sim), 2))
time.sleep(2)
