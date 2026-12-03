import json
from pathlib import Path
import numpy as np

SCENARIO = json.loads((Path(__file__).parent/'socket_follow/stop_restart.json').read_text())
TIMES, POSITIONS = np.array(SCENARIO['position_knots_s_m']).T

def target_position(t):
    return float(np.interp(t, TIMES, POSITIONS))
