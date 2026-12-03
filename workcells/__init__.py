import json
from pathlib import Path

STATION = json.loads((Path(__file__).parent/'washer_line/station.json').read_text())
