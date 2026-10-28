import json
d=json.load(open("docs/plans/repair_v21/REVIEW_A_params_v21.json"))
print(json.dumps(d["spectra"],indent=1))
import numpy as np
