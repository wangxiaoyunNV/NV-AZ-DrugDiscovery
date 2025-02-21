from pathlib import Path
import sys
import numpy as np

pdbs = Path(sys.argv[1]).glob("*")
steps = {}
for pdb in pdbs:
    for step in pdb.glob("*"):
        affinities = []
        for score in step.glob("mols_vina/*score.txt"):
            try:
                a = open(score).readlines()[0].split("Affinity: ")[1].split("(")[0]
                a = float(a)
                affinities.append(a)
            except:
                pass
        if len(affinities) > 0:
            if step.name not in steps:
                steps[step.name] = []
            steps[step.name] += affinities
            print(pdb.name, step.name, f"{sum(affinities)/len(affinities):.3f}")

for step in steps:
    print(step, np.median(steps[step]))
