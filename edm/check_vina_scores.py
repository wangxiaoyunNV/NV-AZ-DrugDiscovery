from pathlib import Path
import sys
import numpy as np

pdbs = Path(sys.argv[1]).glob("*")
steps = {}
for pdb in pdbs:
    all_in = True
    for s in ["0", "100", "250", "500"]:
        all_in = all_in and (pdb / s / "mols_vina/ligand10_score.txt").exists()
    if not all_in:
        continue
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


print("MEDIAN")
for step in steps:
    print(step, len(steps[step]), np.median(steps[step]))

print("MEAN")
for step in steps:
    print(step, len(steps[step]), np.mean(steps[step]))