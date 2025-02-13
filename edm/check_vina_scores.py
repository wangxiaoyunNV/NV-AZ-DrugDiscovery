from pathlib import Path
import sys


pdbs = Path(sys.argv[1]).glob("*")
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
            print(pdb.name, step.name, f"{sum(affinities)/len(affinities):.3f}")
