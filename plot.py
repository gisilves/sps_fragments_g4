import glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

Z, PZ, nev = [], [], 0
for f in glob.glob("out_seed*.npz"):
    d = np.load(f); Z += list(d["Z"]); PZ += list(d["PZ"]); nev += int(d["nev"])

plt.hist2d(Z, PZ, bins=[np.arange(-0.5, 90.5, 1), np.arange(50, 650, 2)],
           norm=LogNorm(), cmap="turbo")
plt.colorbar(label="counts"); plt.xlabel("Z"); plt.ylabel("P/Z [GeV/c]")
plt.title(f"Pb 150A GeV/c on 40 mm Be, {nev} primaries (Geant4 FTFP_BERT)")
plt.savefig("pb_be.png", dpi=150)