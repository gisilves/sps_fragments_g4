import glob
import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

# Bin edges matching np.arange(-0.5, 90.5, 1) and np.arange(50, 650, 2)
x_edges = np.arange(-0.5, 90.5, 1.0, dtype=np.float64)
y_edges = np.arange(50.0, 650.0, 2.0, dtype=np.float64)
nx = len(x_edges) - 1
ny = len(y_edges) - 1

z_list, pz_list, nev = [], [], 0
for f in sorted(glob.glob("out_seed*.npz")):
    with np.load(f) as d:
        z_list.append(np.asarray(d["Z"], dtype=np.float64).ravel())
        pz_list.append(np.asarray(d["PZ"], dtype=np.float64).ravel())
        nev += int(np.asarray(d["nev"]).item())

z_arr = np.concatenate(z_list) if z_list else np.empty(0, dtype=np.float64)
pz_arr = np.concatenate(pz_list) if pz_list else np.empty(0, dtype=np.float64)

df = ROOT.RDF.FromNumpy({"Z": z_arr, "PZ": pz_arr})
hist = df.Histo2D(
    ("h_pb_be", f"Pb 150A GeV/c on 40 mm Be, {nev} primaries (Geant4 FTFP_BERT);Z;P/Z [GeV/c]", nx, x_edges, ny, y_edges),
    "Z",
    "PZ",
).GetValue()

# Approximate matplotlib "turbo" palette via RGB stops
stops = np.array([0.00, 0.15, 0.35, 0.55, 0.75, 0.90, 1.00], dtype=np.float64)
red   = np.array([0.19, 0.07, 0.18, 0.65, 0.98, 0.90, 0.48], dtype=np.float64)
green = np.array([0.07, 0.52, 0.89, 0.95, 0.62, 0.18, 0.01], dtype=np.float64)
blue  = np.array([0.53, 0.96, 0.42, 0.18, 0.06, 0.07, 0.15], dtype=np.float64)
ROOT.TColor.CreateGradientColorTable(len(stops), stops, red, green, blue, 255)
ROOT.gStyle.SetNumberContours(255)

canvas = ROOT.TCanvas("c_pb_be", "c_pb_be", 1000, 750)
canvas.SetLogz()
canvas.SetRightMargin(0.14)

hist.GetZaxis().SetTitle("counts")
hist.Draw("COLZ")
canvas.SaveAs("pb_be_root.png")
