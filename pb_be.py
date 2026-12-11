import sys, numpy as np
from geant4_pybind import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import time


NEVENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEED    = int(sys.argv[2]) if len(sys.argv) > 2 else 1

P_PER_NUC = 150.0 * GeV          # beam momentum per nucleon
THICK     = 40 * mm              # Be target thickness

Z_out, PZ_out = [], []

class Detector(G4VUserDetectorConstruction):
    def Construct(self):
        nist = G4NistManager.Instance()
        vac, be = nist.FindOrBuildMaterial("G4_Galactic"), nist.FindOrBuildMaterial("G4_Be")
        world = G4PVPlacement(None, G4ThreeVector(),
                  G4LogicalVolume(G4Box("w", 100*mm, 100*mm, 300*mm), vac, "w"),
                  "w", None, False, 0)
        G4PVPlacement(None, G4ThreeVector(),
                  G4LogicalVolume(G4Box("t", 50*mm, 50*mm, THICK/2), be, "t"),
                  "t", world.GetLogicalVolume(), False, 0)
        return world

class Gun(G4VUserPrimaryGeneratorAction):
    def __init__(self):
        super().__init__()
        self.gun = G4ParticleGun(1)
        self.gun.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1))
        self.gun.SetParticlePosition(G4ThreeVector(0, 0, -200*mm))
        self.ready = False
        self.n = 0
        self.t0 = time.time()
        self.step = max(1, NEVENTS // 20)      # report every 5%

    def GeneratePrimaries(self, ev):
        if not self.ready:
            ion = G4IonTable.GetIonTable().GetIon(82, 208, 0.0)
            self.gun.SetParticleDefinition(ion)
            m = ion.GetPDGMass()
            ptot = 208 * P_PER_NUC
            self.gun.SetParticleEnergy(np.sqrt(ptot**2 + m**2) - m)
            self.ready = True
        self.n += 1
        if self.n == 1 or self.n % self.step == 0:
            dt = time.time() - self.t0
            eta = dt / self.n * (NEVENTS - self.n)
            print(f"[seed {SEED}] {self.n}/{NEVENTS} "
                  f"({100*self.n/NEVENTS:.0f}%)  elapsed {dt:.0f}s  ETA {eta:.0f}s",
                  flush=True)
        self.gun.GeneratePrimaryVertex(ev)

class Track(G4UserTrackingAction):
    def PostUserTrackingAction(self, track):
        d = track.GetDefinition()
        if d.GetBaryonNumber() <= 0: return        # keep protons + nuclei only
        if track.GetNextVolume() is not None: return   # not leaving the world
        if track.GetPosition().z < THICK/2: return     # only forward exits
        Z = int(round(abs(d.GetPDGCharge())))
        if Z < 1: return
        Z_out.append(Z)
        PZ_out.append(track.GetMomentum().mag() / GeV / Z)

class Stacking(G4UserStackingAction):
    def ClassifyNewTrack(self, track):
        if track.GetParentID() == 0:                 # never kill the primary
            return G4ClassificationOfNewTrack.fUrgent
        d = track.GetDefinition()
        if d.GetPDGCharge() == 0:                    # photons, neutrons, pi0, ...
            return G4ClassificationOfNewTrack.fKill
        if abs(d.GetPDGEncoding()) in (11, 13):      # e+-, mu+-
            return G4ClassificationOfNewTrack.fKill
        return G4ClassificationOfNewTrack.fUrgent

class Actions(G4VUserActionInitialization):
    def Build(self):
        self.SetUserAction(Gun())
        self.SetUserAction(Track())
        self.SetUserAction(Stacking())

rm = G4RunManagerFactory.CreateRunManager(G4RunManagerType.Serial)
G4Random.setTheSeed(SEED)
rm.SetUserInitialization(Detector())
rm.SetUserInitialization(FTFP_BERT())
rm.SetUserInitialization(Actions())
rm.Initialize()
G4UImanager.GetUIpointer().ApplyCommand("/run/setCut 10 cm")
rm.BeamOn(NEVENTS)

np.savez(f"out_seed{SEED}.npz", Z=Z_out, PZ=PZ_out, nev=NEVENTS)
print(f"[seed {SEED}] done: {NEVENTS} events, {len(Z_out)} particles saved", flush=True)