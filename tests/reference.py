"""Reference missions of the tests: the Mercury 1969 preset and its reference solution, mission variants."""

import json
from pathlib import Path

from hermes.mission.config import MissionConfig, list_presets, presets_dir


DATA = Path(__file__).parent / "data"
REFERENCE = json.loads((DATA / "merkury_1969_reference.json").read_text())
# Δv of the reference Mercury 1969 solution on DE440 (since 0.51.0: the earlier jpl_lp solution, 4657.96 m/s, polished
# locally with the DE440 planet positions; 4659.19 m/s computed by the original script with the JPL radii; since
# 0.27 the RSS radii: parking orbit, flyby periapsides and target orbit 1-7 km lower around the centre).
REFERENCE_DV = 4640.162991886676


def merkury_1969():
    return MissionConfig.load(presets_dir() / "01_merkury_1969.json")


def set_dsm(cfg, flags):
    """DSM on the legs; a flyby before a leg without DSM keeps the burn at Pe (not a free flyby)."""
    for i, (leg, on) in enumerate(zip(cfg.legs, flags)):
        leg.dsm = on
        if i > 0 and not on:
            leg.pe_burn = True


def powered_merkury():
    cfg = merkury_1969()
    for leg in cfg.legs[1:]:
        leg.pe_burn = True
    return cfg


def reference_run(tmp_path):
    """Mercury 1969 with its reference solution saved as a run of a mission in tmp_path: (udp, traj, run folder)."""
    import json
    from pathlib import Path
    from hermes.report import outputs
    from hermes.conic.model import Mga1dsm
    ref = json.loads((Path(__file__).parent / "data" / "merkury_1969_reference.json").read_text())
    udp = Mga1dsm(MissionConfig.load(list_presets()[0][1]))
    run = outputs.save_run(tmp_path / "Merkury_1969", udp, ref["x"])
    return udp, udp.trajectory(ref["x"]), run
