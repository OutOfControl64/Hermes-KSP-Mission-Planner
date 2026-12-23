"""Mission files: the mission folder, its variants and the mission file (mission.json).

Mission folder layout and the run folders: see ``hermes.mission.run_store``; the data of the n-body recomputations
and corrections: ``hermes.mission.nbody_store``.

Mission variants (e.g. the same flybys with different settings, for comparison) have their own
configurations and latest results; the runs of all variants live in runs/. Format 2 files (before version 0.4.0:
legs as parallel lists in the configuration) are read and converted by MissionConfig.from_dict; files from older
versions (without "format") are not loaded.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from hermes.i18n import tr


FORMAT = 3             # 3: configuration with MissionConfig.legs (version 0.4.0)

READ_FORMATS = (2, 3)  # formats that can be read

MISSION_FILE = "mission.json"

class FormatError(ValueError):
    """File from another (older) version of Hermes."""


def app_missions_root():
    """Default missions directory: <work folder>/missions (by default Documents/Hermes/missions)."""
    from hermes import runtime_env
    return runtime_env.home() / "missions"


def mission_slug(name):
    """Mission name as a safe folder name."""
    slug = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    return slug or "mission"


def new_mission_dir(root, name):
    """New (empty) mission folder in root; if the name is taken, with a suffix _2, _3…"""
    base = Path(root) / mission_slug(name)
    path, k = base, 1
    while path.exists():
        k += 1
        path = base.with_name(f"{base.name}_{k}")
    path.mkdir(parents=True)
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data, indent=2):
    Path(path).write_text(json.dumps(data, indent=indent, ensure_ascii=False), encoding="utf-8")


def check_format(data, path):
    if not isinstance(data, dict) or data.get("format") not in READ_FORMATS:
        raise FormatError(tr("storage.file_path_comes_from_older",
                             path=path))
    return data


def mission_file(path):
    """Mission file for a path to a file or to a mission folder."""
    path = Path(path)
    return path / MISSION_FILE if path.is_dir() else path


@dataclass
class Variant:
    """Mission variant: its own configuration (e.g. different settings for comparison) and its own latest
    result. The id is fixed (stored in the runs' result.json), the name can be changed."""
    id: str
    name: str
    config: object                  # MissionConfig
    latest_run: str | None = None   # folder in runs/


@dataclass
class Mission:
    """Mission: folder (None - not saved yet, e.g. a preset mission used as a template) and its variants."""
    dir: Path | None
    variants: list
    current: str

    @classmethod
    def single(cls, config, directory=None):
        return cls(directory, [Variant("v1", tr("storage.base"), config)], "v1")

    def variant(self, vid=None):
        vid = self.current if vid is None else vid
        return next((v for v in self.variants if v.id == vid), None)

    @property
    def config(self):
        return self.variant().config

    def add_variant(self, name, config):
        """New variant (becomes the current one)."""
        n = 1 + max((int(v.id[1:]) for v in self.variants if v.id[1:].isdigit()), default=0)
        v = Variant(f"v{n}", name, config)
        self.variants.append(v)
        self.current = v.id
        return v

    def to_dict(self):
        return {"format": FORMAT, "current": self.current,
                "variants": [{"id": v.id, "name": v.name, "config": v.config.to_dict(), "latest_run": v.latest_run}
                             for v in self.variants]}

    @classmethod
    def from_dict(cls, data, directory):
        from hermes.mission.config import MissionConfig
        variants = [Variant(v["id"], v["name"], MissionConfig.from_dict(v["config"]), v.get("latest_run"))
                    for v in data["variants"]]
        current = data.get("current")
        if not any(v.id == current for v in variants):
            current = variants[0].id
        return cls(directory, variants, current)


def read_mission(path):
    """Mission from a mission file or its folder. A preset mission (a bare configuration, without "format")
    has folder None - it is opened like a template."""
    from hermes.mission.config import MissionConfig
    path = mission_file(path)
    data = read_json(path)
    if isinstance(data, dict) and "format" not in data and "variants" not in data:
        return Mission.single(MissionConfig.from_dict(data))
    check_format(data, path)
    return Mission.from_dict(data, path.parent)


def write_mission(mission):
    """Saves the mission (all variants) to the mission file in its folder. Latest-result markers are
    taken from the file on disk (they may have changed during optimization)."""
    Path(mission.dir).mkdir(parents=True, exist_ok=True)
    on_disk = saved_mission(mission.dir)
    if on_disk is not None:
        for v in mission.variants:
            saved = on_disk.variant(v.id)
            if saved is not None:
                v.latest_run = saved.latest_run
    path = Path(mission.dir) / MISSION_FILE
    write_json(path, mission.to_dict())
    return path


def saved_mission(mission_dir):
    """Mission saved in the folder, or None."""
    try:
        data = read_json(Path(mission_dir) / MISSION_FILE)
        if isinstance(data, dict) and data.get("format") in READ_FORMATS:
            return Mission.from_dict(data, Path(mission_dir))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return None


def list_missions(root):
    """Saved missions in the missions folder: [(name, folder)] sorted by name."""
    out = []
    root = Path(root)
    if root.is_dir():
        for d in root.iterdir():
            mission = saved_mission(d) if d.is_dir() else None
            if mission is not None:
                out.append((mission.config.name, d))
    return sorted(out, key=lambda item: (item[0].lower(), str(item[1])))


def set_latest(mission_dir, variant, name, config=None):
    """Records the variant's latest run in the mission file. If there is no mission file, it is created
    with the given configuration (first optimization of a new mission); an unknown variant is appended."""
    mission = saved_mission(mission_dir)
    if mission is None:
        if config is None:
            return
        mission = Mission.single(config, Path(mission_dir))
        mission.variants[0].id = mission.current = variant or "v1"
    v = mission.variant(variant)
    if v is None:
        if config is None:
            return
        v = Variant(variant, variant, config)
        mission.variants.append(v)
    v.latest_run = name
    write_json(Path(mission_dir) / MISSION_FILE, mission.to_dict())


def current_variant(mission_dir):
    """Id of the current variant of the mission saved in the folder (None if there is no mission file)."""
    mission = saved_mission(mission_dir)
    return None if mission is None else mission.current
