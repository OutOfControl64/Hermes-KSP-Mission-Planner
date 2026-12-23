"""The body-table fixture removes old tables of other keys, not the current or the recent ones."""

import os
import time

from nbody_cases import remove_stale_tables


def make_table(parent, name, age_days, now):
    d = parent / name
    d.mkdir()
    f = d / "table.npz"
    f.write_bytes(b"x")
    stamp = now - age_days * 86400
    os.utime(f, (stamp, stamp))
    os.utime(d, (stamp, stamp))
    return d


def test_remove_stale_tables(tmp_path):
    now = time.time()
    keep = make_table(tmp_path, "hermes_nbody_current", 30, now)
    make_table(tmp_path, "hermes_nbody_old", 10, now)
    make_table(tmp_path, "hermes_nbody_recent", 1, now)
    other = tmp_path / "other_cache"
    other.mkdir()
    assert remove_stale_tables(tmp_path, keep, now=now) == ["hermes_nbody_old"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["hermes_nbody_current", "hermes_nbody_recent", "other_cache"]
