"""The movement-based pass ``P`` judges offside and the passer's pressure at the release: a defender's predicted
drift during the delay changes neither."""

from types import SimpleNamespace

import numpy as np

from halo_sport import gate1a_movement as gm
from halo_sport import movement_p
from halo_sport.calibration import scene_pass_p
from halo_sport.kscev import Engine, EngineConstants, Scene, Team, offside_mask, with_constants
from halo_sport.scene_future import FrameFuture

CONSTS = EngineConstants(reaction=0.0)


def _scene() -> Scene:
    """The receiver stands 0.01 m onside of the second-last defender, who will step 0.02 m back."""
    att = Team.build([(50.0, 34.0), (79.99, 20.0)], consts=CONSTS)
    dfn = Team.build([(80.0, 30.0), (100.0, 34.0), (60.0, 50.0)], gk=1, consts=CONSTS)
    return Scene(att, dfn, 0)


def _stepped_back(scene: Scene, dx: float) -> Scene:
    d = scene.defenders
    pos = d.pos.copy()
    pos[0, 0] -= dx
    return Scene(scene.attackers, Team(pos, d.vel, d.top_speed, d.max_acc, d.max_dec, d.is_gk), scene.passer)


def test_the_chase_scene_keeps_the_release_offside_line():
    scene = _scene()
    moved = _stepped_back(scene, 0.02)
    assert offside_mask(moved)[1]  # judged on the moved defenders he would be offside
    chase = gm.chase_scene(scene, moved, 0.0, CONSTS.speed_clamp)
    assert not offside_mask(chase)[1]


def test_movement_p_keeps_an_onside_receiver_eligible_and_the_release_pressure():
    scene = _scene()
    engine = Engine(CONSTS)
    rp = SimpleNamespace(high=False, played_aim=(80.0, 20.0))
    query = SimpleNamespace(scene=scene)
    p = movement_p.movement_pass_p(engine, query, FrameFuture(_stepped_back(scene, 0.02)), rp, delay=0.0)
    assert p > 0.5
    delayed = with_constants(engine, reaction=0.0)
    chase = gm.chase_scene(scene, _stepped_back(scene, 0.02), 0.0, CONSTS.speed_clamp)
    assert p == scene_pass_p(gm.pressure_held(delayed, scene), chase, rp)
    assert np.isfinite(p)
