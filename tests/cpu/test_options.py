"""The option generator of PRD §6.2: the engine labels exactly the aims the prompt shows."""

import numpy as np
import pytest

from halo_sport.causal_tags import perceived_scene
from halo_sport.decision import ATTACKERS, DEFENDERS, Perception, SeenPlayer
from halo_sport.generate_dataset import prompt_options
from halo_sport.kscev import Scene, Team
from halo_sport.options import AHEAD_MIN_SPEED, candidate_options, pass_option


def test_every_aim_is_the_displayed_tenth_of_a_metre():
    """A lead pass ahead of a running teammate lands between tenths (pos + vel x (0.1 + dist / 13)); the engine used
    the unrounded aim, which changed 420/1,193 option values and 2 winners against the displayed aim (Codex round 2)."""
    att = Team.build([(60.0, 34.0), (70.3, 25.1), (52.2, 47.7)], [(1.0, 0.0), (4.1, -1.3), (-2.7, 3.3)], gk=None)
    dfn = Team.build([(66.0, 32.0), (103.0, 34.0)], gk=1)
    options, who = candidate_options(Scene(att, dfn, passer=0))
    assert sum(1 for w in who if w >= 0) == 4  # a pass at and ahead of each running teammate
    for opt in options:
        if opt.aim is not None:
            assert opt.aim == (round(opt.aim[0], 1), round(opt.aim[1], 1))
            assert f"{opt.aim[0]:.1f}" == str(round(opt.aim[0], 1))


def test_ball_type_follows_the_displayed_aim():
    opt = pass_option(np.array([50.0, 34.0]), np.array([75.04, 34.0]))  # 25.04 m unrounded, 25.0 m displayed
    assert opt.aim == (75.0, 34.0)
    assert opt.ball_type == "ground"


def _shown(v: float) -> float:
    return float(f"{v:.1f}")


def _lead_options(scene: Scene) -> list[tuple[int, tuple[float, float]]]:
    """``(teammate row, aim)`` of every pass option that does not aim at the teammate's own (clipped) position."""
    options, who = candidate_options(scene)
    out = []
    for opt, w in zip(options, who, strict=True):
        if w >= 0 and opt.aim != pass_option(scene.ball, scene.attackers.pos[w]).aim:
            out.append((w, opt.aim))
    return out


def test_a_lead_pass_needs_the_shown_minimum_speed_and_an_aim_ahead_of_the_shown_run_after_clipping():
    # Codex round 3: ``ahead:T6`` was printed for a teammate at y = -0.5 m running towards decreasing y at 1.49 m/s;
    # the at-teammate aim clipped to y = 0.5 m read as a lead pass.
    att = Team.build(
        [(60.0, 34.0), (51.5, -0.5), (70.0, 0.3), (75.0, 40.0), (65.0, 50.0)],
        [(0.0, 0.0), (1.4, -0.5), (0.0, -3.0), (3.0, 0.5), (1.42, 1.42)],
        gk=None,
    )
    scene = Scene(att, Team.build([(66.0, 32.0), (103.0, 34.0)], gk=1), passer=0)
    leads = _lead_options(scene)
    assert [w for w, _ in leads] == [3]  # T at 1.49 m/s, one running off the pitch, one at 1.98 m/s shown: none
    for w, aim in leads:
        pos = np.array([_shown(v) for v in scene.attackers.pos[w]])
        vel = np.array([_shown(v) for v in scene.attackers.vel[w]])
        assert np.hypot(*vel) >= AHEAD_MIN_SPEED
        assert (np.array(aim) - pos) @ vel > 0


def test_the_prompt_names_a_clipped_pass_at_a_teammate_by_the_teammate():
    def seen(team, i, x, y, vx, vy):
        return SeenPlayer(team, i, False, x, y, vx, vy, 0.0, 0.0, 0.0)

    you = seen(ATTACKERS, 0, 60.0, 34.0, 0.0, 0.0)
    off = seen(ATTACKERS, 1, 51.5, -0.5, 1.4, -0.5)
    runner = seen(ATTACKERS, 2, 75.0, 40.0, 3.0, 0.5)
    opp = seen(DEFENDERS, 0, 66.0, 32.0, 0.0, 0.0)
    perception = Perception(you, (off, runner, opp), 0.0, False)
    ids = {"T6": off, "T2": runner, "O1": opp}
    scene = perceived_scene(perception)
    options, who = candidate_options(scene)
    words = {(o.aim, p.target) for o, p in zip(options, prompt_options(perception, ids, options, who), strict=True)}
    assert ((51.5, 0.5), "T6") in words
    assert not any(t == "ahead:T6" for _, t in words)
    assert sum(t == "ahead:T2" for _, t in words) == 1

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
