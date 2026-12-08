"""The option generator of PRD §6.2: the engine labels exactly the aims the prompt shows."""

import numpy as np

from halo_sport.kscev import Scene, Team
from halo_sport.options import candidate_options, pass_option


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
