import re

import numpy as np

from pfas_trace.api.figures import FRANCE, Frame, _cells, _line


def _cell_fills(svg: str) -> list[tuple[str, bool]]:
    return [(m.group(1), m.group(2) is not None) for m in re.finditer(r'fill="(#\w+)"( fill-opacity="0.3")?', svg)]


def test_cell_takes_the_highest_level_reached_by_a_tenth_of_its_samples():
    p = Frame(FRANCE, 600, 600)
    lon, lat = np.full(20, 2.0), np.full(20, 46.0)  # all in one cell
    one_high = np.array([4] + [1] * 19)  # 5% reach level 4: below the 10% rule
    two_high = np.array([4, 4] + [1] * 18)  # 10% reach level 4
    assert _cell_fills(_cells(p, lon, lat, one_high)) == [("#2b8748", False)]
    assert _cell_fills(_cells(p, lon, lat, two_high)) == [("#901e1c", False)]


def test_cell_is_faded_unless_a_tenth_stands_out():
    p = Frame(FRANCE, 600, 600)
    lon, lat, level = np.full(20, 2.0), np.full(20, 46.0), np.full(20, 2)
    one_out = np.array([False] + [True] * 19)
    two_out = np.array([False, False] + [True] * 18)
    assert _cell_fills(_cells(p, lon, lat, level, faded=one_out)) == [("#836400", True)]
    assert _cell_fills(_cells(p, lon, lat, level, faded=two_out)) == [("#836400", False)]


def test_line_drops_points_closer_than_the_step_and_writes_relative_moves():
    p = Frame((0.0, 0.0, 1.0, 1.0), 100, 100, pad=0)
    d = _line([[0, 1], [0.001, 1], [0.5, 1], [1, 1]], p, close=False)
    assert d.startswith("M") and "l" in d
    assert len(re.findall(r"-?\d+ -?\d+", d.split("l")[1])) == 2  # the near-duplicate second point is gone
