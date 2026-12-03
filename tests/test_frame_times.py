import numpy as np
import upath

import npc_mvr


def _camera(num_exposures: int, num_frames_recorded: int, lost: int) -> npc_mvr.CameraFrameTimes:
    times = np.insert(np.arange(num_exposures - lost, dtype=float), 0, np.nan)
    return npc_mvr.CameraFrameTimes(
        camera_name="eye",
        video_path=upath.UPath("Eye_20230101T000000.mp4"),
        sync_line="eye_cam_exposing",
        frame_times=times,
        num_frames_in_video=num_frames_recorded + 1,
        num_frames_recorded=num_frames_recorded,
        num_lost_frames=lost,
        num_exposures=num_exposures,
        num_exposures_inserted=0,
        unknown_intervals=(),
    )


def test_clean_camera_is_padded_not_excluded() -> None:
    c = _camera(num_exposures=1000, num_frames_recorded=1020, lost=0)
    assert c.num_frames_cut == -20
    assert c.get_exclusion_reason() is None
    t = c.corrected_frame_times()
    assert len(t) == 1021 and np.isnan(t[-20:]).all() and np.isnan(t[0])


def test_unaccounted_exposures_exclude_camera() -> None:
    c = _camera(num_exposures=100_300, num_frames_recorded=100_000, lost=0)
    assert c.num_unaccounted_frames == c.num_frames_cut == 300
    assert "cut" in c.get_exclusion_reason()
    assert c.get_exclusion_reason(max_frames_cut=None) is None


def test_lost_frames_exclude_camera() -> None:
    c = _camera(num_exposures=100_000, num_frames_recorded=99_800, lost=200)
    assert c.num_frames_cut == 0
    assert "lost" in c.get_exclusion_reason()
    assert c.get_exclusion_reason(max_lost_frame_percentage=None) is None


def test_fill_unknown_intervals_keeps_positions() -> None:
    period = 1 / 60
    edges = np.arange(0, 10, period)
    unknown = (4.0, 4.5)
    recorded = edges[(edges < unknown[0]) | (edges > unknown[1])]
    filled, inserted, ambiguous = npc_mvr.fill_unknown_intervals(recorded, [unknown])
    assert not ambiguous
    assert len(filled) == len(edges)
    np.testing.assert_allclose(filled, edges)
    assert inserted.sum() == len(edges) - len(recorded)


def test_fill_unknown_intervals_ignores_idle_camera() -> None:
    edges = np.concatenate([np.arange(0, 1, 0.1), np.arange(100, 101, 0.1)])
    filled, inserted, _ = npc_mvr.fill_unknown_intervals(edges, [(50, 60)])
    assert not inserted.any() and len(filled) == len(edges)



def test_ambiguous_count_excludes_camera() -> None:
    c = _camera(num_exposures=1000, num_frames_recorded=1000, lost=0)
    c = npc_mvr.CameraFrameTimes(**{**c.__dict__, "ambiguous_intervals": ((5.0, 6.0),)})
    assert "ambiguous" in c.get_exclusion_reason()


def test_lost_frame_id_is_exposure_id_minus_one() -> None:
    # frame ID n (barcode, 1-based) <-> exposure n - 1: the frame after a lost frame keeps its
    # own exposure (previously got the lost frame's)
    exposures = np.arange(10, dtype=float)
    t = npc_mvr.match_frames_to_exposures(exposures, [4, 5])
    ids = [i for i in range(1, 11) if i not in (4, 5)]
    np.testing.assert_array_equal(t[1:], np.array(ids) - 1.0)


def _lick_bouts(rng: np.random.Generator, n_frames: int) -> np.ndarray:
    """Frame IDs of lick-sensor rising edges: bouts of ~7-frame-interval licks."""
    ids: list[int] = []
    start = 200
    while start < n_frames - 200:
        n = rng.integers(3, 12)
        ids.extend(start + np.cumsum(rng.integers(6, 9, n)))
        start = ids[-1] + rng.integers(100, 600)
    return np.array(ids)


def test_unreported_lost_frames_found_and_removed() -> None:
    rng = np.random.default_rng(0)
    period = 1 / 60
    n = 60_000
    exposures = 10 + np.arange(n) * period
    lost = np.array([10_000, 25_000, 25_001, 40_000, 40_500])
    unreported = {25_001: 2, 40_500: 3}  # after these IDs
    rises = _lick_bouts(rng, n - 10)
    rises = rises[~np.isin(rises, lost)]
    rises = rises[(rises < 40_000) | (rises > 40_500)]  # no licks between the last two events
    extra = sum(
        np.where(rises > after, k, 0) for after, k in unreported.items()
    )
    licks = exposures[rises - 1 + extra] - rng.uniform(0, 0.012, rises.size)
    found, ambiguous, reason = npc_mvr.get_unreported_lost_frames(exposures, lost, rises, licks)
    assert reason is None
    assert found == ((25_001, 2), (40_500, 3))
    assert ambiguous == ((40_000, 40_500),)
    t = npc_mvr.match_frames_to_exposures(exposures, lost, found, ambiguous)
    vi = rises - np.searchsorted(lost, rises)
    d = licks - t[vi]
    ok = np.isfinite(d)
    assert ok.sum() == rises.size
    assert ((d > -0.0135) & (d <= 0)).all()
    assert len(t) == n - len(lost) - 5 + 1


def test_unreported_lost_frames_decrease_is_reason() -> None:
    period = 1 / 60
    exposures = np.arange(5000) * period
    rises = np.arange(100, 4900, 37)
    lost = [2000]
    shift = np.where(rises > 2000, -1, 0)  # frames *ahead* of exposures: not possible
    licks = exposures[rises - 1 + shift] - 0.005
    *_, reason = npc_mvr.get_unreported_lost_frames(exposures, lost, rises, licks)
    assert reason is not None and "behind" in reason


if __name__ == "__main__":
    import pytest

    pytest.main(["-v", __file__])


def test_small_surplus_is_tolerated() -> None:
    # eye cameras typically have 1 extra exposure at the end; allow at most 1 more
    assert _camera(num_exposures=100_002, num_frames_recorded=100_000, lost=0).get_exclusion_reason() is None
    assert "cut" in _camera(num_exposures=100_003, num_frames_recorded=100_000, lost=0).get_exclusion_reason()
