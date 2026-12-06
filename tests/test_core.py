import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rucksim.boxsim.noise import DetectorNoise, simulate_detections
from rucksim.boxsim.render import render_boxes
from rucksim.camera.model import CameraTrack
from rucksim.camera.operator import OperatorConfig, simulate_operator
from rucksim.export.schema import LabelSchema
from rucksim.export.writers import write_cvat_video, write_mot_gt
from rucksim.tactical.director import TacticalConfig
from rucksim.tactical.sim import run_tactical


@pytest.fixture(scope="module")
def seq():
    sim = run_tactical(TacticalConfig(duration_s=12, seed=1))
    cam = simulate_operator(sim, OperatorConfig(seed=1))
    gt = render_boxes(sim, cam)
    return sim, cam, gt


def _cam():
    T = 3
    return CameraTrack(center=np.array([0.0, -45.0, 6.0]), yaw=np.array([0.0, 0.1, 0.25]),
                       tilt=np.array([0.15, 0.17, 0.2]), roll=np.array([0.0, 0.01, -0.01]),
                       hfov=np.radians([60.0, 45.0, 30.0]))


def test_ground_homography_matches_projection():
    cam = _cam()
    X = np.array([[3.0, 5.0, 0.0], [-10.0, 20.0, 0.0]])
    for f in range(3):
        uv, _ = cam.project(f, X)
        h = np.c_[X[:, :2], np.ones(2)] @ cam.ground_homography(f).T
        assert np.allclose(uv, h[:, :2] / h[:, 2:3], atol=1e-6)
        assert np.allclose(cam.image_to_ground(f, uv), X[:, :2], atol=1e-6)


def test_image_to_image_homography_exact_for_rotating_camera():
    cam = _cam()
    X = np.array([[3.0, 5.0, 1.0], [-6.0, 12.0, 0.3]])
    uv0, _ = cam.project(0, X)
    uv1, _ = cam.project(1, X)
    H = cam.image_to_image(0, 1)
    p = np.c_[uv0, np.ones(2)] @ H.T
    assert np.allclose(p[:, :2] / p[:, 2:3], uv1, atol=1e-6)


def test_tactical_is_deterministic_and_bounded():
    a = run_tactical(TacticalConfig(duration_s=8, seed=3))
    b = run_tactical(TacticalConfig(duration_s=8, seed=3))
    assert np.array_equal(a.pos, b.pos)
    assert a.pos.shape == (240, 33, 3)
    assert np.abs(a.pos[:, :30, 1]).max() < a.pitch.hw + 5
    assert a.speed[:, :30].max() < 10.0


def test_boxes_are_consistent(seq):
    sim, cam, gt = seq
    assert ((gt.vis >= 0) & (gt.vis <= 1)).all()
    ok = np.isfinite(gt.visible[..., 0])
    vb, ab = gt.visible[ok], gt.amodal[ok]
    assert (vb[:, 0] >= ab[:, 0] - 3).all() and (vb[:, 2] <= ab[:, 2] + 3).all()
    assert gt.present().sum() > 0


def test_detections_perfect_equals_gt(seq):
    sim, cam, gt = seq
    d = simulate_detections(sim, cam, gt, DetectorNoise(level=0))
    present = gt.present()
    present[:, 30:] = False
    assert len(d) == present.sum()


def test_cvat_and_mot_export(tmp_path, seq):
    sim, cam, gt = seq
    schema = LabelSchema()
    write_cvat_video(tmp_path / "a.xml", sim, gt, schema)
    root = ET.parse(tmp_path / "a.xml").getroot()
    tracks = root.findall("track")
    assert 0 < len(tracks) <= 30
    box = tracks[0].find("box")
    names = {a.get("name") for a in box.findall("attribute")}
    assert names == {"equipo", "dorsal"}
    write_mot_gt(tmp_path / "gt.txt", sim, gt, schema)
    rows = np.loadtxt(tmp_path / "gt.txt", delimiter=",")
    assert rows.shape[1] == 9


def test_trackers_on_easy_case():
    from tracking_lab.eval.metrics import trackeval_metrics
    from tracking_lab.run import run_tracker
    from tracking_lab.trackers.bytetrack import ByteTrack
    from tracking_lab.trackers.pitch_tracker import PitchTracker
    T = 90
    cam = CameraTrack(center=np.array([0.0, -45.0, 6.0]), yaw=np.zeros(T), tilt=np.full(T, 0.12),
                      roll=np.zeros(T), hfov=np.full(T, np.radians(60)))
    # 5 jugadores separados caminando en paralelo
    boxes = np.full((T, 5, 4), np.nan)
    rows = []
    for f in range(T):
        for i in range(5):
            x = -20 + 10 * i + 0.05 * f
            P = np.array([[x, 0, 0], [x, 0, 1.8]])
            uv, _ = cam.project(f, P)
            h = uv[0, 1] - uv[1, 1]
            b = [uv[0, 0] - 0.2 * h, uv[1, 1], uv[0, 0] + 0.2 * h, uv[0, 1]]
            boxes[f, i] = b
            rows.append([f, *b, 0.9, i % 2, -1, i])
    D = np.array(rows)
    present = np.ones((T, 5), bool)
    for trk, c in ((ByteTrack(fps=30), None), (PitchTracker(fps=30), cam)):
        tr = run_tracker(trk, D, c, T)
        m = trackeval_metrics(boxes, present, tr, T)
        assert m["IDF1"] > 0.95 and m["IDSW"] == 0


def test_ruck_geometria():
    """Con desorden: el placado se frena enseguida (no se desliza metros) y el balón queda de su lado del ruck."""
    from rucksim.blender.render_seq import info_rucks
    sim = run_tactical(TacticalConfig(duration_s=40, seed=3, start_phase="open_play", p_kick_per_s=0.01,
                                      p_knock_per_s=0.003, ruck_attackers=(2, 3), ruck_defenders=(1, 2)))
    team = np.array([a["team"] for a in sim.agents])
    rucks = info_rucks(sim)
    assert rucks
    for r in rucks:
        f0, f1, tk = r["f0"], r["f1"], r["tk"]
        f = min(f0 + 30, f1)
        assert np.linalg.norm(sim.pos[f, tk, :2] - sim.pos[f0, tk, :2]) < 1.6
        mios = [i for i in r["parts"] if team[i] == team[tk] and i != tk]
        suyos = [i for i in r["parts"] if team[i] != team[tk]]
        if mios and suyos and f1 < len(sim.phase) - 1:     # solo rucks acabados (al final los apoyos aún llegan)
            b = sim.ball[f1 - 1, :2]
            assert np.linalg.norm(sim.pos[f1 - 1, mios, :2].mean(0) - b) < \
                np.linalg.norm(sim.pos[f1 - 1, suyos, :2].mean(0) - b) + 0.5
