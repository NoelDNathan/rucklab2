import numpy as np

from tracking_lab.dorsal import S, legible, torso_crop
from tracking_lab.team_classifier import fit_assign, isolation, score


def _dets_two_teams(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows, feats, true = [], [], []
    for k in range(n):
        f = k // 10
        x = (k % 10) * 80.0
        t = k % 2
        rows.append([f, x, 100, x + 40, 200, 0.9, -1, -1, -1])
        c = np.array([200, 128, 128]) if t == 0 else np.array([60, 160, 100])
        feats.append(np.concatenate([c + rng.normal(0, 4, 3), c * 0.5 + rng.normal(0, 4, 3)]))
        true.append(t)
    return np.array(rows, np.float32), np.array(feats, np.float32), np.array(true)


def test_team_classifier_separates_two_kits():
    dets, feats, true = _dets_two_teams()
    pred, info = fit_assign(dets, feats, k=2)
    s = score(pred, true)
    assert s["exactitud_decididas"] > 0.98 and s["cobertura"] > 0.9


def test_isolation_detects_overlap():
    dets = np.array([[0, 0, 0, 10, 10, 1, -1, -1, -1], [0, 5, 0, 15, 10, 1, -1, -1, -1],
                     [0, 50, 0, 60, 10, 1, -1, -1, -1]], np.float32)
    iso = isolation(dets)
    assert iso[0] > 0.3 and iso[1] > 0.3 and iso[2] == 0


def test_torso_crop_and_legibility():
    img = np.zeros((200, 200, 3), np.uint8)
    c = torso_crop(img, (50, 20, 90, 180))
    assert c.shape == (S, S, 3)
    p = {"caja_dorsal": [0, 0, 8, 10], "px_dorsal": 40, "angulo_espalda": 20}
    assert legible(p)
    assert not legible({**p, "angulo_espalda": 120})
    assert not legible({**p, "caja_dorsal": None})


def test_backbones_entrenables():
    """Ultralytics carga los pesos con requires_grad=False: el lector de dorsales y el Re-ID deben activarlos."""
    from tracking_lab.dorsal import DorsalNet
    from tracking_lab.reid import CNNEmbedder
    assert all(p.requires_grad for p in DorsalNet().backbone.parameters())
    assert all(p.requires_grad for p in CNNEmbedder().backbone.parameters())


def _track(tid, frames, x0=0.0):
    return np.array([[f, tid, x0, 0, x0 + 20, 50] for f in frames], float)


def test_identidad_dorsal_parte_y_une():
    from tracking_lab.identidad_dorsal import relabel_by_numbers
    # track 1: frames 0-59, lee el 7 hasta el 29 y el 12 después (cambio de identidad no visto)
    # track 2: frames 100-159, lee el 7 -> es el mismo jugador que el primer tramo del track 1
    out = np.concatenate([_track(1, range(60)), _track(2, range(100, 160), x0=300)])
    dets = []
    for r in out:
        f, tid = int(r[0]), int(r[1])
        num = -1
        if f % 3 == 0:
            num = 7 if (tid == 2 or f < 30) else 12
        dets.append([f, *r[2:6], 0.9, 0, num, 0])
    dets = np.array(dets, float)
    new = relabel_by_numbers(out, dets)
    ids = {f: int(i) for f, i in new[:, :2]}
    assert ids[10] != ids[50]                 # partido en dos
    assert ids[10] == ids[120]                # unido con el otro tramo del 7
    # sin lecturas, no toca nada
    d0 = dets.copy()
    d0[:, 7] = -1
    assert (relabel_by_numbers(out, d0)[:, 1] == out[:, 1]).all()


def test_calib_scorer_prefiere_la_pose_buena():
    import cv2
    from rucksim.camera.model import CameraTrack
    from rucksim.pitch import Pitch
    from tracking_lab.calib_lineas import Scorer, _project, model_points, model_polylines, theta_from_cam
    pitch = Pitch()
    W, H = 640, 360
    cam = CameraTrack(center=np.array([0.0, -40.0, 6.0]), yaw=np.array([0.0]), tilt=np.array([0.35]),
                      roll=np.array([0.0]), hfov=np.array([0.9]), width=W, height=H)
    th = theta_from_cam(cam, 0)
    P2, N2 = model_points(pitch)
    P3 = np.c_[P2, np.zeros(len(P2))]
    polys = model_polylines(pitch)
    uv, z = _project(th, cam.center, polys[0], W, H)
    img = np.zeros((H, W), np.uint8)
    q = np.round(uv).astype(np.int32)
    for a, b in zip(polys[1], np.r_[polys[1][1:], len(q)]):
        if (z[a:b] > 1).all():
            cv2.polylines(img, [q[a:b]], False, 255, 2)
    sc = Scorer(img > 0, cam.center, P3, N2, polys, W, H, scale=2, tol=2.0)
    good = sc(th)
    assert good > 0.6
    assert sc(th + [np.radians(3), 0, 0, 0]) < good / 2
    assert sc(th + [0, 0, 0, 0.2]) < good / 2
