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
