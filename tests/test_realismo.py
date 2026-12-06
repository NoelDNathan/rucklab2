"""Pruebas del movimiento capturado (sin bpy): rotaciones y catálogo de ciclos."""
import numpy as np

from rucksim.blender import mocap as MC


def test_rotaciones_ida_y_vuelta():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(50, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    R = MC.mat_from_quat(q)
    assert np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(3), atol=1e-9)
    q2 = MC.quat_from_mat(R)
    assert np.allclose(np.abs(np.sum(q * q2, 1)), 1, atol=1e-9)        # q y −q son la misma rotación
    # composición: R(a·b) = R(a)·R(b)
    assert np.allclose(MC.mat_from_quat(MC.qmul(q[:25], q[25:])), R[:25] @ R[25:], atol=1e-9)


def test_swing_y_ejes_de_postura():
    rng = np.random.default_rng(1)
    for _ in range(20):
        u, v = rng.normal(size=3), rng.normal(size=3)
        S = MC.swing(u, v)
        assert np.allclose(S @ (u / np.linalg.norm(u)), v / np.linalg.norm(v), atol=1e-9)
    # convenio de las posturas: x + inclina el tronco hacia delante (−y); y + baja el brazo izquierdo (+x)
    assert MC.euler_world(30, 0, 0) @ np.array([0, 0, 1]) @ np.array([0, -1, 0]) > 0.4
    assert (MC.euler_world(0, 60, 0) @ np.array([1, 0, 0]))[2] < -0.8


def test_catalogo_de_ciclos():
    lib = MC.load_library()
    assert set(lib["cls"].tolist()) == {"andar", "trotar", "correr", "atras", "lado_i", "lado_d", "empujar"}
    # cada clip de lado tiene su reflejo (lado_d = lado_i con «~»)
    nombres = [str(x) for x in lib["names"]]
    for k in np.nonzero(lib["cls"] == "lado_i")[0]:
        assert lib["cls"][nombres.index(nombres[k] + "~")] == "lado_d"
    assert len(lib["levanta_tipo"]) > 0 and len(lib["quieto_D"]) > 0
    n, f, b, _ = lib["D"].shape
    assert f == MC.N_FASE and b == len(MC.BONES) and n == len(lib["speed"])
    # cada clase en su rango de velocidad, y ciclos cerrados (la última fase enlaza con la primera)
    for c, lo, hi in MC.CLASES:
        v = lib["speed"][lib["cls"] == c]
        assert np.all((v >= lo) & (v < hi))
    q = lib["D"]
    seam = np.abs(np.sum(q[:, 0] * q[:, -1], -1))
    step = np.abs(np.sum(q[:, 1:] * q[:, :-1], -1)).min(1)
    assert np.all(seam.min(1) >= step.min() - 0.02)
