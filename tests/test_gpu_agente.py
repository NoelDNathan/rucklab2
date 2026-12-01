"""El agente HTTPS de scripts/gpu: autenticación, ejecución, subida y bajada (en local, sin túnel)."""
import importlib.util
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]


def _load_vast():
    spec = importlib.util.spec_from_file_location("vast_cli", ROOT / "scripts/gpu/vast.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def agente(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    tok = "t" * 40
    env = dict(os.environ, AGENTE_TOKEN=tok, AGENTE_LOGS=str(tmp_path / "logs"))
    p = subprocess.Popen([sys.executable, str(ROOT / "scripts/gpu/agente.py"), "--port", str(port)], env=env)
    url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            requests.get(url + "/salud", timeout=1)
            break
        except requests.ConnectionError:
            time.sleep(0.1)
    yield _load_vast().Agente({"url": url, "token": tok}), url
    p.terminate()
    p.wait()


def test_agente(agente, tmp_path, capsys):
    ag, url = agente
    assert requests.get(url + "/salud").status_code == 401
    assert ag.salud()["ok"]
    assert ag.exec("echo hola; echo ${AGENTE_TOKEN:-oculto}; exit 3", cwd=str(tmp_path)) == 3
    out = capsys.readouterr().out
    assert "hola" in out and "oculto" in out
    src = tmp_path / "a.bin"
    src.write_bytes(os.urandom(300_000))
    assert ag.subir(src, str(tmp_path / "r" / "a.bin"))["bytes"] == 300_000
    assert ag.bajar(str(tmp_path / "r" / "a.bin"), tmp_path / "b.bin") == 300_000
    assert (tmp_path / "b.bin").read_bytes() == src.read_bytes()


def test_onstart_cabe_y_es_bash():
    s = _load_vast().onstart_script("x" * 43)
    assert len(s) < 6000   # vast.ai aceptó uno de 4,3 KB sin recortarlo (2026-12-01)
    assert subprocess.run(["bash", "-n"], input=s, text=True).returncode == 0
