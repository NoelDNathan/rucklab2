"""Agente HTTPS mínimo para que Claude (en la nube, solo con salida HTTPS) maneje una máquina con GPU.

Corre en la máquina alquilada detrás de un túnel de Cloudflare (`cloudflared tunnel --url`), que da
una dirección https://*.trycloudflare.com sin cuenta. Todas las peticiones exigen el token del
agente (`Authorization: Bearer …`), generado al crear la instancia; sin él, el agente responde 401.

  POST /exec            {"cmd": "...", "cwd": "/root"}  -> {"id": "3"}   (bash -lc en segundo plano)
  GET  /job/<id>?desde=N                                -> {"vivo", "rc", "salida", "offset"}
  POST /kill/<id>
  PUT  /archivo?ruta=/root/x.tgz   (cuerpo = bytes)     -> {"bytes": n}
  GET  /archivo?ruta=/root/x.tgz                        -> bytes
  GET  /salud                                           -> {"ok": true, "gpu": "..."}

Solo biblioteca estándar (cualquier Python ≥ 3.8 de la imagen sirve).
    AGENTE_TOKEN=... python3 agente.py --port 8765
"""
import argparse
import hmac
import json
import os
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

TOKEN = os.environ.get("AGENTE_TOKEN", "")
LOGS = Path(os.environ.get("AGENTE_LOGS", "/root/agente/trabajos"))
JOBS = {}
LOCK = threading.Lock()


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"sin nvidia-smi ({e})"


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj=None, raw=None, ctype="application/json"):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth(self):
        got = self.headers.get("Authorization", "")
        if TOKEN and hmac.compare_digest(got.encode(), f"Bearer {TOKEN}".encode()):
            return True
        self._send(401, {"error": "token"})
        return False

    def _body(self):
        n = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        if not self._auth():
            return
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/salud":
            return self._send(200, {"ok": True, "gpu": gpu_name()})
        if u.path.startswith("/job/"):
            j = JOBS.get(u.path.split("/")[2])
            if j is None:
                return self._send(404, {"error": "job"})
            desde = int(q.get("desde", ["0"])[0])
            with open(j["log"], "rb") as f:
                f.seek(desde)
                data = f.read(4 << 20)
            rc = j["proc"].poll()
            return self._send(200, {"vivo": rc is None, "rc": rc, "salida": data.decode("utf-8", "replace"),
                                    "offset": desde + len(data)})
        if u.path == "/archivo":
            p = Path(q.get("ruta", [""])[0])
            if not p.is_file():
                return self._send(404, {"error": f"no existe {p}"})
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(p.stat().st_size))
            self.end_headers()
            with open(p, "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    self.wfile.write(b)
            return None
        return self._send(404, {"error": "ruta"})

    def do_POST(self):
        if not self._auth():
            return
        u = urlparse(self.path)
        if u.path == "/exec":
            req = json.loads(self._body() or b"{}")
            with LOCK:
                jid = str(len(JOBS) + 1)
                LOGS.mkdir(parents=True, exist_ok=True)
                log = LOGS / f"{jid}.log"
                env = dict(os.environ, **{k: str(v) for k, v in req.get("env", {}).items()})
                env.pop("AGENTE_TOKEN", None)
                out = open(log, "wb")
                proc = subprocess.Popen(["bash", "-lc", req["cmd"]], cwd=req.get("cwd", "/root"), env=env,
                                        stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        start_new_session=True)
                JOBS[jid] = {"proc": proc, "log": log, "cmd": req["cmd"]}
            return self._send(200, {"id": jid})
        if u.path.startswith("/kill/"):
            j = JOBS.get(u.path.split("/")[2])
            if j is None:
                return self._send(404, {"error": "job"})
            if j["proc"].poll() is None:
                os.killpg(j["proc"].pid, signal.SIGTERM)
            return self._send(200, {"ok": True})
        return self._send(404, {"error": "ruta"})

    def do_PUT(self):
        if not self._auth():
            return
        u = urlparse(self.path)
        if u.path != "/archivo":
            return self._send(404, {"error": "ruta"})
        p = Path(parse_qs(u.query).get("ruta", [""])[0])
        p.parent.mkdir(parents=True, exist_ok=True)
        n = int(self.headers.get("Content-Length", "0"))
        tmp = p.with_name(p.name + ".parcial")
        with open(tmp, "wb") as f:
            left = n
            while left:
                b = self.rfile.read(min(left, 1 << 20))
                if not b:
                    break
                f.write(b)
                left -= len(b)
        if left:
            tmp.unlink(missing_ok=True)
            return self._send(400, {"error": "subida incompleta"})
        tmp.replace(p)
        return self._send(200, {"bytes": n})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if len(TOKEN) < 24:
        raise SystemExit("AGENTE_TOKEN ausente o demasiado corto")
    # solo escucha en local: desde fuera se llega únicamente por el túnel
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
