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


VIGIA = {"limite": None}
API = "https://console.vast.ai/api/v0"


def vast_env():
    """Clave e id que vast.ai da a cada contenedor (solo sirven para esa instancia)."""
    env = dict(os.environ)
    try:
        for kv in Path("/proc/1/environ").read_bytes().split(b"\0"):
            k, _, v = kv.decode(errors="replace").partition("=")
            env.setdefault(k, v)
    except OSError:
        pass
    return env.get("CONTAINER_API_KEY"), env.get("CONTAINER_ID")


def vast_call(method, body=None):
    import urllib.request as u
    key, iid = vast_env()
    if not (key and iid):
        print("vigía: sin CONTAINER_API_KEY/CONTAINER_ID", flush=True)
        return False
    req = u.Request(f"{API}/instances/{iid}/", data=json.dumps(body).encode() if body else None, method=method,
                    headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        u.urlopen(req, timeout=30)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"vigía: {method} falló: {e}", flush=True)
        return False


def vigia():
    """Red de seguridad: pasado el límite, la instancia se destruye sola (o al menos se para)."""
    import time
    while True:
        time.sleep(30)
        if VIGIA["limite"] and time.time() > VIGIA["limite"]:
            print("vigía: límite de horas alcanzado; destruyo la instancia", flush=True)
            if not vast_call("DELETE"):
                vast_call("PUT", {"state": "stopped"})
            VIGIA["limite"] = time.time() + 600


def etiqueta(url_file):
    """Publica la URL del túnel en la etiqueta de la instancia (la lee vast.py por la API)."""
    import time
    for _ in range(150):
        p = Path(url_file)
        if p.exists() and p.read_text().strip():
            vast_call("PUT", {"label": "agente " + p.read_text().strip()})
            return
        time.sleep(2)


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
            import time
            lim = VIGIA["limite"]
            return self._send(200, {"ok": True, "gpu": gpu_name(),
                                    "vigia_horas_restantes": round((lim - time.time()) / 3600, 2) if lim else None})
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
        if u.path == "/vigia":
            import time
            horas = float(json.loads(self._body() or b"{}")["horas"])
            VIGIA["limite"] = time.time() + horas * 3600
            return self._send(200, {"vigia_horas_restantes": horas})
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
    ap.add_argument("--vigia-horas", type=float, default=None, help="destruir la instancia pasadas N horas")
    ap.add_argument("--url-file", default=None, help="publicar esta URL en la etiqueta de la instancia")
    a = ap.parse_args()
    if len(TOKEN) < 24:
        raise SystemExit("AGENTE_TOKEN ausente o demasiado corto")
    if a.vigia_horas:
        import time
        VIGIA["limite"] = time.time() + a.vigia_horas * 3600
        threading.Thread(target=vigia, daemon=True).start()
    if a.url_file:
        threading.Thread(target=etiqueta, args=(a.url_file,), daemon=True).start()
    # solo escucha en local: desde fuera se llega únicamente por el túnel
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
