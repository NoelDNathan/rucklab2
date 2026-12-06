"""Cliente para alquilar y manejar una GPU de vast.ai desde la sesión de Claude en la nube.

La sesión solo sale por HTTPS (443): nada de SSH. Por eso:
  1. la API de vast.ai (console.vast.ai) crea, consulta y destruye instancias; la clave la añade
     el proxy de la sesión (guardada con un formulario seguro), nunca aparece aquí ni en el chat;
  2. la instancia arranca `agente.py` detrás de un túnel de Cloudflare (https://*.trycloudflare.com,
     sin cuenta) protegido con un token aleatorio que se genera aquí al crearla;
  3. por ese túnel se suben el código y los datos, se ejecutan comandos y se bajan los resultados.
     No hace falta ningún token de GitHub en la máquina alquilada.

    python scripts/gpu/vast.py saldo
    python scripts/gpu/vast.py ofertas --gpu "RTX 4090"
    python scripts/gpu/vast.py crear OFERTA_ID          # cobra mientras exista
    python scripts/gpu/vast.py url ID                   # espera al túnel y comprueba el agente
    python scripts/gpu/vast.py subir-repo ID            # código actual (incluye cambios sin commit)
    python scripts/gpu/vast.py exec ID "cd rucklab2 && bash scripts/gpu/setup.sh"
    python scripts/gpu/vast.py bajar ID /root/rucklab2/resultados_gpu resultados_gpu
    python scripts/gpu/vast.py destruir ID
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

import requests

API = "https://console.vast.ai/api/v0"
# el proxy de la sesión sustituye este valor por la clave real de vast.ai
AUTH = {"Authorization": "Bearer proxy-injected"}
ESTADO = Path("outputs/vast")
IMAGEN = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"   # solo aporta python3: setup.sh crea su entorno
CLOUDFLARED = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"


# ---------------------------------------------------------------- API de vast.ai
def vast(method, path, **kw):
    r = requests.request(method, API + path, headers=AUTH, timeout=60, **kw)
    try:
        data = r.json()
    except ValueError:
        data = {"texto": r.text[:500]}
    if r.status_code >= 400 or (isinstance(data, dict) and data.get("success") is False):
        raise SystemExit(f"vast.ai {method} {path}: HTTP {r.status_code} {json.dumps(data)[:500]}")
    return data


def offers(gpu="RTX 4090", min_cpu=16, min_ram_gb=32, min_disk=100, min_rel=0.98, datacenter=False, n=10,
           min_up=200):
    # min_up (Mbps): los resultados se bajan por la subida del host; en la tanda 4 uno de 40 Mbps tardó 50 min en
    # dar 13 GB (4 MB/s, igual con varias conexiones), pagando la máquina
    q = {"num_gpus": {"eq": 1}, "rentable": {"eq": True}, "rented": {"eq": False},
         "cpu_cores_effective": {"gte": min_cpu}, "cpu_ram": {"gte": min_ram_gb * 1024},
         "disk_space": {"gte": min_disk}, "reliability2": {"gte": min_rel}, "cuda_max_good": {"gte": 12.8},
         "inet_down": {"gte": 200}, "inet_up": {"gte": min_up}, "type": "on-demand", "order": [["dph_total", "asc"]]}
    if gpu:
        q["gpu_name"] = {"eq": gpu}
    if datacenter:
        q["datacenter"] = {"eq": True}
    r = requests.get(API + "/bundles/", params={"q": json.dumps(q)}, timeout=60)
    r.raise_for_status()
    return sorted(r.json().get("offers", []), key=lambda o: o.get("dph_total", 9e9))[:n]


def onstart_script(token: str, vigia_horas: float = 8.0) -> str:
    """Arranque de la instancia: agente + túnel. La URL del túnel se escribe en el log del contenedor
    y en la etiqueta de la instancia. El agente destruye la instancia pasadas `vigia_horas`."""
    import ast
    tree = ast.parse(Path(__file__).with_name("agente.py").read_text())
    for node in ast.walk(tree):   # sin docstrings ni comentarios: el script de arranque cabe en < 4 KB
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    agente = ast.unparse(tree).encode()
    b64 = base64.b64encode(gzip.compress(agente, 9, mtime=0)).decode()
    return f"""#!/bin/bash
mkdir -p /root/agente && cd /root/agente
PY=$(command -v python3 || echo /opt/conda/bin/python3)
echo '{b64}' | base64 -d | gunzip > agente.py
$PY -c "import urllib.request as u; u.urlretrieve('{CLOUDFLARED}', '/usr/local/bin/cloudflared')"
chmod +x /usr/local/bin/cloudflared
export AGENTE_TOKEN='{token}'
nohup $PY agente.py --port 8765 --vigia-horas {vigia_horas} --url-file /root/agente/url > agente.log 2>&1 &
nohup cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8765 > tunel.log 2>&1 &
for i in $(seq 90); do U=$(grep -o 'https://[a-z0-9-]*\\.trycloudflare\\.com' tunel.log | head -1); [ -n "$U" ] && break; sleep 2; done
echo "$U" > url
echo "AGENTE_URL=$U"
"""


def state_path(iid):
    return ESTADO / f"instancia_{iid}.json"


def load_state(iid):
    p = state_path(iid)
    if not p.exists():
        raise SystemExit(f"no tengo el token de la instancia {iid} ({p}); ¿la creé desde esta sesión?")
    return json.loads(p.read_text())


def save_state(st):
    ESTADO.mkdir(parents=True, exist_ok=True)
    p = state_path(st["id"])
    p.write_text(json.dumps(st, indent=1))
    p.chmod(0o600)


def instance(iid):
    d = vast("GET", f"/instances/{iid}/", params={"owner": "me"})
    inst = d.get("instances", d)
    if not inst:
        raise SystemExit(f"la instancia {iid} no existe (¿destruida?)")
    return inst


def find_url(iid, tries=40, wait=15):
    """Busca la URL del túnel en la etiqueta de la instancia o en su log."""
    for _ in range(tries):
        inst = instance(iid)
        label = inst.get("label") or ""
        if "trycloudflare.com" in label:
            return label.split()[-1]
        if inst.get("actual_status") == "running":
            try:
                res = vast("PUT", f"/instances/request_logs/{iid}/", json={"tail": "400"})
                url = res.get("result_url")
                for _ in range(10):
                    r = requests.get(url, timeout=30) if url else None
                    if r is not None and r.status_code == 200:
                        for line in r.text.splitlines():
                            if line.startswith("AGENTE_URL=https://"):
                                return line.split("=", 1)[1].strip()
                        break
                    time.sleep(3)
            except SystemExit as e:
                print(e, file=sys.stderr)
        print(f"  estado: {inst.get('actual_status')} {inst.get('status_msg') or ''}"[:160], flush=True)
        time.sleep(wait)
    raise SystemExit("no aparece la URL del túnel; mira los logs de la instancia en la web de vast.ai")


# ---------------------------------------------------------------- agente por el túnel
class Agente:
    def __init__(self, st):
        self.url = st["url"].rstrip("/")
        self.h = {"Authorization": f"Bearer {st['token']}"}

    def get(self, path, **kw):
        r = requests.get(self.url + path, headers=self.h, timeout=kw.pop("timeout", 60), **kw)
        r.raise_for_status()
        return r

    def salud(self):
        return self.get("/salud").json()

    def exec(self, cmd, cwd="/root", esperar=True, cada=3.0):
        r = requests.post(self.url + "/exec", headers=self.h, json={"cmd": cmd, "cwd": cwd}, timeout=60)
        r.raise_for_status()
        jid = r.json()["id"]
        return self.seguir(jid, cada) if esperar else jid

    def seguir(self, jid, cada=3.0, desde=0):
        while True:
            try:
                j = self.get(f"/job/{jid}", params={"desde": desde}).json()
            except requests.RequestException as e:
                print(f"[aviso] {e}; reintento", file=sys.stderr)
                time.sleep(10)
                continue
            if j["salida"]:
                sys.stdout.write(j["salida"])
                sys.stdout.flush()
            desde = j["offset"]
            if not j["vivo"]:
                return j["rc"]
            time.sleep(cada)

    def subir(self, local, remoto):
        with open(local, "rb") as f:
            r = requests.put(self.url + "/archivo", params={"ruta": remoto}, headers=self.h, data=f, timeout=1800)
        r.raise_for_status()
        return r.json()

    def bajar(self, remoto, local):
        with requests.get(self.url + "/archivo", params={"ruta": remoto}, headers=self.h, stream=True,
                          timeout=1800) as r:
            r.raise_for_status()
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            with open(local, "wb") as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
        return Path(local).stat().st_size


# ---------------------------------------------------------------- órdenes
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="orden", required=True)
    sp.add_parser("saldo")
    o = sp.add_parser("ofertas")
    o.add_argument("--gpu", default="RTX 4090")
    o.add_argument("--min-cpu", type=int, default=16)
    o.add_argument("--datacenter", action="store_true", help="solo centros de datos (más caro, más seguro)")
    o.add_argument("--min-subida", type=float, default=200, help="Mbps de subida del host (por ahí se bajan los resultados)")
    o.add_argument("-n", type=int, default=10)
    c = sp.add_parser("crear")
    c.add_argument("oferta", type=int)
    c.add_argument("--disco", type=int, default=120)
    c.add_argument("--gpu", default="RTX 4090")
    c.add_argument("--imagen", default=IMAGEN)
    c.add_argument("--max-dph", type=float, default=0.8, help="no alquilar si cuesta más de esto ($/h)")
    c.add_argument("--vigia-horas", type=float, default=8.0, help="la instancia se destruye sola pasado esto")
    sp.add_parser("lista")
    for name in ("url", "salud", "destruir", "subir-repo"):
        sp.add_parser(name).add_argument("id", type=int)
    e = sp.add_parser("exec")
    e.add_argument("id", type=int)
    e.add_argument("cmd")
    e.add_argument("--cwd", default="/root")
    e.add_argument("--no-esperar", action="store_true")
    vg = sp.add_parser("vigia", help="cambiar las horas que quedan antes de la autodestrucción")
    vg.add_argument("id", type=int)
    vg.add_argument("horas", type=float)
    s = sp.add_parser("seguir")
    s.add_argument("id", type=int)
    s.add_argument("job")
    for name in ("subir", "bajar"):
        x = sp.add_parser(name)
        x.add_argument("id", type=int)
        x.add_argument("origen")
        x.add_argument("destino")
    a = ap.parse_args()

    if a.orden == "saldo":
        u = vast("GET", "/users/current/")
        print(json.dumps({k: u.get(k) for k in ("credit", "balance", "total_spend")}, indent=1))
    elif a.orden == "ofertas":
        for x in offers(a.gpu, a.min_cpu, datacenter=a.datacenter, n=a.n, min_up=a.min_subida):
            print(f"{x['id']:>9}  {x['dph_base'] + x['storage_cost'] * 120 / 730:.3f} $/h (120 GB)  "
                  f"tráfico {x['inet_down_cost'] * 1000:.0f} $/TB  subida {x.get('inet_up', 0):.0f} Mbps  "
                  f"{x['gpu_name']}  {x['cpu_cores_effective']:.0f} vCPU  "
                  f"{x['cpu_ram'] / 1024:.0f} GB  disco {x['disk_space']:.0f} GB  fiab {x['reliability2']:.3f}  "
                  f"{x.get('geolocation')}")
    elif a.orden == "crear":
        # la API no filtra por id y devuelve como mucho 64 (las más baratas): se busca con los mismos
        # filtros que `ofertas` (con filtros amplios, las baratas de pocas vCPU tapan la elegida)
        of = None
        for kw in ([{"min_cpu": c, "datacenter": True} for c in (16, 32)] + [{"min_cpu": c} for c in (16, 24, 32, 48, 64)]
                   + [{"datacenter": True}, {"min_up": 0}]):
            of = next((x for x in offers(gpu=a.gpu, min_disk=a.disco, n=10000, **kw) if x["id"] == a.oferta), None)
            if of is not None:
                break
        if of is None:
            raise SystemExit(f"la oferta {a.oferta} ya no está disponible; vuelve a mirar `ofertas`")
        coste = of["dph_base"] + of["storage_cost"] * a.disco / 730
        if coste > a.max_dph:
            raise SystemExit(f"la oferta cuesta {coste:.3f} $/h con {a.disco} GB > --max-dph {a.max_dph}")
        token = secrets.token_urlsafe(32)
        body = {"client_id": "me", "image": a.imagen, "disk": a.disco, "label": "rucksim",
                "runtype": "ssh", "onstart": onstart_script(token, a.vigia_horas)}
        credito = vast("GET", "/users/current/").get("credit")
        res = vast("PUT", f"/asks/{a.oferta}/", json=body)
        iid = res.get("new_contract")
        save_state({"id": iid, "token": token, "url": None, "oferta": a.oferta, "dph": coste,
                    "credito_inicial": credito, "t0": time.time(),
                    "creada": time.strftime("%Y-%m-%d %H:%M:%S")})
        print(f"instancia {iid} creada ({coste:.3f} $/h; se destruye sola en {a.vigia_horas} h).")
    elif a.orden == "lista":
        for i in requests.get(API.replace("/v0", "/v1") + "/instances/", headers=AUTH, timeout=60).json().get(
                "instances", []):
            print(f"{i['id']:>9}  {i.get('actual_status')}  {i.get('gpu_name')}  {i.get('dph_total', 0):.3f} $/h  "
                  f"{i.get('label') or ''}")
    elif a.orden == "url":
        st = load_state(a.id)
        st["url"] = find_url(a.id)
        save_state(st)
        print(st["url"])
        for _ in range(20):
            try:
                print(Agente(st).salud())
                break
            except requests.RequestException:
                time.sleep(5)
    elif a.orden == "salud":
        print(Agente(load_state(a.id)).salud())
    elif a.orden == "destruir":
        vast("DELETE", f"/instances/{a.id}/")
        print(f"instancia {a.id} destruida")
    elif a.orden == "subir-repo":
        ag = Agente(load_state(a.id))
        ref = subprocess.run(["git", "stash", "create"], capture_output=True, text=True).stdout.strip() or "HEAD"
        tgz = ESTADO / "repo.tgz"
        ESTADO.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(tgz), ref], check=True)
        print(ag.subir(tgz, "/root/rucklab2.tgz"))
        sys.exit(ag.exec("mkdir -p rucklab2 && tar xzf rucklab2.tgz -C rucklab2 && ls rucklab2 | head"))
    elif a.orden == "exec":
        ag = Agente(load_state(a.id))
        if a.no_esperar:
            print("trabajo", ag.exec(a.cmd, a.cwd, esperar=False))
        else:
            sys.exit(ag.exec(a.cmd, a.cwd) or 0)
    elif a.orden == "vigia":
        ag = Agente(load_state(a.id))
        r = requests.post(ag.url + "/vigia", headers=ag.h, json={"horas": a.horas}, timeout=60)
        r.raise_for_status()
        print(r.json())
    elif a.orden == "seguir":
        sys.exit(Agente(load_state(a.id)).seguir(a.job) or 0)
    elif a.orden == "subir":
        print(Agente(load_state(a.id)).subir(a.origen, a.destino))
    elif a.orden == "bajar":
        print(Agente(load_state(a.id)).bajar(a.origen, a.destino), "bytes")


if __name__ == "__main__":
    main()
