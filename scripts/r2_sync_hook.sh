#!/bin/bash
# Hook Stop de Claude Code (.claude/settings.json): lanza scripts/r2_sync.py en segundo plano y vuelve enseguida.
# Solo en la sesión en la nube, donde el proxy pone el token de R2. Si la última sincronización dejó un aviso
# (demasiado para subir solo, sin sitio en el disco), lo enseña una vez.
[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/..}" || exit 0
[ -d outputs ] || exit 0
if [ -s outputs/.r2_sync_aviso ]; then
  python3 -c 'import json, sys; print(json.dumps({"systemMessage": "Copia en R2: " + open(sys.argv[1]).read().strip()[-600:]}))' \
    outputs/.r2_sync_aviso
  mv outputs/.r2_sync_aviso outputs/.r2_sync_aviso.visto
fi
setsid nohup python3 scripts/r2_sync.py >> outputs/.r2_sync.log 2>&1 < /dev/null &
exit 0
