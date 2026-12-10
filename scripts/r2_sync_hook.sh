#!/bin/bash
# Hook Stop de Claude Code (.claude/settings.json). Solo en la sesión en la nube, donde el proxy pone el token de R2.
# 1. `r2_sync.py --hook` enseña los avisos de la última sincronización y, si algo de más de 0,1 GB espera revisión,
#    para el turno para que Claude lo revise (--revisar) antes de subirlo (--aprobar) o descartarlo (--marcar).
# 2. Lanza la sincronización en segundo plano y vuelve enseguida.
[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/..}" || exit 0
[ -d outputs ] || exit 0
python3 scripts/r2_sync.py --hook || true
setsid nohup python3 scripts/r2_sync.py >> outputs/.r2_sync.log 2>&1 < /dev/null &
exit 0
