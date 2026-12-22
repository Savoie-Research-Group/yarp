# Sourced by every script: refuses "source", finds the project, loads env.sh.
if [[ "${BASH_SOURCE[1]}" != "$0" ]]; then echo "Run this with bash, not source:  bash ${BASH_SOURCE[1]}"; return 1 2>/dev/null; fi
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
