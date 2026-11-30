#!/usr/bin/env bash
# A system service owns navigation, independent of SSH and browser sessions.
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec /usr/bin/python3 -B "$here/navigation_service.py" "$@"
