#!/usr/bin/env bash
set -euo pipefail
image=${1:?Supply full image reference}
if [[ ! "$image" =~ ^f8686f66f2734c588ed93e4584f277cf\.azurecr\.io/ekyc-full:[A-Za-z0-9_.-]+$ ]]; then
    echo 'Unexpected registry, repository or image tag' >&2
    exit 1
fi
cd /srv/ekyc
python3 - "$image" <<'PY'
from pathlib import Path
import sys
p=Path('private.env')
lines=p.read_text().splitlines()
assert sum(line.startswith('EKYC_FULL_IMAGE=') for line in lines)==1
p.write_text('\n'.join("EKYC_FULL_IMAGE='"+sys.argv[1]+"'" if line.startswith('EKYC_FULL_IMAGE=') else line for line in lines)+'\n')
PY
docker compose --env-file private.env pull app
docker compose --env-file private.env up -d --no-deps --wait --wait-timeout 180 app
