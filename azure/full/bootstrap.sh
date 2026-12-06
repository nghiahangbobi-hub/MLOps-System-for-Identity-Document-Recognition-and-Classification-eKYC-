#!/usr/bin/env bash
set -euo pipefail
cd /srv/ekyc
set -a
# This file contains only deployment identifiers; passwords are in service env files.
. ./private.env
set +a
az login --identity --client-id "$EKYC_IDENTITY_CLIENT_ID" --only-show-errors -o none
az acr login --name f8686f66f2734c588ed93e4584f277cf --only-show-errors -o none
docker compose --env-file private.env pull
docker run --rm --user 1000:1000 \
  --env AZURE_CONFIG_DIR=/tmp/seed-azure \
  --env EKYC_AZURE_MANAGED_IDENTITY_CLIENT_ID="$EKYC_IDENTITY_CLIENT_ID" \
  --mount type=bind,source=/srv/ekyc/data/dataset,target=/seed \
  --mount type=bind,source=/srv/ekyc/seed.py,target=/seed.py,readonly \
  "$EKYC_FULL_IMAGE" python /seed.py
docker compose --env-file private.env up -d --wait --wait-timeout 360
