#!/usr/bin/env bash
# Restore PostgreSQL and uploaded PDFs from a backup created by deploy/backup.sh.
# Usage:
#   ./deploy/restore.sh backups/postgres_20261225T030000Z.sql.gz backups/uploads_20261225T030000Z.tar.gz

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <postgres_backup.sql.gz> <uploads_backup.tar.gz>"
  exit 1
fi

PG_ARCHIVE="$1"
UPLOADS_ARCHIVE="$2"
APP_DIR="${APP_DIR:-/opt/researchpilot}"
COMPOSE="docker compose -f ${APP_DIR}/deploy/docker-compose.prod.yml --env-file ${APP_DIR}/.env"

test -f "$PG_ARCHIVE"
test -f "$UPLOADS_ARCHIVE"

set -a
# shellcheck disable=SC1090
source "${APP_DIR}/.env"
set +a

echo "Stopping api and worker before restore..."
$COMPOSE stop api worker

echo "Restoring PostgreSQL from ${PG_ARCHIVE}..."
gunzip -c "$PG_ARCHIVE" | $COMPOSE exec -T postgres psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1

echo "Restoring uploads volume from ${UPLOADS_ARCHIVE}..."
docker run --rm \
  -v researchpilot-prod_uploads:/uploads \
  -v "$(cd "$(dirname "$UPLOADS_ARCHIVE")" && pwd):/backup:ro" \
  alpine:3.21 \
  sh -c "rm -rf /uploads/* && tar -xzf /backup/$(basename "$UPLOADS_ARCHIVE") -C /uploads"

echo "Starting api and worker..."
$COMPOSE up -d api worker

echo "Restore complete. If Qdrant vectors need rebuilding, run:"
echo "  $COMPOSE exec api python /app/../deploy/rebuild_vectors.py"
