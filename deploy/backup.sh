#!/usr/bin/env bash
# Nightly backup of PostgreSQL and uploaded PDFs for ResearchPilot.
# Schedule via cron on the VM:
#   0 3 * * * /opt/researchpilot/deploy/backup.sh >> /var/log/researchpilot-backup.log 2>&1

set -euo pipefail

APP_DIR="${APP_DIR:-/opt/researchpilot}"
BACKUP_DIR="${BACKUP_DIR:-/opt/researchpilot/backups}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
COMPOSE="docker compose -f ${APP_DIR}/deploy/docker-compose.prod.yml --env-file ${APP_DIR}/.env"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"

mkdir -p "$BACKUP_DIR"

# Load only non-secret DB identifiers needed for pg_dump
set -a
# shellcheck disable=SC1090
source "${APP_DIR}/.env"
set +a

PG_OUT="${BACKUP_DIR}/postgres_${TIMESTAMP}.sql.gz"
UPLOADS_OUT="${BACKUP_DIR}/uploads_${TIMESTAMP}.tar.gz"

echo "[${TIMESTAMP}] Backing up PostgreSQL..."
$COMPOSE exec -T postgres pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists | gzip > "$PG_OUT"

echo "[${TIMESTAMP}] Backing up uploads volume..."
docker run --rm \
  -v researchpilot-prod_uploads:/uploads:ro \
  -v "${BACKUP_DIR}:/backup" \
  alpine:3.21 \
  tar -czf "/backup/uploads_${TIMESTAMP}.tar.gz" -C /uploads .

# Verify non-empty archives
test -s "$PG_OUT"
test -s "$UPLOADS_OUT"

echo "[${TIMESTAMP}] Pruning backups older than ${RETENTION_DAYS} days..."
find "$BACKUP_DIR" -type f -name "*.gz" -mtime +"$RETENTION_DAYS" -delete

echo "[${TIMESTAMP}] Backup completed: $(basename "$PG_OUT"), $(basename "$UPLOADS_OUT")"
