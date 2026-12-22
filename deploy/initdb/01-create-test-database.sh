#!/bin/bash
# Creates the database the integration suite uses.
#
# tests/integration/test_storage_postgres.py refuses to run unless the database name
# ends in _test, because it TRUNCATEs tables. That guard is why it cannot simply reuse
# the development database, and why this script exists.
#
# Postgres only runs /docker-entrypoint-initdb.d on an EMPTY data directory, so an
# existing volume will not pick this up — see `make db-test-create`.
set -euo pipefail

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    SELECT 'CREATE DATABASE ${POSTGRES_DB}_test'
    WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '${POSTGRES_DB}_test')\gexec
EOSQL
