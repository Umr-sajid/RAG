#!/bin/bash
set -e

# Wait for Postgres to be ready
until pg_isready -U "${POSTGRES_USER:-rag_user}" -d "${POSTGRES_DB:-rag_db}"; do
  echo "Waiting for PostgreSQL database to be ready..."
  sleep 2
done

echo "Running DDL schema initialization..."
psql -U "${POSTGRES_USER:-rag_user}" -d "${POSTGRES_DB:-rag_db}" -f /docker-entrypoint-initdb.d/01_schema.sql

echo "Database initialization complete!"
