#!/usr/bin/env bash
set -euo pipefail

while true; do
  docker compose up -d
  sleep 8h
  docker compose down
done
