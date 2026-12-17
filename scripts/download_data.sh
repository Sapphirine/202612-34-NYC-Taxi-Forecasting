#!/bin/bash
# Download NYC TLC trip records (Yellow + High-Volume FHV, 2023-2025) and taxi zone reference data.
# Usage: bash scripts/download_data.sh [data_dir]   (default: data/raw). Skips files already complete.
set -euo pipefail
D=${1:-$(dirname "$0")/../data/raw}
BASE=https://d37ci6vzurychx.cloudfront.net
mkdir -p "$D/yellow" "$D/fhvhv" "$D/zones"
fetch() {  # url dest
  local url=$1 dest=$2 want have
  want=$(curl -sI "$url" | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
  have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
  if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "ok   $dest"; return; fi
  curl -sfL --retry 5 -o "$dest.part" "$url" && mv "$dest.part" "$dest" && echo "got  $dest ($(stat -c %s "$dest") bytes)"
}
for y in 2023 2024 2025; do
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    fetch $BASE/trip-data/yellow_tripdata_$y-$m.parquet "$D/yellow/yellow_tripdata_$y-$m.parquet"
    fetch $BASE/trip-data/fhvhv_tripdata_$y-$m.parquet "$D/fhvhv/fhvhv_tripdata_$y-$m.parquet"
  done
done
fetch $BASE/misc/taxi_zone_lookup.csv "$D/zones/taxi_zone_lookup.csv"
fetch $BASE/misc/taxi_zones.zip "$D/zones/taxi_zones.zip"
[ -f "$D/zones/taxi_zones/taxi_zones.shp" ] || (cd "$D/zones" && unzip -oq taxi_zones.zip)
echo "download complete $(date)"
