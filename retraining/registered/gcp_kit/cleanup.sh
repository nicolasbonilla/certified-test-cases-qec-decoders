#!/usr/bin/env bash
# gcp_kit/cleanup.sh -- list (default) or delete leftover VMs, disks and IP addresses in
# PROJECT_ID ONLY. Never touches the bucket, the network, the billing cap or other projects.
#   ./cleanup.sh            dry run: only lists what would be deleted
#   ./cleanup.sh --delete   deletes it (asks once for confirmation)
# Leftovers cost money even when idle: a stopped VM's disk, an unattached disk, a reserved IP.
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
DELETE=0; [ "${1:-}" = "--delete" ] && DELETE=1
check_identity
[ "${PRINT_ONLY:-0}" = "1" ] && { say "cleanup.sh solo lista o borra; sin PRINT_ONLY."; exit 0; }

say "Proyecto: $PROJECT_ID  (modo: $([ $DELETE = 1 ] && echo BORRAR || echo 'solo listar'))"
vms="$(G compute instances list --format="value(name,zone.basename(),status)")"
disks="$(G compute disks list --filter="-users:*" --format="value(name,zone.basename(),sizeGb)")"
ips="$(G compute addresses list --format="value(name,region.basename(),status)")"

printf '\nMaquinas (todas las del proyecto):\n%s\n' "${vms:-  (ninguna)}"
printf '\nDiscos sin maquina:\n%s\n' "${disks:-  (ninguno)}"
printf '\nDirecciones IP reservadas:\n%s\n' "${ips:-  (ninguna)}"
[ -z "$vms$disks$ips" ] && { say "Nada que limpiar."; exit 0; }
[ "$DELETE" = 1 ] || { say "Para borrarlo: ./cleanup.sh --delete"; exit 0; }

read -r -p "[p6] Escribe BORRAR para borrar todo lo listado en $PROJECT_ID: " ok
[ "$ok" = "BORRAR" ] || { say "Cancelado."; exit 0; }
while read -r name zone _; do
  [ -n "$name" ] && G compute instances delete "$name" --zone="$zone" --delete-disks=all || true
done <<< "$vms"
while read -r name zone _; do
  [ -n "$name" ] && G compute disks delete "$name" --zone="$zone" || true
done <<< "$(G compute disks list --filter="-users:*" --format="value(name,zone.basename())")"
while read -r name region _; do
  [ -n "$name" ] && G compute addresses delete "$name" --region="$region" || true
done <<< "$ips"
say "Hecho. Si habia trabajos en marcha, registra su final: ./run_job.sh --job ... --attempt ... --watch-only"
