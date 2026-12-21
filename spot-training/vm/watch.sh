#!/usr/bin/env bash
# Run on your workstation after verifying the VM's SSH key under its instance ID.
set -euo pipefail

if [[ -z ${1:-} || $# -gt 2 ]] || [[ $# -eq 2 && $2 != --stop-on-success && $2 != --stop-on-exit ]]; then
    echo 'Usage: bash watch.sh VM_ID [--stop-on-success|--stop-on-exit]' >&2
    exit 2
fi
vm_id=$1
minutes=${WATCH_MINUTES:-30}
max_starts=${MAX_STARTS:-3}
if [[ ! $minutes =~ ^[1-9][0-9]{0,4}$ || ! $max_starts =~ ^[1-9][0-9]{0,2}$ ]]; then
    echo "Use WATCH_MINUTES=1..99999 and MAX_STARTS=1..999." >&2
    exit 2
fi
echo "Watching $vm_id for up to $minutes minutes, with $max_starts start requests total."
echo "Manual stops also trigger restarts. Cancel with Ctrl+C first."
trap 'echo "Check $vm_id in Compute. If running, stop it when finished." >&2' EXIT
options=(--id "$vm_id" --no-browser --auth-timeout 10s --retries 1)
delays=(15 30 60 120 240)
attempts=0
next_start=0
misses=0

while (( SECONDS < minutes * 60 )); do
    if ! vm=$(nebius compute instance get "${options[@]}" --timeout 30s --format json); then
        misses=$((misses + 1))
        if (( misses >= 3 )); then
            echo "Three failed state checks. Check connectivity and CLI authentication." >&2
            exit 1
        fi
        echo "Cannot read VM state. Retrying in 15 seconds." >&2
        sleep 15
        continue
    fi
    misses=0
    if ! jq -e --arg id "$vm_id" '
        .metadata.id == $id and .spec.preemptible.on_preemption == "STOP"
    ' <<<"$vm" >/dev/null; then
        echo "Expected the specified preemptible VM with on_preemption=STOP." >&2
        exit 1
    fi

    state=$(jq -er 'if .status.reconciling then "BUSY" else .status.state end' <<<"$vm")
    echo "VM: $state"
    case "$state" in
        STOPPED)
            # Back off new start requests, but keep checking for a successful boot.
            if (( SECONDS < next_start )); then
                sleep 15
                continue
            fi
            if (( attempts >= max_starts )); then
                echo "Start limit reached. Check the spot price, quota and capacity." >&2
                exit 1
            fi
            if (( SECONDS >= minutes * 60 )); then break; fi
            delay=${delays[attempts]:-300}
            attempts=$((attempts + 1))
            echo "Requesting start ($attempts/$max_starts)"
            nebius compute instance start "${options[@]}" --timeout 30s --async ||
                echo "Start request failed. Will recheck the VM before retrying." >&2
            next_start=$((SECONDS + delay))
            ;;
        RUNNING)
            ip=$(jq -r '.status.network_interfaces[0].public_ip_address.address // ""' <<<"$vm")
            if [[ -n $ip ]] && service=$(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes \
                -o HostKeyAlias="$vm_id" -o ConnectTimeout=8 -o ServerAliveInterval=5 \
                -o ServerAliveCountMax=2 "trainer@${ip%/*}" \
                'timeout 10s systemctl show -p SubState -p ExecMainStatus spot-training.service'); then
                echo "$service"
                if grep -Eq '^SubState=(exited|failed)$' <<<"$service"; then
                    result=1
                    if grep -qx 'SubState=exited' <<<"$service" &&
                        grep -qx 'ExecMainStatus=0' <<<"$service"; then
                        echo "Training finished."
                        result=0
                    else
                        echo "Training failed. Check the service journal." >&2
                    fi
                    if [[ ${2:-} == --stop-on-exit || ( ${2:-} == --stop-on-success && $result == 0 ) ]]; then
                        echo "Stopping the dedicated VM after trainer exit."
                        nebius compute instance stop "${options[@]}" --timeout 3m --format json |
                            jq -e --arg id "$vm_id" '
                                .metadata.id == $id and .status.state == "STOPPED"
                            ' >/dev/null
                        trap - EXIT
                        echo "$vm_id is STOPPED. The disk still incurs charges."
                    fi
                    exit "$result"
                fi
            fi
            ;;
        BUSY|STARTING|STOPPING|UPDATING|CREATING) ;;
        *) echo "Unexpected VM state. Inspect the VM." >&2; exit 1 ;;
    esac
    sleep 15
done
echo "Watcher timed out. Check VM state, SSH access and the service journal." >&2
exit 1
