#!/usr/bin/env bash
# Offline watcher tests. Each simulated sleep advances to the next poll.
set -euo pipefail
cd "$(dirname "$0")/.."

# Allow only jq and grep from the real PATH, even if a mock is missing.
jq_bin=$(type -P jq)
grep_bin=$(type -P grep)
export PATH=/dev/null WATCH_MINUTES=5 MAX_STARTS=3
# Use the simulated clock even when a test runs across a wall-clock second.
unset SECONDS
jq() { "$jq_bin" "$@"; }
grep() { "$grep_bin" "$@"; }
sleep() {
    [[ $1 == 15 ]] || exit 89
    poll=$((poll + 1))
    SECONDS=$((poll * 15))
    if (( poll > 8 )); then exit 90; fi
}

nebius() {
    local state=RUNNING policy=STOP id="vm-test" busy=false ip=192.0.2.1/32
    [[ $1 == compute && $2 == instance && $4 == --id && $5 == vm-test ]] || exit 91
    echo "$3" >&2
    case "$3" in
        get)
            case "$scenario:$poll" in
                recovery:0|offline:*) return 1 ;;
                recovery:1|no-capacity:*|late-boot:0|late-boot:1|start-error:0) state=STOPPED ;;
                recovery:2) state=STOPPED; busy=true ;;
                no-ip:0) ip="" ;;
                regular:*) state=STOPPED; policy=UNSPECIFIED ;;
            esac ;;
        start) [[ $scenario != start-error ]]; return ;;
        stop)
            state=STOPPED
            if [[ $scenario == unverified ]]; then state=STOPPING; fi
            if [[ $scenario == wrong-id ]]; then id="vm-other"; fi ;;
        *) exit 92 ;;
    esac
    printf '{"metadata":{"id":"%s"},"spec":{"preemptible":{"on_preemption":"%s"}},
        "status":{"state":"%s","reconciling":%s,
        "network_interfaces":[{"public_ip_address":{"address":"%s"}}]}}\n' \
        "$id" "$policy" "$state" "$busy" "$ip"
}

ssh() {
    echo ssh >&2
    # Compute can report RUNNING before SSH or the trainer is ready.
    case "$scenario:$poll" in
        boot:0|boot:1) return 255 ;;
        boot:2) printf 'SubState=running\nExecMainStatus=0\n'; return 0 ;;
    esac
    case "$scenario" in
        failed) printf 'SubState=failed\nExecMainStatus=1\n' ;;
        signalled) printf 'SubState=exited\nExecMainStatus=15\n' ;;
        *) printf 'SubState=exited\nExecMainStatus=0\n' ;;
    esac
}

check() {
    local scenario=$1 expected=$2 calls=$3 poll=0 output code actual
    SECONDS=0
    shift 3
    # Source in a subshell so the watcher's exit and errexit work normally.
    set +e
    output=$( (source ./watch.sh vm-test "$@") 2>&1)
    code=$?
    set -e
    actual=$(grep -E '^(get|start|stop|ssh)$' <<<"$output" || true)
    if [[ $code != "$expected" || ${actual//$'\n'/ } != "$calls" ]]; then
        echo "$scenario: expected exit $expected and '$calls', got exit $code" >&2
        echo "$output" >&2
        exit 1
    fi
    echo "PASS $scenario"
}

check recovery 0 "get get start get get ssh"
check boot 0 "get ssh get ssh get ssh get ssh stop" --stop-on-success
check success 0 "get ssh stop" --stop-on-success
check unverified 1 "get ssh stop" --stop-on-success
check wrong-id 1 "get ssh stop" --stop-on-success
check failed 1 "get ssh" --stop-on-success
check signalled 1 "get ssh" --stop-on-success
check failed 1 "get ssh stop" --stop-on-exit
check signalled 1 "get ssh stop" --stop-on-exit
check success 0 "get ssh stop" --stop-on-exit
check no-ip 0 "get get ssh stop" --stop-on-exit
check start-error 0 "get start get ssh stop" --stop-on-exit
check no-capacity 1 "get start get start get get start get get get get"
check late-boot 0 "get start get start get ssh stop" --stop-on-success
WATCH_MINUTES=1 check no-capacity 1 "get start get start get get start"
check offline 1 "get get get"
check regular 1 "get"
