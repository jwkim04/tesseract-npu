#!/usr/bin/env bash
# test_selftest_k4min.sh SELFTEST IMAGE OUT — ctest tools_selftest_sim_k4min: the checklist on the simulator
# configured as the reduced card image tsr_u200_k4 (TSR_SIM_VU=0 TSR_SIM_TMAX=8, docs/platform-u200.md §8.7):
# the core is built without the vector unit and attention, so CAPS reads 0, Q_DEPTH has no VU queue and T_MAX is 8.
# The identity registers must say so, and the checklist must pass on the sim and on the mock kind. CAPS bit 16 (MVM_DUAL, the
# MVM unit's dual weight stream) and bit 17 (QACT_PIPE, the pipelined A32 scales of QACT) are not VU features: TSR_SIM_VU=0 leaves
# them as TSR_SIM_CARD=k4dual, k4qpipe, TSR_SIM_MVM_DUAL or TSR_SIM_QACT_PIPE set them.
set -eu
SELFTEST=$1
IMAGE=$2
OUT=$3
rm -rf "$OUT"
mkdir -p "$OUT"

fail() { echo "test_selftest_k4min: FAIL: $*" >&2; exit 1; }

for kind in sim mock; do
    log="$OUT/$kind.log"
    rc=0
    env TSR_SIM_VU=0 TSR_SIM_TMAX=8 TSR_MOCK_TMAX=8 TSR_SIM_THREADS=4 "$SELFTEST" --device "$kind" --image "$IMAGE" \
        --mem-mib 8 -v >"$log" 2>&1 || rc=$?
    [ "$rc" -eq 0 ] || { tail -20 "$log" >&2; fail "$kind: tsr-selftest exit $rc"; }
    grep -q "CAPS 0x00000000" "$log" || fail "$kind: CAPS is not 0"
    grep -q "T_MAX 8" "$log" || fail "$kind: T_MAX is not 8"
    grep -q "VU 0, ATT 0" "$log" || fail "$kind: Q_DEPTH has a VU queue"
    grep -q " -> PASS" "$log" || fail "$kind: no PASS line"
    echo "$kind: CAPS 0, T_MAX 8, no VU queue, checklist passed"
done

# Each entry is "environment:CAPS:names", the names being what the identity line prints in parentheses ("" for CAPS 0).
for e in "TSR_SIM_CARD=k4dual:0x00010000:(MVM_DUAL)" "TSR_SIM_MVM_DUAL=1:0x00010000:(MVM_DUAL)" \
         "TSR_SIM_CARD=k4dual TSR_SIM_MVM_DUAL=0:0x00000000:" "TSR_SIM_CARD=k4qpipe:0x00030000:(MVM_DUAL QACT_PIPE)" \
         "TSR_SIM_QACT_PIPE=1:0x00020000:(QACT_PIPE)" "TSR_SIM_CARD=k4qpipe TSR_SIM_QACT_PIPE=0:0x00010000:(MVM_DUAL)"; do
    IFS=: read -r senv scaps snames <<<"$e"
    log="$OUT/sim_dual.log"
    rc=0
    env $senv TSR_SIM_VU=0 TSR_SIM_TMAX=8 TSR_SIM_THREADS=4 "$SELFTEST" --device sim --image "$IMAGE" --no-mem --no-kernel \
        --rate-n 0 -v >"$log" 2>&1 || rc=$?
    [ "$rc" -eq 0 ] || { tail -20 "$log" >&2; fail "sim $senv TSR_SIM_VU=0: tsr-selftest exit $rc"; }
    grep -q "CAPS $scaps${snames:+ $snames}" "$log" || fail "sim $senv TSR_SIM_VU=0: CAPS is not $scaps${snames:+ $snames}"
    grep -q "VU 0, ATT 0" "$log" || fail "sim $senv TSR_SIM_VU=0: Q_DEPTH has a VU queue"
    echo "sim $senv TSR_SIM_VU=0: CAPS $scaps${snames:+ $snames}, no VU queue"
done

# SW-141: the card configurations k4dual and k4qpipe bound the memory rate of the MVM cycle model to 1.4 weight beats per cycle and channel,
# TSR_SIM_MEM_RATE overrides it, k4full and the plain simulator leave the memory unbounded.
for e in "TSR_SIM_CARD=k4dual:1.4" "TSR_SIM_CARD=k4qpipe:1.4" "TSR_SIM_CARD=k4qpipe TSR_SIM_MEM_RATE=2:2" "TSR_SIM_CARD=k4full:" "TSR_SIM_MVM_DUAL=1:"; do
    IFS=: read -r senv want <<<"$e"
    log="$OUT/sim_rate.log"
    rc=0
    env $senv TSR_SIM_TMAX=8 TSR_SIM_THREADS=4 "$SELFTEST" --device sim --image "$IMAGE" --no-mem --no-kernel --rate-n 0 -v >"$log" 2>&1 || rc=$?
    [ "$rc" -eq 0 ] || { tail -20 "$log" >&2; fail "sim $senv: tsr-selftest exit $rc"; }
    if [ -n "$want" ]; then
        grep -q "schedule [a-z]*, memory rate $want\$" "$log" || fail "sim $senv: the memory rate is not $want"
    else
        ! grep -q "memory rate" "$log" || fail "sim $senv: the memory rate is bounded"
    fi
    echo "sim $senv: memory rate ${want:-unbounded}"
done
