#!/usr/bin/env bash
# Run the benchmark and log any other project's GPU job seen while it runs.
export HF_HOME="${HF_HOME:-$PWD/.hf}" PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1
: > contention.log
( while true; do
    powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object CommandLine -like '*Z82*' | ForEach-Object { (Get-Date -Format HH:mm:ss) + ' ' + \$_.ProcessId }" >> contention.log
    sleep 20
  done ) & watcher=$!
echo "start $(date +%T)" > run_times.log
{ python -u motion_test.py && python -u timing.py; } > results_run.log 2>&1; rc=$?
echo "end $(date +%T) exit $rc" >> run_times.log
kill $watcher
cat run_times.log; echo "other-job sightings: $(grep -c . contention.log)"
grep -v "Loading weights" results_run.log | tail -45
exit $rc
