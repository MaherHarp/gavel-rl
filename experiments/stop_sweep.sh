#!/bin/sh
# Stop a running sweep and all of its run.py workers. Finished runs and saved models are kept.
# Matches only Python interpreter processes, so the shell that runs this script is never matched.
for p in $(ps -eo pid,args | grep -E "[Pp]ython.*experiments/(sweep|run)\.py" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
