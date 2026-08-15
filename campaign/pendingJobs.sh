set -u

JOBLIST=$1
OUTDIR=$2

while IFS=, read -r idx lfn; do
    [ -z "${idx:-}" ] && continue
    if [ ! -s "$OUTDIR/part_${idx}.root" ]; then
        echo "${idx},${lfn}"
    fi
done < "$JOBLIST"
