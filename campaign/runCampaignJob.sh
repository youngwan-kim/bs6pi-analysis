#!/bin/bash
set -u

IDX=$1
LFN=$2
OUTDIR=$3
NEV=${4:--1}

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PRODUCTION=${BS6PI_PRODUCTION:-/u/user/youngwan/work/Bs6pi/production}
HLT_CFG=${BS6PI_HLT_CFG:-$PRODUCTION/configs/hltCampaign_cfg.py}

if [ ! -r "$HLT_CFG" ]; then
    echo "FATAL: HLT config not found at $HLT_CFG (generate it with cmsDriver first)" >&2
    exit 2
fi

SCRATCH=${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}
TC_DIRTY=$SCRATCH/dirty_${IDX}.root
TC=$SCRATCH/transcoded_${IDX}.root
NT=$SCRATCH/ntuple_${IDX}.root

cleanup() { rm -f "$TC_DIRTY" "$TC" "$NT"; }
trap cleanup EXIT

if [ -z "${X509_USER_PROXY:-}" ] || [ ! -r "${X509_USER_PROXY}" ]; then
    export X509_USER_PROXY=/tmp/x509up_u41157
fi
if [ ! -r "${X509_USER_PROXY}" ]; then
    echo "FATAL: no readable grid proxy at ${X509_USER_PROXY}" >&2
    exit 1
fi

(
  source /cvmfs/cms.cern.ch/cmsset_default.sh
  export SCRAM_ARCH=el9_amd64_gcc13
  cd /u/user/youngwan/work/Bs6pi/CMSSW_16_1_2/src || exit 1
  eval "$(scramv1 runtime -sh)"
  cd "$SCRATCH" || exit 1
  export TC_IN="root://cms-xrd-global.cern.ch/${LFN}"
  export TC_OUT="$TC_DIRTY"
  export TC_N="$NEV"
  cmsRun "$REPO/campaign/transcode_cfg.py"
)
rc=$?
if [ $rc -ne 0 ] || [ ! -s "$TC_DIRTY" ]; then
    echo "FATAL: transcode pass 1 failed (rc=$rc) for $LFN" >&2
    exit 10
fi

(
  source /cvmfs/cms.cern.ch/cmsset_default.sh
  export SCRAM_ARCH=el9_amd64_gcc13
  cd /u/user/youngwan/work/Bs6pi/CMSSW_16_1_2/src || exit 1
  eval "$(scramv1 runtime -sh)"
  cd "$SCRATCH" || exit 1
  n=$(python3 -c "
import ROOT
f = ROOT.TFile.Open('$TC_DIRTY')
print(f.Get('Events').GetEntries())
")
  if [ -z "$n" ] || [ "$n" -lt 2 ]; then
      echo "FATAL: pass 1 produced $n events for $LFN" >&2
      exit 1
  fi
  export RP_IN="$TC_DIRTY"
  export RP_OUT="$TC"
  export RP_N=$((n - 1))
  echo "pass 2: $n events in, $RP_N out (one short of EOF)"
  cmsRun "$REPO/campaign/repass_cfg.py"
)
rc=$?
if [ $rc -ne 0 ] || [ ! -s "$TC" ]; then
    echo "FATAL: transcode pass 2 failed (rc=$rc) for $LFN" >&2
    exit 11
fi
rm -f "$TC_DIRTY"

(
  source /cvmfs/cms.cern.ch/cmsset_default.sh
  export SCRAM_ARCH=el9_amd64_gcc13
  cd /u/user/youngwan/work/Bs6pi/CMSSW_20_0_0/src || exit 1
  eval "$(scramv1 runtime -sh)"
  L=$CMSSW_RELEASE_BASE/lib/$SCRAM_ARCH/scram_x86-64-v2
  export LD_PRELOAD=$L/libDataFormatsSiPixelDigi.so
  cd "$SCRATCH" || exit 1
  export HLT_IN="file:$TC"
  export HLT_OUT="$NT"
  [ "$NEV" != "-1" ] && export HLT_N="$NEV"
  cmsRun "$HLT_CFG"
)
rc=$?
if [ $rc -ne 0 ] || [ ! -s "$NT" ]; then
    echo "FATAL: HLT step failed (rc=$rc) for $LFN" >&2
    exit 20
fi

mkdir -p "$OUTDIR" 
if ! cp "$NT" "$OUTDIR/.part_${IDX}.inprogress" ||
   ! mv "$OUTDIR/.part_${IDX}.inprogress" "$OUTDIR/part_${IDX}.root"; then
    echo "FATAL: could not write $OUTDIR/part_${IDX}.root" >&2
    rm -f "$OUTDIR/.part_${IDX}.inprogress"
    exit 30
fi
echo "OK $LFN -> $OUTDIR/part_${IDX}.root"
