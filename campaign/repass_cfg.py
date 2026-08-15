import FWCore.ParameterSet.Config as cms
import os
process = cms.Process("REPASS")
process.source = cms.Source("PoolSource",
    fileNames=cms.untracked.vstring("file:" + os.environ["RP_IN"]))
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(int(os.environ["RP_N"])))
process.out = cms.OutputModule("PoolOutputModule",
    fileName=cms.untracked.string(os.environ["RP_OUT"]),
    outputCommands=cms.untracked.vstring("keep *"),
    splitLevel=cms.untracked.int32(0))
process.e = cms.EndPath(process.out)
