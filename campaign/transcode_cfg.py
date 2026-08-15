import FWCore.ParameterSet.Config as cms
import os

process = cms.Process("TRANSCODE")
process.source = cms.Source(
    "PoolSource",
    fileNames=cms.untracked.vstring(os.environ["TC_IN"]),
)
process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(int(os.environ.get("TC_N", "5"))))

process.source.inputCommands = cms.untracked.vstring(
    "drop *",
    "keep Phase2TrackerDigiedmDetSetVector_mix_Tracker_*",
    "keep PixelDigiedmDetSetVector_simSiPixelDigis_Pixel_*",
    "keep *_l1tTTTracksFromTrackletEmulation_*_*",
    "keep *_TTStubsFromPhase2TrackerDigis_*_*",
    "keep recoGenParticles_genParticles_*_*",
    "keep ints_genParticles_*_*",
)
process.source.dropDescendantsOfDroppedBranches = cms.untracked.bool(False)

process.out = cms.OutputModule(
    "PoolOutputModule",
    fileName=cms.untracked.string(os.environ["TC_OUT"]),
    outputCommands=cms.untracked.vstring(
        "drop *",
        #  inputs to the Phase-2 HLT tracking 
        "keep Phase2TrackerDigiedmDetSetVector_mix_Tracker_*",
        "keep PixelDigiedmDetSetVector_simSiPixelDigis_Pixel_*",
        #  L1 tracks, CLUE input 
        "keep *_l1tTTTracksFromTrackletEmulation_*_*",
        "keep *_TTStubsFromPhase2TrackerDigis_*_*",
        # genlevel truth for matching 
        "keep recoGenParticles_genParticles_*_*",
        "keep ints_genParticles_*_*",

    ),
    splitLevel=cms.untracked.int32(0),
)
process.e = cms.EndPath(process.out)
