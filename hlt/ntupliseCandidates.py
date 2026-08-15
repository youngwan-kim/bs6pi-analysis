#!/usr/bin/env python3
import argparse
import glob
import math
import os
import numpy as np

from DataFormats.FWLite import Events, Handle


MATCH_WPS = [("", 0.03, 0.5), ("05", 0.05, 0.5), ("10", 0.10, 0.5),
             ("Loose", 0.10, 2.0)]

CUTFLOW_NAMES = [
    "tauTriplets", "tauCharge", "tauDeltaR", "tauMass", "tauPt", "tauFitCap",
    "tauVertexInvalid", "tauVertexChi2", "tauFlightSig", "tauAccepted",
    "bsPairs", "bsCharge", "bsOverlap", "bsDeltaZ", "bsMass", "bsPt",
    "bsFitCap", "bsVertexInvalid", "bsVertexChi2", "bsAccepted",
    "tauCone",
]

PION_PDGID = 211
BS_PDGID = 531
TAU_PDGID = 15


def delta_r(eta1, phi1, eta2, phi2):
    deta = eta1 - eta2
    dphi = math.acos(math.cos(phi1 - phi2))
    return math.hypot(deta, dphi)


def sum_p4(particles):
    """(px, py, pz, E) sum. Returns zeros for an empty list."""
    px = sum(p.px() for p in particles)
    py = sum(p.py() for p in particles)
    pz = sum(p.pz() for p in particles)
    e = sum(p.energy() for p in particles)
    return px, py, pz, e


def p4_pt_mass(p4):
    px, py, pz, e = p4
    pt = math.hypot(px, py)
    m2 = e * e - (px * px + py * py + pz * pz)
    return pt, math.sqrt(m2) if m2 > 0 else 0.0


def gen_bs_pions(gen_particles):
    out = []
    for particle in gen_particles:
        if abs(particle.pdgId()) != BS_PDGID:
            continue
        if any(abs(particle.daughter(i).pdgId()) == BS_PDGID for i in range(particle.numberOfDaughters())):
            continue

        pions = []
        stack = [particle.daughter(i) for i in range(particle.numberOfDaughters())]
        while stack:
            node = stack.pop()
            if abs(node.pdgId()) == PION_PDGID and node.status() == 1:
                pions.append(node)
                continue
            for i in range(node.numberOfDaughters()):
                stack.append(node.daughter(i))

        taus = [particle.daughter(i) for i in range(particle.numberOfDaughters())
                if abs(particle.daughter(i).pdgId()) == TAU_PDGID]
        if taus:
            out.append((particle, pions, taus))
    return out


def match_to_gen(reco_pions, gen_pions, max_dr=0.03, max_rel_pt=0.5):
    used = set()
    matched = 0
    for eta, phi, pt in reco_pions:
        best, best_dr = None, max_dr
        for idx, gen in enumerate(gen_pions):
            if idx in used:
                continue
            dr = delta_r(eta, phi, gen.eta(), gen.phi())
            if dr < best_dr and abs(pt - gen.pt()) / max(gen.pt(), 1e-6) < max_rel_pt:
                best, best_dr = idx, dr
        if best is not None:
            used.add(best)
            matched += 1
    return matched


def count_gen_pions_found(gen_pions, reco_pions, max_dr, max_rel_pt):
    used = set()
    found = 0
    for gen in gen_pions:
        best, best_dr = None, max_dr
        for idx, (eta, phi, pt) in enumerate(reco_pions):
            if idx in used:
                continue
            if abs(pt - gen.pt()) / max(gen.pt(), 1e-6) > max_rel_pt:
                continue
            dr = delta_r(eta, phi, gen.eta(), gen.phi())
            if dr < best_dr:
                best, best_dr = idx, dr
        if best is not None:
            used.add(best)
            found += 1
    return found


def match_l1_tracks_to_pions(l1_tracks, gen_pions, max_dr=0.05, max_rel_pt=0.7):
    out = []
    used = set()
    for gen in gen_pions:
        best, best_dr = None, max_dr
        for idx, trk in enumerate(l1_tracks):
            if idx in used:
                continue
            mom = trk.momentum()
            pt = mom.perp()
            if abs(pt - gen.pt()) / max(gen.pt(), 1e-6) > max_rel_pt:
                continue
            dr = delta_r(mom.eta(), mom.phi(), gen.eta(), gen.phi())
            if dr < best_dr:
                best, best_dr = idx, dr
        if best is not None:
            used.add(best)
            out.append(l1_tracks[best])
        else:
            out.append(None)
    return out


def run(indir, sample, outdir, chunk=0, nchunks=1):
    files = sorted(glob.glob(os.path.join(indir, "part_*.root")))
    if not files:
        raise SystemExit(f"no part_*.root under {indir}")
    if nchunks > 1:
        files = files[chunk::nchunks]
        sample = f"{sample}__chunk{chunk:03d}"
    print(f"{sample}: {len(files)} files")

    handles = {
        "bs": (Handle("std::vector<reco::VertexCompositeCandidate>"),
               ("hltBsTauTauCandidateProducer", "Bs", "HLTX")),
        "taus": (Handle("std::vector<reco::VertexCompositeCandidate>"),
                 ("hltBsTauTauCandidateProducer", "Taus", "HLTX")),
        "pions": (Handle("std::vector<reco::RecoChargedCandidate>"),
                  ("hltBsTauTauTrackSelector", "", "HLTX")),
        "clusters": (Handle("std::vector<l1t::TkJet>"),
                     ("l1tTrackClustersCLUE", "L1TrackClusters", "HLTX")),
        "bsp": (Handle("reco::BeamSpot"), ("hltOnlineBeamSpot", "", "HLTX")),
        "gen": (Handle("std::vector<reco::GenParticle>"), ("genParticles", "", "HLT")),
        "cutflow": (Handle("std::vector<unsigned int>"),
                    ("hltBsTauTauCandidateProducer", "Cutflow", "HLTX")),
        "dxymin": (Handle("std::vector<float>"),
                   ("hltBsTauTauCandidateProducer", "PionDxySigMin", "HLTX")),
        "dxymax": (Handle("std::vector<float>"),
                   ("hltBsTauTauCandidateProducer", "PionDxySigMax", "HLTX")),
        "l1tracks": (Handle("std::vector<TTTrack<edm::Ref<edm::DetSetVector<Phase2TrackerDigi>,"
                            "Phase2TrackerDigi,edm::refhelper::FindForDetSetVector"
                            "<Phase2TrackerDigi> > > >"),
                     ("l1tGTTInputProducer", "Level1TTTracksConverted", "HLTX")),
    }

    ev_rows = []
    cand_rows = []
    gen_rows = []

    events = Events(files)
    id_base = chunk * 100_000_000

    for ievent_local, event in enumerate(events):
        ievent = id_base + ievent_local
        got = {}
        for key, (handle, tag) in handles.items():
            try:
                event.getByLabel(tag, handle)
                got[key] = handle.product() if handle.isValid() else None
            except Exception:
                got[key] = None

        beamspot = got.get("bsp")
        bx, by = (beamspot.x0(), beamspot.y0()) if beamspot else (0.0, 0.0)

        clusters = got.get("clusters") or []
        cluster_pts = [c.pt() for c in clusters]
        n_seed = sum(1 for c in clusters if c.pt() > 20.0 and abs(c.eta()) < 2.3 and c.ntracks() >= 6)

        best_match = -1
        best_match_seed = -1

        gen_bs = []
        if got.get("gen") is not None:
            gen_bs = gen_bs_pions(got["gen"])
        l1_tracks = got.get("l1tracks")

        pions_coll = got.get("pions") or []
        reco_pion_kin = [(p.eta(), p.phi(), p.pt()) for p in pions_coll]
        for bs, pions, taus in gen_bs:
            tau_pt, tau_mass = p4_pt_mass(sum_p4(taus))
            vis_pt, vis_mass = p4_pt_mass(sum_p4(pions))
            n_l1 = -1
            l1_pt_min = -1.0
            l1_d0_max = -1.0
            l1_z0_spread = -1.0
            if l1_tracks is not None and pions:
                matches = match_l1_tracks_to_pions(list(l1_tracks), pions)
                found = [t for t in matches if t is not None]
                n_l1 = len(found)
                if found:
                    l1_pt_min = min(t.momentum().perp() for t in found)
                    l1_d0_max = max(abs(t.d0()) for t in found)
                    z0s = [t.z0() for t in found]
                    l1_z0_spread = max(z0s) - min(z0s)

            found = [count_gen_pions_found(pions, reco_pion_kin, dr, rel)
                     for _sfx, dr, rel in MATCH_WPS]

            gen_rows.append((ievent, bs.pt(), bs.eta(), bs.mass(), len(pions),
                             min((p.pt() for p in pions), default=0.0),
                             tau_pt, tau_mass, len(taus), vis_pt, vis_mass,
                             n_l1, l1_pt_min, l1_d0_max, l1_z0_spread, *found))

        all_gen_pions = [p for _, pions, _ in gen_bs for p in pions]

        if all_gen_pions and clusters:
            for cluster in clusters:
                ptrs = cluster.trkPtrs()

                if not all(p.isAvailable() for p in ptrs):
                    break  
                tracks = [(p.momentum().eta(), p.momentum().phi(), p.momentum().perp())
                          for p in ptrs]
                n = match_to_gen(tracks, all_gen_pions, max_dr=0.05, max_rel_pt=0.7)
                best_match = max(best_match, n)
                if cluster.pt() > 20.0 and abs(cluster.eta()) < 2.3 and cluster.ntracks() >= 6:
                    best_match_seed = max(best_match_seed, n)

        bs_cands = got.get("bs") or []
        dxy_min = got.get("dxymin")
        dxy_max = got.get("dxymax")
        if dxy_min is None or len(dxy_min) != len(bs_cands):
            dxy_min = [-1.0] * len(bs_cands)
        if dxy_max is None or len(dxy_max) != len(bs_cands):
            dxy_max = [-1.0] * len(bs_cands)
        taus = got.get("taus") or []

        n_l1_tracks = -1
        l1_track_pt_min = -1.0
        n_l1_above_1 = -1
        if l1_tracks is not None:
            pts = [t.momentum().perp() for t in l1_tracks]
            n_l1_tracks = len(pts)
            if pts:
                l1_track_pt_min = min(pts)
                n_l1_above_1 = sum(1 for p in pts if p > 1.0)

        cutflow = got.get("cutflow")
        if cutflow is not None and len(cutflow) > 0:
            cf = [float(x) for x in cutflow][:len(CUTFLOW_NAMES)]
            cf += [-1.0] * (len(CUTFLOW_NAMES) - len(cf))
        else:
            cf = [-1.0] * len(CUTFLOW_NAMES)

        ev_rows.append((ievent, len(clusters), n_seed, max(cluster_pts, default=0.0),
                        len(pions_coll), len(taus), len(bs_cands), len(gen_bs),
                        best_match, best_match_seed,
                        n_l1_tracks, l1_track_pt_min, n_l1_above_1, *cf))

        for icand, cand in enumerate(bs_cands):
            if cand.numberOfDaughters() != 2:
                continue
            t1, t2 = cand.daughter(0), cand.daughter(1)

            reco_pions = []
            for tau in (t1, t2):
                for i in range(tau.numberOfDaughters()):
                    d = tau.daughter(i)
                    reco_pions.append((d.eta(), d.phi(), d.pt()))
            if len(reco_pions) != 6:
                continue

            if all_gen_pions:
                matched_wps = [match_to_gen(reco_pions, all_gen_pions, dr, rel)
                               for _sfx, dr, rel in MATCH_WPS]
            else:
                matched_wps = [0] * len(MATCH_WPS)
            matched = matched_wps[0]

            dx, dy = cand.vx() - bx, cand.vy() - by
            lxy = math.hypot(dx, dy)
            t1_lxy = math.hypot(t1.vx() - bx, t1.vy() - by)
            t2_lxy = math.hypot(t2.vx() - bx, t2.vy() - by)

            if lxy > 0:
                cos_point = (dx * math.cos(cand.phi()) + dy * math.sin(cand.phi())) / lxy
            else:
                cos_point = -2.0
            norm_chi2 = cand.vertexChi2() / cand.vertexNdof() if cand.vertexNdof() > 0 else 999.0
            t1_chi2 = t1.vertexChi2() / t1.vertexNdof() if t1.vertexNdof() > 0 else 999.0
            t2_chi2 = t2.vertexChi2() / t2.vertexNdof() if t2.vertexNdof() > 0 else 999.0

            pion_pts = sorted((p[2] for p in reco_pions), reverse=True)

            cand_rows.append((
                ievent,
                cand.mass(), cand.pt(), cand.eta(), norm_chi2, lxy,
                t1.mass(), t2.mass(), min(t1.pt(), t2.pt()), max(t1.pt(), t2.pt()),
                max(t1_chi2, t2_chi2), min(t1_lxy, t2_lxy),
                abs(t1.vz() - t2.vz()),
                delta_r(t1.eta(), t1.phi(), t2.eta(), t2.phi()),
                pion_pts[-1], pion_pts[0],
                cos_point,
                math.hypot(t1.vx() - t2.vx(), t1.vy() - t2.vy()),
                float(dxy_min[icand]), float(dxy_max[icand]),
                *matched_wps,
            ))

        if (ievent_local + 1) % 5000 == 0:
            print(f"  {ievent_local + 1} events, {len(cand_rows)} candidates", flush=True)

    ev_cols = ("event nClusters nSeedClusters leadClusterPt nPions nTaus nBs nGenBs "
               "clusterGenMatchBest clusterGenMatchBestSeed "
               "nL1Tracks l1TrackPtMin nL1TracksAbove1").split()
    ev_cols += [f"cf_{name}" for name in CUTFLOW_NAMES]
    cand_cols = ("event mass pt eta normChi2 lxy tau1Mass tau2Mass tauPtMin tauPtMax "
                 "tauNormChi2Max tauLxyMin tauDz tauDeltaR pionPtMin pionPtMax "
                 "cosPoint tauVtxDxy pionDxySigMin pionDxySigMax").split()
    cand_cols += [f"nMatched{sfx}" for sfx, _dr, _rel in MATCH_WPS]
    gen_cols = ("event genPt genEta genMass nGenPions genPionPtMin "
                "genTauPairPt genTauPairMass nGenTaus genVisPt genVisMass "
                "nPionsWithL1Track l1PionPtMin l1PionAbsD0Max l1PionZ0Spread").split()
    gen_cols += [f"nGenPionsFound{sfx}" for sfx, _dr, _rel in MATCH_WPS]

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"cands_{sample}.npz")
    np.savez_compressed(
        path,
        events=np.array(ev_rows, dtype=np.float64).reshape(-1, len(ev_cols)),
        cands=np.array(cand_rows, dtype=np.float64).reshape(-1, len(cand_cols)),
        gen=np.array(gen_rows, dtype=np.float64).reshape(-1, len(gen_cols)),
        event_cols=np.array(ev_cols),
        cand_cols=np.array(cand_cols),
        gen_cols=np.array(gen_cols),
    )
    print(f"{sample}: {len(ev_rows)} events, {len(cand_rows)} Bs candidates, "
          f"{len(gen_rows)} generated Bs -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--out", default="/u/user/youngwan/work/Bs6pi/hlt/ntuples")
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--nchunks", type=int, default=1,
                        help="split the input files across N processes; merge with mergeNtuples.py")
    args = parser.parse_args()
    run(args.indir, args.sample, args.out, args.chunk, args.nchunks)


if __name__ == "__main__":
    main()
