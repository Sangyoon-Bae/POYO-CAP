"""Stage 1 of Neuropixels ingest: NWB -> per-session .npz (pynwb only, NO kirby).

Reads Allen Visual Coding Neuropixels NWB with pynwb, bins spikes to (T,N) counts at SR Hz
over the drifting-gratings span, and dumps a small .npz per session. Stage 2
(npx_stage2_npz_to_kirby.py, run in the kirby env) turns these into the CaPOYO dataroot.

Run with the pynwb env:
  HDF5_USE_FILE_LOCKING=FALSE /storage/bigdata/predictability_env/poyocap/bin/python \
    data/npx_stage1_nwb_to_npz.py --limit 1
"""

import argparse
import logging
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

logging.basicConfig(level=logging.INFO)

SR = 30.0
PAD = 2.0
TEMP_FREQ_MAP = {1.0: 0, 2.0: 1, 4.0: 2, 8.0: 3, 15.0: 4}


def select_units(nwb, n_units):
    u = nwb.units
    quality = np.asarray(u["quality"][:])
    fr = np.asarray(u["firing_rate"][:], dtype=float)
    good = np.where(quality == "good")[0]
    if good.size == 0:
        good = np.arange(len(u.id[:]))
    good = good[np.argsort(-fr[good])]
    return good[:n_units]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="/storage/bigdata/tws_datasets/allen_neuropixels_vcn")
    ap.add_argument("--out_dir", default="/storage/bigdata/predictability_env/neuropixels_npz")
    ap.add_argument("--n_units", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sess = sorted(d for d in os.listdir(args.input_dir)
                  if d.startswith("session_") and
                  os.path.isdir(os.path.join(args.input_dir, d)))
    if args.limit:
        sess = sess[: args.limit]

    for count, sd in enumerate(sess):
        sid = sd.replace("session_", "")
        out = os.path.join(args.out_dir, sid + ".npz")
        if os.path.exists(out):
            logging.info(f"[{count}] {sid} exists, skip")
            continue
        nwb_path = os.path.join(args.input_dir, sd, sd + ".nwb")
        if not os.path.exists(nwb_path):
            logging.warning(f"skip {sd}: no nwb")
            continue
        logging.info(f"[{count}/{len(sess)}] {sid}")
        try:
            io = NWBHDF5IO(nwb_path, "r", load_namespaces=True)
            nwb = io.read()

            dg = nwb.intervals["drifting_gratings_presentations"].to_dataframe()
            ori = pd.to_numeric(dg["orientation"], errors="coerce").values
            keep = ~np.isnan(ori)
            dg_start = dg["start_time"].values[keep].astype(np.float64)
            dg_end = dg["stop_time"].values[keep].astype(np.float64)
            dg_ori = (np.round(ori[keep] / 45.0).astype(np.int64)) % 8
            tf = pd.to_numeric(dg["temporal_frequency"], errors="coerce").values[keep]
            dg_tf = np.array([TEMP_FREQ_MAP.get(float(f), 0) for f in tf], dtype=np.int64)

            t0 = max(0.0, float(dg_start.min()) - PAD)
            t1 = float(dg_end.max()) + PAD
            edges = np.arange(t0, t1 + 1.0 / SR, 1.0 / SR)
            T = len(edges) - 1

            unit_idx = select_units(nwb, args.n_units)
            N = len(unit_idx)
            counts = np.zeros((T, N), dtype=np.float32)
            st_index = nwb.units["spike_times"]
            for j, ui in enumerate(unit_idx):
                st = np.asarray(st_index[int(ui)])
                st = st[(st >= t0) & (st < t1)]
                if st.size:
                    counts[:, j] = np.histogram(st, bins=edges)[0].astype(np.float32)

            np.savez_compressed(
                out,
                session_id=sid,
                counts=counts,
                sr=np.float64(SR),
                t0=np.float64(edges[0]),
                domain_end=np.float64(edges[0] + (T - 1) / SR),
                unit_ids=np.array([f"{sid}/u{int(i)}" for i in unit_idx]),
                dg_start=dg_start, dg_end=dg_end, dg_ori=dg_ori, dg_tf=dg_tf,
            )
            io.close()
            logging.info(f"    wrote {out}  counts{counts.shape} DG={len(dg_start)}")
        except Exception as e:
            logging.error(f"FAILED {sid}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
