"""Stage 2 of Neuropixels ingest: per-session .npz -> CaPOYO dataroot (kirby env, NO pynwb).

Turns Stage-1 .npz files into the exact kirby/CaPOYO on-disk format (calcium_traces slot holds
binned spike counts), so the verified CaPOYO model/config/sbatch stack runs unchanged.

Run with the kirby env:
  HDF5_USE_FILE_LOCKING=FALSE /storage/bigdata/predictability_env/poyocap310/bin/python \
    data/npx_stage2_npz_to_kirby.py --limit 1
"""

import argparse
import datetime
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from kirby.taxonomy import Species, Sex, Cre_line, Task, SubjectDescription
from kirby.data import Data, RegularTimeSeries, Interval, DatasetBuilder, ArrayDict

logging.basicConfig(level=logging.INFO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", default="/storage/bigdata/predictability_env/neuropixels_npz")
    ap.add_argument("--output_dir",
                    default="/storage/bigdata/predictability_env/neuropixels_processed/"
                            "allen_brain_observatory_neuropixels")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    db = DatasetBuilder(
        raw_folder_path=args.npz_dir,
        processed_folder_path=args.output_dir,
        experiment_name="allen_brain_observatory_neuropixels",
        origin_version="vcn",
        derived_version="0.0.1",
        source="https://portal.brain-map.org/explore/circuits/visual-coding-neuropixels",
        description="Allen Visual Coding Neuropixels, spikes binned to counts, "
                    "drifting-gratings orientation task.",
    )

    files = sorted(f for f in os.listdir(args.npz_dir) if f.endswith(".npz"))
    if args.limit:
        files = files[: args.limit]

    for count, fn in enumerate(files):
        z = np.load(os.path.join(args.npz_dir, fn), allow_pickle=True)
        sid = str(z["session_id"])
        logging.info(f"[{count}/{len(files)}] {sid}")
        try:
            sr = float(z["sr"]); t0 = float(z["t0"]); dend = float(z["domain_end"])
            counts = z["counts"].astype(np.float32)
            cal = RegularTimeSeries(
                df_over_f=counts,
                sampling_rate=sr,
                domain=Interval(np.array([t0]), np.array([dend])),
            )
            units = ArrayDict(id=np.asarray(z["unit_ids"]).astype(str))
            start = z["dg_start"].astype(np.float64)
            end = z["dg_end"].astype(np.float64)
            dg = Interval(
                start=start,
                end=end,
                timestamps=(start + end) / 2.0,
                orientation=z["dg_ori"].astype(np.int64),
                temp_freq=z["dg_tf"].astype(np.int64),
                timekeys=["start", "end", "timestamps"],
            )
            with db.new_session() as session:
                session.register_subject(SubjectDescription(
                    id=sid, species=Species.MUS_MUSCULUS, sex=Sex.UNKNOWN,
                    cre_line=Cre_line.SLC17A7_IRES2_CRE,  # metadata only; embeddings off
                ))
                session.register_session(
                    id=sid, recording_date=datetime.datetime(2019, 1, 1),
                    task=Task.DISCRETE_VISUAL_CODING,
                )
                session.register_sortset(id=sid, units=units)
                data = Data(calcium_traces=cal, units=units,
                            drifting_gratings=dg, domain=cal.domain)
                session.register_data(data)
                tr, va, te = dg.split([0.7, 0.1, 0.2], shuffle=True, random_seed=42)
                session.register_split("train", tr)
                session.register_split("valid", va)
                session.register_split("test", te)
                session.save_to_disk()
        except Exception as e:
            logging.error(f"FAILED {sid}: {type(e).__name__}: {e}")

    db.finish()


if __name__ == "__main__":
    main()
