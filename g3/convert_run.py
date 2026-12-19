"""Convert a single run dir (<log>/finance/<model>/<run>) to SFT jsonl.

Usage: python g3/convert_run.py <run_dir> <out.jsonl>
Dedupes by question name if the run dir contains multiple q* dirs.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import logs_to_sft


def main(run_dir, out_path):
    run_dir = pathlib.Path(run_dir)
    qdirs = sorted(p for p in run_dir.glob("q*") if p.is_dir())
    kept, rejected = 0, {}
    with open(out_path, "w", encoding="utf-8") as f:
        for q in qdirs:
            rec, why = logs_to_sft.convert_question(q)
            if rec is None:
                rejected[why] = rejected.get(why, 0) + 1
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}/{len(qdirs)} -> {out_path}")
    print("rejection reasons:", json.dumps(rejected, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
