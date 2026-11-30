from pathlib import Path
import json
import sys
import os
from spectrum_encoder_module.data import DEFAULT_DATA
from spectrum_encoder_module.full_pipeline import run_pipeline

def main():
    tag, limit, batch, samples, workers = sys.argv[1:]
    root = Path("spectrum_encoder_module/artifacts")
    directory = root / tag
    summary = run_pipeline(
        DEFAULT_DATA, None, directory / "results.sqlite3",
        max_rows=int(limit), samples=int(samples), batch_size=256, compile_backend="eager",
        cuda_graph=True, decoder_batch_size=int(batch), oracle_only=True,
        prefix_attention=True, ranking_workers=int(workers),
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
