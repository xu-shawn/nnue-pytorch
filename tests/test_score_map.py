"""--score-map: the scores of the files a map names go through its curve as they are read."""

from pathlib import Path

import numpy as np

from data_loader.config import DataloaderSkipConfig
from data_loader.stream import (
    create_sparse_batch_stream,
    destroy_sparse_batch,
    destroy_sparse_batch_stream,
    fetch_next_sparse_batch,
)

DATA = str(Path(__file__).resolve().parent.parent / ".pgo" / "small.binpack")


def _scores(score_map):
    skip = DataloaderSkipConfig(
        filtered=True, random_fen_skipping=0, score_map=score_map
    )
    stream = create_sparse_batch_stream(
        b"Full_Threats+PP_3Wide+K32H3", 1, [DATA], 4096, True, skip
    )
    out = []
    for _ in range(4):
        batch = fetch_next_sparse_batch(stream)
        out.append(batch.contents.get_tensors("cpu")[5].view(-1).numpy().copy())
        destroy_sparse_batch(batch)
    destroy_sparse_batch_stream(stream)
    return np.concatenate(out)


def test_score_map(tmp_path):
    plain = _scores("")
    assert len(np.unique(plain)) > 100

    # one line: every piece count takes it
    table = tmp_path / "map.txt"
    table.write_text("# comment\npgo*small.binpack 16 -32000:77 32000:77\n")
    assert np.all(_scores(str(table)) == 77)

    # a piece count without a line takes the nearest one
    table.write_text(
        "pgo*small.binpack 8 -32000:100 32000:100\n"
        "pgo*small.binpack 24 -32000:200 32000:200\n"
    )
    mapped = _scores(str(table))
    assert set(np.unique(mapped)) == {100, 200}

    # between the knots the curve is linear: scores are halved
    table.write_text("small.binpack 16 -32000:-16000 32000:16000\n")
    halved = _scores(str(table))
    assert abs(np.median(np.abs(halved)) / np.median(np.abs(plain)) - 0.5) < 0.1

    # a map that names other files changes nothing
    table.write_text("some-other-file 16 -32000:0 32000:0\n")
    other = _scores(str(table))
    assert abs(np.median(np.abs(other)) / np.median(np.abs(plain)) - 1) < 0.1
    assert len(np.unique(other)) > 100
