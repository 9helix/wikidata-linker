import time

from ..config import CROSS_ENCODER_MODEL
from ..encoders import build_candidate_pairs, score_pairs_cross_encoder
from ..ranking import rankings_from_scores


def cross_encoder_rankings(df, model_name=CROSS_ENCODER_MODEL, batch_size=32):
    start = time.perf_counter()
    scored = score_pairs_cross_encoder(
        build_candidate_pairs(df),
        model_name=model_name,
        batch_size=batch_size,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return rankings_from_scores(df, scored), elapsed_ms
