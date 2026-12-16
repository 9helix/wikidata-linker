def rankings_from_scores(df, scored):
    rankings = []
    offset = 0
    for row in df.itertuples():
        count = len(row.candidates)
        ranked = sorted(
            ((item["score"], item["qid"]) for item in scored[offset : offset + count]),
            key=lambda pair: pair[0],
            reverse=True,
        )
        rankings.append(ranked)
        offset += count
    return rankings
