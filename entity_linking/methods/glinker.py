import time
from collections import Counter

from glinker import ProcessorFactory

from ..config import GLINKER_MODEL


def glinker_entities(row):
    entities = []
    for candidate in row.candidates:
        label = (candidate["label"] or "").strip()
        aliases = list(candidate["aliases"] or [])
        if not label:
            label = aliases[0] if aliases else candidate["qid"]
        entities.append(
            {
                "entity_id": candidate["qid"],
                "label": label,
                "aliases": aliases,
                "description": (candidate["description"] or "").strip(),
                "popularity": 11 - candidate["rank"],
            }
        )
    return entities


def glinker_prompt(entity):
    if entity["description"]:
        return f"{entity['label']}: {entity['description']}"
    return entity["label"]


def glinker_model_rankings(df, model_name=GLINKER_MODEL, threshold=0.0):
    start = time.perf_counter()
    executor = ProcessorFactory.create_simple(
        model_name=model_name, threshold=threshold
    )
    model = executor.processors["l3"].component.model
    rankings = []
    for row in df.itertuples():
        entities = glinker_entities(row)
        if not entities:
            rankings.append([])
            continue
        prompts = [glinker_prompt(entity) for entity in entities]
        counts = Counter(prompts)
        prompts = [
            f"{prompt} [{entity['entity_id']}]" if counts[prompt] > 1 else prompt
            for prompt, entity in zip(prompts, entities)
        ]
        predictions = model.predict_entities(
            row.sentence,
            prompts,
            flat_ner=True,
            threshold=threshold,
            multi_label=True,
            input_spans=[[{"start": row.start, "end": row.end}]],
        )
        scores = {}
        for prediction in predictions:
            scores[prediction["label"]] = max(
                scores.get(prediction["label"], 0.0), prediction["score"]
            )
        ranked = sorted(
            zip(entities, prompts),
            key=lambda pair: (-scores.get(pair[1], 0.0), -pair[0]["popularity"]),
        )
        rankings.append(
            [
                (scores.get(prompt, 0.0), entity["entity_id"])
                for entity, prompt in ranked
            ]
        )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return rankings, elapsed_ms
