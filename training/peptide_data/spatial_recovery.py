from training.molsight_visible.model import decode_visible


def recover_visible(head, encoded, peaks, scores, image_size, attempts):
    if attempts <= 0 or peaks.shape[1] <= 1:
        return None
    choices = {}
    for index in scores.argsort(stable=True)[:attempts].tolist():
        kept = list(range(peaks.shape[1]))
        kept.pop(index)
        points = peaks[:, kept]
        candidate = decode_visible(points, head.read(encoded, points, image_size))
        if candidate["parse_success"]:
            choices[candidate["smiles"]] = candidate
            if len(choices) > 1:
                return None
    return next(iter(choices.values()), None)


def decode_with_recovery(head, encoded, image_size, attempts):
    try:
        peaks, scores = head.peaks(encoded)
        count = peaks.shape[1]
        baseline = (
            decode_visible(peaks, head.read(encoded, peaks, image_size))
            if count
            else {}
        )
    except ValueError as error:
        return None, getattr(error, "count", None) or 0, {}, None
    recovered = (
        None
        if baseline.get("parse_success")
        else recover_visible(head, encoded, peaks, scores, image_size, attempts)
    )
    return peaks, count, baseline, recovered
