from datetime import datetime

def is_likely_plant(top3_predictions: list, confidence_threshold: float = 0.15) -> bool:
    """
    Returns False if the top prediction's confidence is too low to trust —
    a signal the image is probably not a plant in our 50-class set.
    """
    top_confidence = float(top3_predictions[0][1])
    return top_confidence >= confidence_threshold


def get_current_season(latitude_hint=None):
    month = datetime.now().month
    # Northern hemisphere default (adjust if you want hemisphere-awareness)
    if month in [12, 1, 2]:
        return "winter"
    elif month in [3, 4, 5]:
        return "spring"
    elif month in [6, 7, 8]:
        return "summer"
    else:
        return "autumn"