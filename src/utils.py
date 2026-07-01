from datetime import datetime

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