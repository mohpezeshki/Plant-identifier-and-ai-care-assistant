def build_care_prompt(prediction_data: dict) -> list[dict]:
    """
    Takes CNN prediction + context dict and returns the messages list
    ready for tokenizer.apply_chat_template().

    Expected input shape:
    {
        'top3_predictions': [(species_str, confidence_str), ...],
        'user_location': str,
        'current_season': str,
    }
    """
    top3 = prediction_data['top3_predictions']
    location = prediction_data['user_location']
    season = prediction_data['current_season']

    predictions_lines = "\n".join(
        f"{i+1}. {species} — {confidence}"
        for i, (species, confidence) in enumerate(top3)
    )

    if len(top3) < 3:
        raise ValueError("Expected top3_predictions to contain at least 3 predictions.")
    
    if any(not isinstance(species, str) or not isinstance(confidence, str) for species, confidence in top3):
        raise ValueError("Each prediction must be a tuple of (species_str, confidence_str).")
    
    confidences = [float(conf) for _, conf in top3]
    top_confidence = confidences[0]
    confidence_spread = max(confidences) - min(confidences)
    is_uncertain = top_confidence < 0.40 or confidence_spread < 0.05

    uncertainty_note = (
        "Note: the top-3 confidences are very close together and/or low — "
        "treat this as a genuinely uncertain identification, not a confident one."
        if is_uncertain else
        "Note: the top prediction has a clear confidence lead over the alternatives."
    )

    system_prompt = """You are a houseplant care assistant. You receive CNN species predictions \
        (which may be uncertain) along with the user's location and season. Generate care advice as \
        valid JSON matching the schema below. No text outside the JSON object.

        If the top prediction's confidence is low (below 0.40) or the top-3 predictions are close to \
        each other, you MUST reflect that uncertainty in "confidence_note" and consider mentioning \
        the alternative species briefly rather than asserting the top prediction as fact.

        Never guess on toxicity_to_pets if you are not confident — use "uncertain" rather than a guess.

        JSON schema:
        {
        "species_common_name": string,
        "species_scientific_name": string,
        "confidence_note": string,
        "toxicity_to_pets": "toxic" | "non-toxic" | "uncertain",
        "toxicity_details": string or null,
        "care_schedule": [
            {"day_range": string, "watering": string, "light": string, "notes": string}
        ],
        "season_specific_notes": string
        }
        """

    user_prompt = f"""CNN predictions (species, confidence):
        {predictions_lines}

        User location: {location}
        Current season: {season}

        Generate the care advice JSON. {uncertainty_note}"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]