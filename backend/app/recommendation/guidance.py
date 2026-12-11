"""Presentation policy for models that have not passed clinical triage validation.

A class score, a disease lookup, or an experimental binary output cannot establish
urgency. Keep this independent of all three. Raw predictions stay in research records.
"""

POLICY_VERSION = 'review-only-v1'

def review_guidance() -> dict:
    return {
        'policy_version': POLICY_VERSION,
        'status': 'review_required',
        'title': 'Unable to determine urgency',
        'label': 'Clinician review needed',
        'summary': 'This result is uncertain. The current model cannot reliably determine whether this skin concern needs urgent or routine care, even when its model score is high.',
        'next_step': 'Arrange an assessment with a qualified clinician or dermatologist. Do not use this result to delay care or choose a treatment.',
        'model_validated': False,
        'emergency_advice': 'If you have trouble breathing or swallowing, or sudden swelling around your eyes or lips, seek emergency medical care immediately.',
        'prompt_advice': 'A rash that spreads quickly, is painful, occurs with fever, or affects the eyes or mouth needs medical attention.',
        'symptom_note': 'General symptom guidance, not findings detected in your photo. The app has not assessed your symptoms.',
        'guidance_source': 'https://www.aad.org/public/everyday-care/itchy-skin/rash/rash-101',
    }
