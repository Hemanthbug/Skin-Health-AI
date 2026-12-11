// Safe fallback for old records and stale navigation state. No class-score cutoff
// is allowed to assign an urgency tier until a model passes clinical validation.
export const REVIEW_GUIDANCE = Object.freeze({
  policy_version: 'review-only-v1', status: 'review_required', model_validated: false,
  title: 'Unable to determine urgency', label: 'Clinician review needed',
  summary: 'This result is uncertain. The current model cannot reliably determine whether this skin concern needs urgent or routine care, even when its model score is high.',
  next_step: 'Arrange an assessment with a qualified clinician or dermatologist. Do not use this result to delay care or choose a treatment.',
  emergency_advice: 'If you have trouble breathing or swallowing, or sudden swelling around your eyes or lips, seek emergency medical care immediately.',
  prompt_advice: 'A rash that spreads quickly, is painful, occurs with fever, or affects the eyes or mouth needs medical attention.',
  symptom_note: 'General symptom guidance, not findings detected in your photo. The app has not assessed your symptoms.',
  guidance_source: 'https://www.aad.org/public/everyday-care/itchy-skin/rash/rash-101',
})

export function getTriage(data) {
  const t = data?.triage
  if (t?.policy_version === REVIEW_GUIDANCE.policy_version && t.status === 'review_required' && t.model_validated === false) {
    return { ...REVIEW_GUIDANCE, ...t }
  }
  return REVIEW_GUIDANCE
}
