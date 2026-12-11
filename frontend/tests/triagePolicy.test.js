import test from 'node:test'
import assert from 'node:assert/strict'
import { getTriage } from '../src/utils/triage.js'
import { buildReport, buildHistoryCsv } from '../src/utils/reports.js'

const legacy = {
  analysis_id: 42, created_at: '2026-12-10T10:00:00Z', input_type: 'image',
  prediction: { predicted_class: 'SECRET_DISEASE', confidence: .9999, top_3_predictions: [{class_name:'SECRET_ALTERNATIVE',confidence:.9}] },
  recommendation: { risk: 'low', summary: 'SECRET_OLD_SUMMARY', care_steps: ['SECRET_DRUG'] },
  risk_level: 'low', predicted_class:'SECRET_DISEASE', confidence:.9999,
  journal:{tracking_label:'Left arm',notes:'Started yesterday'},
}

test('high confidence and historical low risk never grant routine clearance', () => {
  for (const confidence of [.1,.499,.6,.99,1]) {
    const result = getTriage({...legacy,prediction:{...legacy.prediction,confidence}})
    assert.equal(result.status,'review_required')
    assert.equal(result.model_validated,false)
  }
})
test('unsupported or falsely validated triage payloads fall back to review', () => {
  assert.equal(getTriage({triage:{status:'routine',model_validated:true}}).status,'review_required')
  assert.equal(getTriage(null).status,'review_required')
})
test('analysis report includes qualified predictions but excludes legacy treatments', () => {
  const report = buildReport(legacy)
  assert.ok(report.includes('SECRET DISEASE') && report.includes('SECRET ALTERNATIVE'))
  assert.ok(report.includes('UNCONFIRMED MODEL OUTPUT') && report.includes('not a prescription'))
  assert.ok(!report.includes('SECRET_DRUG') && !report.includes('SECRET_OLD_SUMMARY'))
  assert.ok(!report.includes('Low Risk'))
  assert.ok(report.includes('Started yesterday'))
})
test('history CSV uses the same policy and keeps notes', () => {
  const csv = buildHistoryCsv([legacy])
  assert.ok(csv.includes('SECRET_DISEASE') && !csv.includes('SECRET_DRUG'))
  assert.ok(csv.includes('Model suggestion (unconfirmed)') && !csv.includes('0.9999'))
  assert.ok(csv.includes('Clinician review needed') && csv.includes('Left arm'))
  assert.ok(csv.includes('Started yesterday'))
})
test('CSV guards spreadsheet formulas in user-entered observations', () => {
  assert.ok(buildHistoryCsv([{...legacy,journal:{notes:'=1+1'}}]).includes("'=1+1"))
})
