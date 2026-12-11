import test from 'node:test'
import assert from 'node:assert/strict'
import { rankedPredictions } from '../src/utils/predictions.js'
import { buildReport } from '../src/utils/reports.js'

test('missing and malformed outputs cannot fabricate condition scores', () => {
  assert.deepEqual(rankedPredictions(null), [])
  assert.deepEqual(rankedPredictions({prediction:{top_3_predictions:[
    null, {class_name:'A',confidence:NaN}, {class_name:'B',confidence:2},
    {class_name:'C',confidence:-1}, {class_name:'D',confidence:'0.9'},
  ]}}), [])
})

test('rankings retain stored values without renormalizing the displayed subset', () => {
  const rows = rankedPredictions({prediction:{predicted_class:'A',confidence:.499,
    top_3_predictions:[{class_name:'B',confidence:.2},{class_name:'A',confidence:.499},{class_name:'C',confidence:.1}]}})
  assert.deepEqual(rows.map(r => [r.class_name,r.confidence]), [['A',.499],['B',.2],['C',.1]])
})

test('high scoring outputs cannot cause a stored treatment to enter the report', () => {
  const report = buildReport({prediction:{predicted_class:'Example',confidence:1},recommendation:{care_steps:['UNSAFE_OLD_PRESCRIPTION']}})
  assert.ok(report.includes('Example: 100.0% model score'))
  assert.ok(report.includes('not a prescription'))
  assert.ok(!report.includes('UNSAFE_OLD_PRESCRIPTION'))
})
