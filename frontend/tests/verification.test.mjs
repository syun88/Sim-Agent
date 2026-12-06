import assert from 'node:assert/strict'
import { test } from 'node:test'
import { placementMeasurement } from '../src/verification.ts'

test('point targets retain their numeric tolerance', () => {
  assert.deepEqual(placementMeasurement({ tolerance: .04 }), { label: 'Tolerance', value: '40.0 mm' })
})

test('circle results show the measured signed clearance, not a centre tolerance', () => {
  assert.deepEqual(placementMeasurement({ tolerance: null,
    placement_geometry: { contained: false, clearance_m: -.015 } }),
    { label: 'Placement clearance', value: '-15.0 mm' })
})

test('unknown containment does not turn null times 1000 into a false zero', () => {
  assert.deepEqual(placementMeasurement({ tolerance: null,
    placement_geometry: { contained: null, clearance_m: null } }),
    { label: 'Placement clearance', value: 'unknown' })
})
