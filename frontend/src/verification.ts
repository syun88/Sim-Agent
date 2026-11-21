import type { Verification } from './types'

export function placementMeasurement(verification: Pick<Verification, 'tolerance' | 'placement_geometry'> | null) {
  const geometry = verification?.placement_geometry
  const value = geometry ? geometry.clearance_m : verification?.tolerance
  return { label: geometry ? 'Placement clearance' : 'Tolerance',
    value: value == null ? 'unknown' : `${(value * 1000).toFixed(1)} mm` }
}
