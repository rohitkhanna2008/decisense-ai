export type CpcbZoneType = 'silence' | 'residential' | 'commercial' | 'industrial';

export type NoiseClassId =
  | 'vehicular_honking'
  | 'continuous_traffic'
  | 'construction_piling'
  | 'pa_loudspeaker'
  | 'ambient_baseline';

export type RiskTier = 'Low' | 'Moderate' | 'Critical';

export type TimeWindowFilter = 'night' | 'day' | 'all';

export type ScreenId =
  | 'map'
  | 'audio'
  | 'analytics'
  | 'compliance'
  | 'logger';

export interface StreetSegmentProperties {
  street_id: string;
  street_name: string;
  zone_type: Exclude<CpcbZoneType, 'industrial'>;
  L_eq_db: number;
  L_max_db: number;
  dominant_noise_source: NoiseClassId | string;
  sleep_disruption_score: number;
  risk_category: string;
  color_code: string;
  is_violation: boolean;
  statutory_limit_db: number;
  delta_db: number;
}

export interface StreetSegmentFeature {
  type: 'Feature';
  properties: StreetSegmentProperties;
  geometry: {
    type: 'LineString';
    coordinates: [number, number][]; // [lon, lat]
  };
}

export interface ScoredStreetsFeatureCollection {
  type: 'FeatureCollection';
  features: StreetSegmentFeature[];
}

export interface SilenceZoneProperties {
  id: string;
  name: string;
  category: string;
  buffer_radius_meters: number;
  cpcb_day_limit: number;
  cpcb_night_limit: number;
}

export interface SilenceZoneFeature {
  type: 'Feature';
  properties: SilenceZoneProperties;
  geometry: {
    type: 'Polygon';
    coordinates: [number, number][][]; // [[[lon, lat], ...]]
  };
}

export interface SilenceZonesFeatureCollection {
  type: 'FeatureCollection';
  features: SilenceZoneFeature[];
}

export interface AudioLogRecord {
  clip_id: string;
  wav_path: string;
  device_model: string;
  latitude: number;
  longitude: number;
  timestamp: string;
  time_window: string;
  zone_type: CpcbZoneType;
  L_eq_db: number;
  L_max_db: number;
  crest_factor_db: number;
  ground_truth_class: NoiseClassId;
  collector_name: string;
  hour: number;
  is_night: boolean;
}

export interface PerClassMetric {
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface ClassifierSummary {
  model_type: string;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
}

export interface ModelEvaluationReport {
  project: string;
  milestone: string;
  timestamp: string;
  dataset_sample_count: number;
  validation_strategy: string;
  inference_latency_ms_per_clip: number;
  primary_deep_classifier: ClassifierSummary;
  baseline_feature_classifier: ClassifierSummary;
  performance_gain_pct: number;
  per_class_metrics: Record<NoiseClassId, PerClassMetric>;
}

export interface CpcbZoneComplianceRow {
  zone_type: string;
  time_window: 'Day' | 'Night';
  sample_count: number;
  cpcb_limit_db: number;
  mean_l_eq_db: number;
  peak_l_max_db: number;
  mean_sleep_score: number;
  cpcb_violation_rate_pct: string;
}

export interface DeviceCalibrationEntry {
  device_model: string;
  reference_db: number;
  raw_measured_db: number;
  offset_db: number;
}

export interface SleepScoreBreakdown {
  score: number;
  tier: RiskTier;
  tierColor: string;
  categoryLabel: string;
  isViolation: boolean;
  deltaDb: number;
  statutoryLimit: number;
  eBase: number;
  pImpulse: number;
  crestFactor: number;
  wTime: number;
  isNight: boolean;
}

export interface SampleWavBenchmark {
  id: NoiseClassId;
  filename: string;
  channels: number;
  bits_per_sample: number;
  sample_rate: number;
  num_frames: number;
  duration_sec: number;
  L_eq_db: number;
  L_max_db: number;
  crest_factor_db: number;
  predicted_class: NoiseClassId;
  confidence: number;
  probabilities: Record<NoiseClassId, number>;
  features: {
    spectral_centroid: number;
    low_ratio: number;
    horn_ratio: number;
    zcr: number;
    rolloff: number;
  };
  audioUrl?: string;
}

export interface ParsedWavMetadata {
  fileName: string;
  fileSizeBytes: number;
  audioFormat: number;
  formatLabel: string;
  channels: number;
  sampleRate: number;
  bitsPerSample: number;
  durationSec: number;
  envelopeBins: number[];
}
