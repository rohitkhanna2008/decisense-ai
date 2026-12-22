import scoredStreetsRaw from '../data/decisense_scored_streets.geojson?raw';
import silenceZonesRaw from '../data/silence_zones.geojson?raw';
import audioLogsRaw from '../data/chennai_audio_logs.csv?raw';
import cpcbSummaryRaw from '../data/cpcb_zone_compliance_summary.csv?raw';
import modelEvalJson from '../data/model_evaluation_report.json';
import deviceCalibrationJson from '../data/device_calibration.json';
import sampleWavBenchmarksJson from '../data/sample_wav_benchmarks.json';
import ambientBaselineWavUrl from '../data/sample_wavs/ambient_baseline.wav?url';
import constructionPilingWavUrl from '../data/sample_wavs/construction_piling.wav?url';
import continuousTrafficWavUrl from '../data/sample_wavs/continuous_traffic.wav?url';
import paLoudspeakerWavUrl from '../data/sample_wavs/pa_loudspeaker.wav?url';
import vehicularHonkingWavUrl from '../data/sample_wavs/vehicular_honking.wav?url';
import { parseCsvRows } from '../lib/csvParser';
import type {
  AudioLogRecord,
  CpcbZoneComplianceRow,
  CpcbZoneType,
  DeviceCalibrationEntry,
  ModelEvaluationReport,
  NoiseClassId,
  SampleWavBenchmark,
  ScoredStreetsFeatureCollection,
  SilenceZonesFeatureCollection,
} from '../types/decisense';

const SAMPLE_WAV_URLS: Record<NoiseClassId, string> = {
  ambient_baseline: ambientBaselineWavUrl,
  construction_piling: constructionPilingWavUrl,
  continuous_traffic: continuousTrafficWavUrl,
  pa_loudspeaker: paLoudspeakerWavUrl,
  vehicular_honking: vehicularHonkingWavUrl,
};

/**
 * Typed data-access layer backed by bundled copies of the repository's GeoJSON,
 * CSV, and JSON files. Each async function is structured as a drop-in seam for
 * future backend API calls (e.g. `fetch('/api/streets')`).
 */

function parseHourFromTimestamp(timestamp: string): number {
  const match = /\b(\d{2}):\d{2}:\d{2}\b/.exec(timestamp);
  if (!match) return 12;
  const parsed = Number.parseInt(match[1], 10);
  return Number.isFinite(parsed) ? parsed : 12;
}

export async function fetchScoredStreets(): Promise<ScoredStreetsFeatureCollection> {
  const parsed = JSON.parse(scoredStreetsRaw) as ScoredStreetsFeatureCollection;
  if (!parsed || parsed.type !== 'FeatureCollection' || !Array.isArray(parsed.features)) {
    throw new Error('Invalid scored streets GeoJSON payload.');
  }
  return parsed;
}

export async function fetchSilenceZones(): Promise<SilenceZonesFeatureCollection> {
  const parsed = JSON.parse(silenceZonesRaw) as SilenceZonesFeatureCollection;
  if (!parsed || parsed.type !== 'FeatureCollection' || !Array.isArray(parsed.features)) {
    throw new Error('Invalid silence zones GeoJSON payload.');
  }
  return parsed;
}

export async function fetchAudioLogs(): Promise<AudioLogRecord[]> {
  const rows = parseCsvRows(audioLogsRaw);
  return rows.map((row) => {
    const hour = parseHourFromTimestamp(row.timestamp ?? '');
    const isNight = hour >= 22 || hour < 6;
    return {
      clip_id: row.clip_id ?? '',
      wav_path: row.wav_path ?? '',
      device_model: row.device_model ?? 'Generic Android SLM',
      latitude: Number.parseFloat(row.latitude ?? '0'),
      longitude: Number.parseFloat(row.longitude ?? '0'),
      timestamp: row.timestamp ?? '',
      time_window: row.time_window ?? (isNight ? 'Night: 22:00-06:00' : 'Day: 06:00-22:00'),
      zone_type: (row.zone_type ?? 'residential').toLowerCase() as CpcbZoneType,
      L_eq_db: Number.parseFloat(row.L_eq_db ?? '0'),
      L_max_db: Number.parseFloat(row.L_max_db ?? '0'),
      crest_factor_db: Number.parseFloat(row.crest_factor_db ?? '0'),
      ground_truth_class: (row.ground_truth_class ?? 'ambient_baseline') as NoiseClassId,
      collector_name: row.collector_name ?? 'Saipalaniappan T (Field Team)',
      hour,
      is_night: isNight,
    };
  });
}

export async function fetchCpcbComplianceSummary(): Promise<CpcbZoneComplianceRow[]> {
  const rows = parseCsvRows(cpcbSummaryRaw);
  return rows.map((row) => ({
    zone_type: row.zone_type ?? '',
    time_window: (row.time_window === 'Night' ? 'Night' : 'Day') as 'Day' | 'Night',
    sample_count: Number.parseInt(row.sample_count ?? '0', 10),
    cpcb_limit_db: Number.parseFloat(row.cpcb_limit_db ?? '0'),
    mean_l_eq_db: Number.parseFloat(row.mean_l_eq_db ?? '0'),
    peak_l_max_db: Number.parseFloat(row.peak_l_max_db ?? '0'),
    mean_sleep_score: Number.parseFloat(row.mean_sleep_score ?? '0'),
    cpcb_violation_rate_pct: row.cpcb_violation_rate_pct ?? '0%',
  }));
}

export async function fetchModelEvaluationReport(): Promise<ModelEvaluationReport> {
  return modelEvalJson as ModelEvaluationReport;
}

export async function fetchDeviceCalibrations(): Promise<Record<string, DeviceCalibrationEntry>> {
  return deviceCalibrationJson as Record<string, DeviceCalibrationEntry>;
}

export async function fetchSampleWavBenchmarks(): Promise<SampleWavBenchmark[]> {
  const items = sampleWavBenchmarksJson as SampleWavBenchmark[];
  return items.map((item) => ({
    ...item,
    audioUrl: SAMPLE_WAV_URLS[item.id],
  }));
}
