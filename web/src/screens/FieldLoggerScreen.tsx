import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  MapPin,
  Mic,
  RefreshCw,
  Trash2,
  Upload,
} from 'lucide-react';
import { GlossaryStrip } from '../components/GlossaryStrip';
import { RiskBadge } from '../components/RiskBadge';
import {
  CPCB_LIMITS,
  NOISE_CLASS_LABELS,
  computeSleepDisruptionIndex,
} from '../lib/acousticMath';
import { parseWavBuffer } from '../lib/wavParser';
import { fetchAudioLogs, fetchDeviceCalibrations } from '../services/api';
import type {
  AudioLogRecord,
  CpcbZoneType,
  DeviceCalibrationEntry,
  NoiseClassId,
} from '../types/decisense';

type LoggerTab = 'capture' | 'calibrate' | 'logs';

// Exact 7 Corridor Anchors from src/data_pipeline/field_capture_ui.py
const FIELD_ANCHORS: Record<
  string,
  { lat: number; lon: number; zone: CpcbZoneType }
> = {
  'RIT Chennai Main Campus (Silence)': { lat: 13.0478, lon: 80.0245, zone: 'silence' },
  'Saveetha Hospital Entrance (Silence)': { lat: 13.045, lon: 80.015, zone: 'silence' },
  'Panimalar Hospital Buffer (Silence)': { lat: 13.052, lon: 80.038, zone: 'silence' },
  'Kuthambakkam Bus Terminus (Commercial)': { lat: 13.041, lon: 80.009, zone: 'commercial' },
  'Bangalore Highway NH48 Flyover (Commercial)': { lat: 13.051, lon: 80.025, zone: 'commercial' },
  'Poonamallee Trunk Road Junction (Commercial)': { lat: 13.049, lon: 80.035, zone: 'commercial' },
  'Nemam Residential Layout (Residential)': { lat: 13.056, lon: 80.021, zone: 'residential' },
};

// Bounds from src/data_pipeline/log_manager.py
const LAT_MIN = 12.85;
const LAT_MAX = 13.2;
const LON_MIN = 79.95;
const LON_MAX = 80.32;

const DEFAULT_KNOWN_DEVICES = [
  'OnePlus 11R',
  'Samsung Galaxy A54',
  'Redmi Note 12',
  'iPhone 14',
];

const NOISE_CLASSES: NoiseClassId[] = [
  'vehicular_honking',
  'continuous_traffic',
  'construction_piling',
  'pa_loudspeaker',
  'ambient_baseline',
];

const LOCAL_LOGS_KEY = 'decisense_local_field_logs_v1';
const LOCAL_CALIB_KEY = 'decisense_local_calibrations_v1';

interface LocalDraftLog extends AudioLogRecord {
  is_local_draft: true;
  qc_note: string;
}

function formatTimestampLocal(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

function validateCoordinates(lat: number, lon: number): string | null {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    return 'Latitude and longitude must be finite numbers.';
  }
  if (lat < LAT_MIN || lat > LAT_MAX) {
    return `Latitude ${lat.toFixed(4)} is outside Chennai study bounds [${LAT_MIN}, ${LAT_MAX}].`;
  }
  if (lon < LON_MIN || lon > LON_MAX) {
    return `Longitude ${lon.toFixed(4)} is outside Chennai study bounds [${LON_MIN}, ${LON_MAX}].`;
  }
  return null;
}

export function FieldLoggerScreen() {
  const [activeTab, setActiveTab] = useState<LoggerTab>('capture');

  const [repoLogs, setRepoLogs] = useState<AudioLogRecord[]>([]);
  const [repoCalibs, setRepoCalibs] = useState<Record<string, DeviceCalibrationEntry>>({});
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [localCalibs, setLocalCalibs] = useState<Record<string, DeviceCalibrationEntry>>(() => {
    try {
      const raw = window.localStorage.getItem(LOCAL_CALIB_KEY);
      return raw ? (JSON.parse(raw) as Record<string, DeviceCalibrationEntry>) : {};
    } catch {
      return {};
    }
  });

  const [localDrafts, setLocalDrafts] = useState<LocalDraftLog[]>(() => {
    try {
      const raw = window.localStorage.getItem(LOCAL_LOGS_KEY);
      return raw ? (JSON.parse(raw) as LocalDraftLog[]) : [];
    } catch {
      return [];
    }
  });

  // Tab 1: Capture Form State
  const [collectorName, setCollectorName] = useState('Saipalaniappan T');
  const [selectedDevice, setSelectedDevice] = useState('OnePlus 11R (Test)');
  const [customDevice, setCustomDevice] = useState('Custom Field Phone');
  const [selectedAnchor, setSelectedAnchor] = useState('RIT Chennai Main Campus (Silence)');
  const [latitude, setLatitude] = useState('13.047800');
  const [longitude, setLongitude] = useState('80.024500');
  const [gpsStatus, setGpsStatus] = useState<string | null>(null);
  const [zoneType, setZoneType] = useState<CpcbZoneType>('silence');
  const [observedClass, setObservedClass] = useState<NoiseClassId>('vehicular_honking');
  const [measuredLeq, setMeasuredLeq] = useState('74.3');
  const [measuredLmax, setMeasuredLmax] = useState('82.9');

  const [audioFileName, setAudioFileName] = useState<string | null>(null);
  const [audioQcSummary, setAudioQcSummary] = useState<string | null>(null);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [lastLogged, setLastLogged] = useState<LocalDraftLog | null>(null);

  // Browser microphone quick recorder (5 s max or manual stop)
  const [isRecording, setIsRecording] = useState(false);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Tab 2: Calibration Form State
  const [calModel, setCalModel] = useState('OnePlus 11R');
  const [refDb, setRefDb] = useState('74.0');
  const [rawDb, setRawDb] = useState('-18.0');
  const [calSavedMsg, setCalSavedMsg] = useState<string | null>(null);
  const [calError, setCalError] = useState<string | null>(null);

  const loadInitialData = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const [logsRes, calibRes] = await Promise.all([
        fetchAudioLogs(),
        fetchDeviceCalibrations(),
      ]);
      setRepoLogs(logsRes);
      setRepoCalibs(calibRes);
    } catch (err) {
      setLoadError(
        err instanceof Error ? err.message : 'Unable to load field logger registry data.',
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadInitialData();
  }, [loadInitialData]);

  useEffect(() => {
    try {
      window.localStorage.setItem(LOCAL_LOGS_KEY, JSON.stringify(localDrafts));
    } catch {
      // Ignore storage quota errors
    }
  }, [localDrafts]);

  useEffect(() => {
    try {
      window.localStorage.setItem(LOCAL_CALIB_KEY, JSON.stringify(localCalibs));
    } catch {
      // Ignore storage quota errors
    }
  }, [localCalibs]);

  const mergedCalibrations = useMemo(() => {
    return { ...repoCalibs, ...localCalibs };
  }, [repoCalibs, localCalibs]);

  const deviceOptions = useMemo(() => {
    const names = new Set<string>([
      ...Object.keys(mergedCalibrations),
      ...DEFAULT_KNOWN_DEVICES,
    ]);
    return [...Array.from(names), 'Other / Custom Phone'];
  }, [mergedCalibrations]);

  const effectiveDeviceModel =
    selectedDevice === 'Other / Custom Phone'
      ? customDevice.trim() || 'Custom Field Phone'
      : selectedDevice;

  const activeOffsetDb = mergedCalibrations[effectiveDeviceModel]?.offset_db ?? 92.0;

  const latNum = Number.parseFloat(latitude);
  const lonNum = Number.parseFloat(longitude);
  const coordError = validateCoordinates(latNum, lonNum);

  const handleAnchorChange = (anchorName: string) => {
    setSelectedAnchor(anchorName);
    setGpsStatus(null);
    const preset = FIELD_ANCHORS[anchorName];
    if (preset) {
      setLatitude(preset.lat.toFixed(6));
      setLongitude(preset.lon.toFixed(6));
      setZoneType(preset.zone);
    }
  };

  const handleUseBrowserGps = () => {
    if (!('geolocation' in navigator)) {
      setGpsStatus('Browser geolocation is unavailable on this device. Select a corridor anchor.');
      return;
    }
    setGpsStatus('Requesting device GPS coordinates...');
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const la = pos.coords.latitude;
        const lo = pos.coords.longitude;
        setSelectedAnchor('Custom GPS Coordinates');
        setLatitude(la.toFixed(6));
        setLongitude(lo.toFixed(6));
        const boundsErr = validateCoordinates(la, lo);
        setGpsStatus(
          boundsErr
            ? `GPS acquired (${la.toFixed(4)}, ${lo.toFixed(4)}) — outside Chennai NH-48 bounds.`
            : `GPS acquired within Chennai bounds (±${Math.round(pos.coords.accuracy)} m).`,
        );
      },
      (err) => {
        setGpsStatus(`GPS unavailable (${err.message}). Using corridor anchor coordinates.`);
      },
      { enableHighAccuracy: true, timeout: 6000 },
    );
  };

  const handleAudioUpload = async (file: File) => {
    setAudioError(null);
    setAudioQcSummary(null);
    setAudioFileName(file.name);

    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    if (!['wav', 'm4a', 'mp3', 'ogg'].includes(ext)) {
      setAudioError(
        `Unsupported format ".${ext}". Allowed: .wav, .m4a, .mp3, .ogg (matching field_capture_ui.py).`,
      );
      return;
    }

    if (ext === 'wav') {
      try {
        const buf = await file.arrayBuffer();
        const parsed = parseWavBuffer(buf, file.name, 40);
        if (parsed.durationSec < 3.0) {
          setAudioError(
            `REJECT_TOO_SHORT: Recording is ${parsed.durationSec}s (minimum 3.0 s required).`,
          );
          return;
        }
        setAudioQcSummary(
          `QC Passed (Browser WAV check): ${parsed.formatLabel} · ${parsed.sampleRate} Hz · ${parsed.durationSec}s`,
        );
      } catch (err) {
        setAudioError(
          err instanceof Error ? err.message : 'ERROR_CORRUPTED: Could not decode WAV header.',
        );
      }
    } else {
      setAudioQcSummary(
        `Attached ${ext.toUpperCase()} file (${(file.size / 1024).toFixed(
          1,
        )} KB). Full 16 kHz resampling runs on Python backend.`,
      );
    }
  };

  const handleToggleRecord = async () => {
    setAudioError(null);
    if (isRecording && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setAudioError('Browser microphone recording is unsupported here. Upload an audio file instead.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      const chunks: BlobPart[] = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
        if (recordedUrl) URL.revokeObjectURL(recordedUrl);
        setRecordedUrl(URL.createObjectURL(blob));
        setAudioFileName(`mic_capture_${Date.now()}.webm`);
        setAudioQcSummary(
          `Browser mic clip captured (${(blob.size / 1024).toFixed(1)} KB, local draft only).`,
        );
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
    } catch (err) {
      setAudioError(
        err instanceof Error
          ? `Microphone permission denied or unavailable (${err.message}).`
          : 'Microphone access unavailable.',
      );
    }
  };

  const handleSaveFieldLog = (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitError(null);

    if (!collectorName.trim()) {
      setSubmitError('Collector name is required.');
      return;
    }
    if (coordError) {
      setSubmitError(coordError);
      return;
    }
    const leqVal = Number.parseFloat(measuredLeq);
    const lmaxVal = Number.parseFloat(measuredLmax);
    if (!Number.isFinite(leqVal) || leqVal < 20 || leqVal > 140) {
      setSubmitError('Leq dB(A) must be a realistic reading between 20 and 140 dB(A).');
      return;
    }
    if (!Number.isFinite(lmaxVal) || lmaxVal < leqVal || lmaxVal > 150) {
      setSubmitError('Lmax dB(A) must be >= Leq and <= 150 dB(A).');
      return;
    }

    const now = new Date();
    const hour = now.getHours();
    const isNight = hour >= 22 || hour < 6;
    const nextNum = localDrafts.length + 1;
    const clipId = `DS_LOCAL_${String(nextNum).padStart(3, '0')}`;
    const crest = Number((lmaxVal - leqVal).toFixed(1));

    const entry: LocalDraftLog = {
      clip_id: clipId,
      wav_path: audioFileName ? `data/processed_wavs/${audioFileName}` : 'browser_draft_entry',
      device_model: effectiveDeviceModel,
      latitude: Number(latNum.toFixed(6)),
      longitude: Number(lonNum.toFixed(6)),
      timestamp: formatTimestampLocal(now),
      time_window: isNight ? 'Night: 22:00-06:00' : 'Day: 06:00-22:00',
      zone_type: zoneType,
      L_eq_db: Number(leqVal.toFixed(1)),
      L_max_db: Number(lmaxVal.toFixed(1)),
      crest_factor_db: crest,
      ground_truth_class: observedClass,
      collector_name: collectorName.trim(),
      hour,
      is_night: isNight,
      is_local_draft: true,
      qc_note: audioQcSummary ?? 'Metadata + SPL entry (local browser draft)',
    };

    setLocalDrafts((prev) => [entry, ...prev]);
    setLastLogged(entry);
  };

  const handleSaveCalibration = (e: React.FormEvent) => {
    e.preventDefault();
    setCalError(null);
    setCalSavedMsg(null);

    const model = calModel.trim();
    const refVal = Number.parseFloat(refDb);
    const rawVal = Number.parseFloat(rawDb);
    if (!model) {
      setCalError('Enter a valid device model name.');
      return;
    }
    if (!Number.isFinite(refVal) || !Number.isFinite(rawVal)) {
      setCalError('Reference SLM and phone raw dBFS readings must be valid numbers.');
      return;
    }

    const offset = Number((refVal - rawVal).toFixed(2));
    const entry: DeviceCalibrationEntry = {
      device_model: model,
      reference_db: Number(refVal.toFixed(2)),
      raw_measured_db: Number(rawVal.toFixed(2)),
      offset_db: offset,
    };

    setLocalCalibs((prev) => ({ ...prev, [model]: entry }));
    setSelectedDevice(model);
    setCalSavedMsg(`Saved calibration for ${model}: offset +${offset} dB (stored locally).`);
  };

  const combinedLogs = useMemo(() => {
    return [...localDrafts, ...repoLogs];
  }, [localDrafts, repoLogs]);

  const handleDownloadLogsCsv = () => {
    const header =
      'clip_id,wav_path,device_model,latitude,longitude,timestamp,time_window,zone_type,L_eq_db,L_max_db,crest_factor_db,ground_truth_class,collector_name\n';
    const body = combinedLogs
      .map((r) =>
        [
          r.clip_id,
          r.wav_path,
          `"${r.device_model.replace(/"/g, '""')}"`,
          r.latitude,
          r.longitude,
          r.timestamp,
          r.time_window,
          r.zone_type,
          r.L_eq_db,
          r.L_max_db,
          r.crest_factor_db,
          r.ground_truth_class,
          `"${r.collector_name.replace(/"/g, '""')}"`,
        ].join(','),
      )
      .join('\n');
    const blob = new Blob([header + body], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'chennai_audio_logs.csv';
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const lastLoggedBreakdown = useMemo(() => {
    if (!lastLogged) return null;
    return computeSleepDisruptionIndex(
      lastLogged.L_eq_db,
      lastLogged.L_max_db,
      lastLogged.zone_type,
      lastLogged.hour,
    );
  }, [lastLogged]);

  const computedCalibOffset = useMemo(() => {
    const r = Number.parseFloat(refDb);
    const raw = Number.parseFloat(rawDb);
    if (!Number.isFinite(r) || !Number.isFinite(raw)) return null;
    return Number((r - raw).toFixed(2));
  }, [refDb, rawDb]);

  if (loading) {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mx-auto max-w-3xl space-y-4 px-3 py-4 sm:px-6"
      >
        <span className="sr-only">Loading Field Logger...</span>
        <div className="h-14 w-full animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
        <div className="h-96 w-full animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
      </div>
    );
  }

  if (loadError) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
        <div role="alert" className="border-2 border-black bg-white p-6">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#DC2626]" aria-hidden="true" />
            <div>
              <h2 className="text-lg font-extrabold text-black">Failed to load field registry</h2>
              <p className="mt-1 text-sm text-[#404040]">{loadError}</p>
              <button
                type="button"
                onClick={() => void loadInitialData()}
                className="mt-4 inline-flex min-h-[44px] items-center gap-2 border border-black bg-black px-4 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
              >
                <RefreshCw className="h-4 w-4" aria-hidden="true" />
                Retry
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-3xl space-y-4 px-3 py-3 sm:px-6 sm:py-4">
      {/* Header matching field_capture_ui.py */}
      <div className="border-b border-black pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="text-lg font-extrabold tracking-tight text-black sm:text-xl">
            Field Logger — Mobile Acoustic Survey
          </h1>
          <span className="border border-black bg-black px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white">
            Poonamallee–RIT Corridor
          </span>
        </div>
        <p className="mt-0.5 text-xs text-[#404040]">
          Mobile-first capture form matching <code>field_capture_ui.py</code>. Without a live
          backend, submissions save locally in this browser and export in the 13-column CSV schema.
        </p>
      </div>

      <GlossaryStrip />

      {/* 3 Sub-Tabs matching field_capture_ui.py */}
      <div role="tablist" aria-label="Field logger sections" className="grid grid-cols-3 gap-1.5">
        {(
          [
            { id: 'capture', label: '1. Log Sample' },
            { id: 'calibrate', label: '2. Calibration' },
            { id: 'logs', label: `3. Logs (${combinedLogs.length})` },
          ] as const
        ).map((tab) => {
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveTab(tab.id)}
              className={`min-h-[44px] border px-2 py-2 text-xs font-bold transition-colors ${
                active
                  ? 'border-black bg-black text-white'
                  : 'border-black bg-white text-black hover:bg-[#F5F5F5]'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* TAB 1: FIELD AUDIO LOGGER */}
      {activeTab === 'capture' && (
        <form onSubmit={handleSaveFieldLog} className="space-y-4">
          {/* 1. Collector & Hardware Profile */}
          <section className="border-[1.5px] border-black bg-white p-4">
            <h2 className="text-xs font-extrabold uppercase tracking-wide text-black">
              1. Collector &amp; Hardware Profile
            </h2>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="flex flex-col text-xs font-semibold text-black">
                <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                  Collector Name
                </span>
                <input
                  type="text"
                  value={collectorName}
                  onChange={(e) => setCollectorName(e.target.value)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs"
                />
              </label>

              <label className="flex flex-col text-xs font-semibold text-black">
                <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                  Smartphone Model
                </span>
                <select
                  value={selectedDevice}
                  onChange={(e) => setSelectedDevice(e.target.value)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs"
                >
                  {deviceOptions.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </label>

              {selectedDevice === 'Other / Custom Phone' && (
                <label className="flex flex-col text-xs font-semibold text-black sm:col-span-2">
                  <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                    Custom Device Model
                  </span>
                  <input
                    type="text"
                    value={customDevice}
                    onChange={(e) => setCustomDevice(e.target.value)}
                    className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs"
                  />
                </label>
              )}
            </div>
            <p className="mt-2.5 text-xs text-[#404040] tabular-nums">
              Active hardware calibration offset: <strong>+{activeOffsetDb.toFixed(1)} dB</strong>{' '}
              (default +92.0 dB if uncalibrated).
            </p>
          </section>

          {/* 2. GPS Location & Corridor Anchors */}
          <section className="border-[1.5px] border-black bg-white p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-xs font-extrabold uppercase tracking-wide text-black">
                2. GPS Location &amp; Corridor Anchors
              </h2>
              <button
                type="button"
                onClick={handleUseBrowserGps}
                className="inline-flex min-h-[36px] items-center gap-1.5 border border-black bg-white px-2.5 py-1 text-[11px] font-bold uppercase hover:bg-[#F5F5F5]"
              >
                <MapPin className="h-3.5 w-3.5" aria-hidden="true" />
                Use GPS
              </button>
            </div>

            <div className="mt-3 space-y-3">
              <label className="flex flex-col text-xs font-semibold text-black">
                <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                  Quick Corridor Anchors (7 NH-48 Landmarks)
                </span>
                <select
                  value={selectedAnchor}
                  onChange={(e) => handleAnchorChange(e.target.value)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs"
                >
                  <option value="Custom GPS Coordinates">Custom GPS Coordinates</option>
                  {Object.keys(FIELD_ANCHORS).map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>

              <div className="grid grid-cols-2 gap-3">
                <label className="flex flex-col text-xs font-semibold text-black">
                  <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                    Latitude ({LAT_MIN}–{LAT_MAX})
                  </span>
                  <input
                    type="number"
                    step="0.000001"
                    value={latitude}
                    onChange={(e) => {
                      setSelectedAnchor('Custom GPS Coordinates');
                      setLatitude(e.target.value);
                    }}
                    className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs tabular-nums"
                  />
                </label>

                <label className="flex flex-col text-xs font-semibold text-black">
                  <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                    Longitude ({LON_MIN}–{LON_MAX})
                  </span>
                  <input
                    type="number"
                    step="0.000001"
                    value={longitude}
                    onChange={(e) => {
                      setSelectedAnchor('Custom GPS Coordinates');
                      setLongitude(e.target.value);
                    }}
                    className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs tabular-nums"
                  />
                </label>
              </div>

              {gpsStatus && <p className="text-xs text-[#404040]">{gpsStatus}</p>}
              {coordError && (
                <p role="alert" className="border border-[#DC2626] bg-[#FEF2F2] p-2 text-xs text-[#B91C1C]">
                  {coordError}
                </p>
              )}

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <label className="flex flex-col text-xs font-semibold text-black">
                  <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                    CPCB Zone Type
                  </span>
                  <select
                    value={zoneType}
                    onChange={(e) => setZoneType(e.target.value as CpcbZoneType)}
                    className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs capitalize"
                  >
                    <option value="silence">silence (40 night / 50 day)</option>
                    <option value="residential">residential (45 night / 55 day)</option>
                    <option value="commercial">commercial (55 night / 65 day)</option>
                    <option value="industrial">industrial (70 night / 75 day)</option>
                  </select>
                </label>

                <label className="flex flex-col text-xs font-semibold text-black">
                  <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                    Observed Noise Source
                  </span>
                  <select
                    value={observedClass}
                    onChange={(e) => setObservedClass(e.target.value as NoiseClassId)}
                    className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs"
                  >
                    {NOISE_CLASSES.map((c) => (
                      <option key={c} value={c}>
                        {NOISE_CLASS_LABELS[c]} ({c})
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            </div>
          </section>

          {/* 3. Audio Ingestion & SPL Readings */}
          <section className="border-[1.5px] border-black bg-white p-4">
            <h2 className="text-xs font-extrabold uppercase tracking-wide text-black">
              3. Audio Capture &amp; Sound Level Readings
            </h2>
            <p className="mt-1 text-xs text-[#404040]">
              Upload a field clip (<code>.wav, .m4a, .mp3, .ogg</code>) or record via browser mic.
              Disable smartphone AGC during real field surveys.
            </p>

            <div className="mt-3 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={handleToggleRecord}
                className={`inline-flex min-h-[44px] items-center gap-1.5 border px-3 py-2 text-xs font-bold uppercase ${
                  isRecording
                    ? 'border-[#DC2626] bg-[#FEF2F2] text-[#B91C1C]'
                    : 'border-black bg-white text-black hover:bg-[#F5F5F5]'
                }`}
              >
                <Mic className="h-4 w-4" aria-hidden="true" />
                {isRecording ? 'Stop recording' : 'Record mic clip'}
              </button>

              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.m4a,.mp3,.ogg,audio/*"
                aria-label="Upload field recording"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    void handleAudioUpload(file);
                  }
                }}
                className="sr-only"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex min-h-[44px] items-center gap-1.5 border border-black bg-white px-3 py-2 text-xs font-bold uppercase text-black hover:bg-[#F5F5F5]"
              >
                <Upload className="h-4 w-4" aria-hidden="true" />
                Upload audio file
              </button>
            </div>

            {recordedUrl && (
              <div className="mt-3">
                <audio controls src={recordedUrl} className="h-10 w-full" />
              </div>
            )}

            {audioQcSummary && (
              <div className="mt-3 flex items-start gap-2 border border-black bg-[#F7F7F7] p-2.5 text-xs">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#15803D]" aria-hidden="true" />
                <span>{audioQcSummary}</span>
              </div>
            )}

            {audioError && (
              <div
                role="alert"
                className="mt-3 flex items-start gap-2 border border-[#DC2626] bg-[#FEF2F2] p-2.5 text-xs text-[#B91C1C]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{audioError}</span>
              </div>
            )}

            <div className="mt-3 grid grid-cols-2 gap-3 border-t border-[#D4D4D4] pt-3">
              <label className="flex flex-col text-xs font-semibold text-black">
                <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                  Calibrated Leq dB(A)
                </span>
                <input
                  type="number"
                  step="0.1"
                  value={measuredLeq}
                  onChange={(e) => setMeasuredLeq(e.target.value)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs tabular-nums"
                />
              </label>

              <label className="flex flex-col text-xs font-semibold text-black">
                <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                  Peak Lmax dB(A)
                </span>
                <input
                  type="number"
                  step="0.1"
                  value={measuredLmax}
                  onChange={(e) => setMeasuredLmax(e.target.value)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs tabular-nums"
                />
              </label>
            </div>
          </section>

          {submitError && (
            <div
              role="alert"
              className="border-2 border-[#DC2626] bg-[#FEF2F2] p-3 text-xs font-semibold text-[#B91C1C]"
            >
              {submitError}
            </div>
          )}

          <button
            type="submit"
            className="min-h-[48px] w-full border border-black bg-black px-4 py-3 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
          >
            Validate &amp; Save Local Field Log
          </button>

          {lastLogged && lastLoggedBreakdown && (
            <section
              aria-live="polite"
              className="border-[1.5px] border-black bg-[#F7F7F7] p-4 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-extrabold text-black">
                  Saved Local Draft: {lastLogged.clip_id} ({lastLogged.time_window})
                </p>
                <RiskBadge tier={lastLoggedBreakdown.tier} score={lastLoggedBreakdown.score} />
              </div>
              <p className="mt-1 tabular-nums text-[#262626]">
                Leq: <strong>{lastLogged.L_eq_db} dB(A)</strong> · Lmax:{' '}
                <strong>{lastLogged.L_max_db} dB(A)</strong> · Crest:{' '}
                <strong>+{lastLogged.crest_factor_db} dB</strong>
              </p>
              <p className="mt-1 text-[#262626]">
                {lastLoggedBreakdown.isViolation ? (
                  <span className="font-bold text-[#DC2626]">
                    CPCB Breach: exceeds {lastLogged.zone_type} limit (
                    {CPCB_LIMITS[lastLoggedBreakdown.isNight ? 'night' : 'day'][lastLogged.zone_type]}{' '}
                    dB(A)) by +{lastLoggedBreakdown.deltaDb} dB(A).
                  </span>
                ) : (
                  <span className="font-bold text-[#15803D]">
                    Compliant with statutory {lastLogged.zone_type} limit (
                    {lastLoggedBreakdown.statutoryLimit} dB(A)).
                  </span>
                )}
              </p>
            </section>
          )}
        </form>
      )}

      {/* TAB 2: DEVICE SLM CALIBRATION */}
      {activeTab === 'calibrate' && (
        <div className="space-y-4">
          <form
            onSubmit={handleSaveCalibration}
            className="space-y-3 border-[1.5px] border-black bg-white p-4"
          >
            <h2 className="text-xs font-extrabold uppercase tracking-wide text-black">
              Smartphone Microphone SLM Calibration
            </h2>
            <p className="text-xs leading-relaxed text-[#404040]">
              Calibrate against a Class-2 reference Sound Level Meter (SLM) or a 1 kHz 74.0 dB(A)
              reference tone: <code>offset_db = reference_db &minus; raw_measured_db</code>.
            </p>

            <label className="flex flex-col text-xs font-semibold text-black">
              <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                Device Model to Calibrate
              </span>
              <input
                type="text"
                value={calModel}
                onChange={(e) => setCalModel(e.target.value)}
                className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs"
              />
            </label>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="flex flex-col text-xs font-semibold text-black">
                <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                  Class-2 Reference SLM (dB(A))
                </span>
                <input
                  type="number"
                  step="0.5"
                  value={refDb}
                  onChange={(e) => setRefDb(e.target.value)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs tabular-nums"
                />
              </label>

              <label className="flex flex-col text-xs font-semibold text-black">
                <span className="mb-1 text-[11px] font-bold uppercase text-[#404040]">
                  Phone Raw Reading (dBFS)
                </span>
                <input
                  type="number"
                  step="0.5"
                  value={rawDb}
                  onChange={(e) => setRawDb(e.target.value)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-2 text-xs tabular-nums"
                />
              </label>
            </div>

            <div className="border border-black bg-[#F7F7F7] p-3 text-xs tabular-nums">
              Calculated hardware offset:{' '}
              <strong>
                {computedCalibOffset !== null
                  ? `+${computedCalibOffset.toFixed(2)} dB`
                  : 'Enter valid numbers'}
              </strong>
            </div>

            {calError && (
              <p role="alert" className="text-xs font-bold text-[#DC2626]">
                {calError}
              </p>
            )}
            {calSavedMsg && (
              <p role="status" className="text-xs font-bold text-[#15803D]">
                {calSavedMsg}
              </p>
            )}

            <button
              type="submit"
              className="min-h-[44px] w-full border border-black bg-black px-4 py-2.5 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
            >
              Save Device Calibration (Local)
            </button>
          </form>

          <section className="border-[1.5px] border-black bg-white">
            <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs font-bold uppercase">
              Registered Calibration Profiles
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-black text-[11px] uppercase text-[#525252]">
                    <th className="px-3 py-2 font-bold">Device Model</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Ref SLM</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Raw dBFS</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Offset dB</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D4D4]">
                  {Object.values(mergedCalibrations).map((entry) => (
                    <tr key={entry.device_model}>
                      <td className="px-3 py-2 font-bold text-black">{entry.device_model}</td>
                      <td className="px-3 py-2 tabular-nums">{entry.reference_db} dB(A)</td>
                      <td className="px-3 py-2 tabular-nums">{entry.raw_measured_db} dBFS</td>
                      <td className="px-3 py-2 tabular-nums font-bold">+{entry.offset_db} dB</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* TAB 3: MONITORED LOGS */}
      {activeTab === 'logs' && (
        <section className="border-[1.5px] border-black bg-white">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black bg-[#F7F7F7] px-3 py-2.5 text-xs">
            <div>
              <h2 className="font-extrabold uppercase tracking-wide text-black">
                Chennai Corridor Logs ({combinedLogs.length})
              </h2>
              <p className="text-[11px] text-[#525252]">
                {localDrafts.length} local browser draft(s) + {repoLogs.length} synthetic repo logs
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {localDrafts.length > 0 && (
                <button
                  type="button"
                  onClick={() => setLocalDrafts([])}
                  className="inline-flex min-h-[36px] items-center gap-1 border border-black bg-white px-2.5 py-1 text-[11px] font-bold uppercase hover:bg-[#EFEFEF]"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Clear drafts
                </button>
              )}
              <button
                type="button"
                onClick={handleDownloadLogsCsv}
                className="inline-flex min-h-[36px] items-center gap-1 border border-black bg-black px-3 py-1 text-[11px] font-bold uppercase text-white hover:bg-[#262626]"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Download 13-Col CSV
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-black text-[11px] uppercase text-[#525252]">
                  <th className="px-3 py-2 font-bold">Clip ID</th>
                  <th className="px-3 py-2 font-bold">Timestamp</th>
                  <th className="px-3 py-2 font-bold">Zone</th>
                  <th className="px-3 py-2 font-bold tabular-nums">Leq / Lmax</th>
                  <th className="px-3 py-2 font-bold">Source</th>
                  <th className="px-3 py-2 font-bold">Score S</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#D4D4D4]">
                {combinedLogs.slice(0, 25).map((row) => {
                  const sd = computeSleepDisruptionIndex(
                    row.L_eq_db,
                    row.L_max_db,
                    row.zone_type,
                    row.hour,
                  );
                  const isDraft = 'is_local_draft' in row;
                  return (
                    <tr key={row.clip_id} className={isDraft ? 'bg-[#FFFBEB]' : 'bg-white'}>
                      <td className="px-3 py-2 font-bold tabular-nums text-black">
                        {row.clip_id}
                        {isDraft && (
                          <span className="ml-1.5 border border-black bg-white px-1 text-[10px] uppercase">
                            Draft
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2 tabular-nums text-[#404040]">{row.timestamp}</td>
                      <td className="px-3 py-2 capitalize">{row.zone_type}</td>
                      <td className="px-3 py-2 tabular-nums">
                        {row.L_eq_db} / {row.L_max_db} dB
                      </td>
                      <td className="px-3 py-2">{NOISE_CLASS_LABELS[row.ground_truth_class]}</td>
                      <td className="px-3 py-2">
                        <RiskBadge tier={sd.tier} score={sd.score} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {combinedLogs.length > 25 && (
            <p className="border-t border-[#D4D4D4] px-3 py-2 text-[11px] text-[#525252]">
              Showing latest 25 entries in preview. Download CSV for all {combinedLogs.length} rows.
            </p>
          )}
        </section>
      )}
    </div>
  );
}
