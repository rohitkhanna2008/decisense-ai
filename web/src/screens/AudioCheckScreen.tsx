import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  FileAudio,
  Info,
  RefreshCw,
  RotateCcw,
  Upload,
} from 'lucide-react';
import { RiskBadge } from '../components/RiskBadge';
import {
  NOISE_CLASS_LABELS,
  WHO_SLEEP_BENCHMARKS,
  computeSleepDisruptionIndex,
} from '../lib/acousticMath';
import { parseWavBuffer } from '../lib/wavParser';
import { fetchSampleWavBenchmarks } from '../services/api';
import type {
  CpcbZoneType,
  NoiseClassId,
  ParsedWavMetadata,
  SampleWavBenchmark,
} from '../types/decisense';

const CLASS_ORDER: NoiseClassId[] = [
  'vehicular_honking',
  'continuous_traffic',
  'construction_piling',
  'pa_loudspeaker',
  'ambient_baseline',
];

type SelectionMode = 'empty' | 'preset' | 'upload';

export function AudioCheckScreen() {
  const [presets, setPresets] = useState<SampleWavBenchmark[]>([]);
  const [loadingInit, setLoadingInit] = useState(true);
  const [initError, setInitError] = useState<string | null>(null);

  const [selectionMode, setSelectionMode] = useState<SelectionMode>('empty');
  const [activePresetId, setActivePresetId] = useState<NoiseClassId>('vehicular_honking');
  const [uploadedWav, setUploadedWav] = useState<ParsedWavMetadata | null>(null);
  const [uploadedAudioUrl, setUploadedAudioUrl] = useState<string | null>(null);
  const [presetEnvelope, setPresetEnvelope] = useState<number[] | null>(null);

  const [checkingAudio, setCheckingAudio] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [zone, setZone] = useState<CpcbZoneType>('silence');
  const [timePeriod, setTimePeriod] = useState<'night' | 'day'>('night');

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);

  const loadPresets = useCallback(async () => {
    setLoadingInit(true);
    setInitError(null);
    try {
      const data = await fetchSampleWavBenchmarks();
      setPresets(data);
    } catch (err) {
      setInitError(
        err instanceof Error ? err.message : 'Unable to load sample WAV benchmarks.',
      );
    } finally {
      setLoadingInit(false);
    }
  }, []);

  useEffect(() => {
    void loadPresets();
    return () => {
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
    };
  }, [loadPresets]);

  const activeBenchmark = useMemo(() => {
    return presets.find((p) => p.id === activePresetId) ?? presets[0] ?? null;
  }, [presets, activePresetId]);

  // Decode preset WAV waveform envelope client-side when a preset is selected
  useEffect(() => {
    let cancelled = false;
    if (selectionMode !== 'preset' || !activeBenchmark?.audioUrl) {
      setPresetEnvelope(null);
      return;
    }

    (async () => {
      try {
        const res = await fetch(activeBenchmark.audioUrl!);
        const buf = await res.arrayBuffer();
        const parsed = parseWavBuffer(buf, activeBenchmark.filename, 80);
        if (!cancelled) {
          setPresetEnvelope(parsed.envelopeBins);
        }
      } catch {
        if (!cancelled) {
          setPresetEnvelope(null);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [selectionMode, activeBenchmark]);

  const selectPreset = (presetId: NoiseClassId) => {
    setUploadError(null);
    setCheckingAudio(true);
    setActivePresetId(presetId);
    setSelectionMode('preset');
    window.setTimeout(() => {
      setCheckingAudio(false);
    }, 180);
  };

  const handleClear = () => {
    setUploadError(null);
    setUploadedWav(null);
    setPresetEnvelope(null);
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setUploadedAudioUrl(null);
    setSelectionMode('empty');
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleWavFile = async (file: File) => {
    setUploadError(null);
    setCheckingAudio(true);

    if (!file.name.toLowerCase().endsWith('.wav') && file.type !== 'audio/wav' && file.type !== 'audio/x-wav') {
      setCheckingAudio(false);
      setUploadError(
        `Unsupported file "${file.name}". Please upload a valid PCM or IEEE-float .wav recording.`,
      );
      return;
    }

    try {
      const buffer = await file.arrayBuffer();
      const parsed = parseWavBuffer(buffer, file.name, 80);

      if (parsed.durationSec < 3.0) {
        setCheckingAudio(false);
        setUploadError(
          `Audio rejected by QC gate (REJECT_TOO_SHORT): "${file.name}" is ${parsed.durationSec}s. DeciSense AI requires at least 3.0 seconds (standardized to 5.0 s 16 kHz mono).`,
        );
        return;
      }

      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
      const nextUrl = URL.createObjectURL(file);
      objectUrlRef.current = nextUrl;
      setUploadedAudioUrl(nextUrl);
      setUploadedWav(parsed);
      setSelectionMode('upload');
    } catch (err) {
      setUploadError(
        err instanceof Error
          ? err.message
          : 'Could not decode WAV header. Upload a valid PCM or IEEE-float WAV file.',
      );
    } finally {
      setCheckingAudio(false);
    }
  };

  const sleepBreakdown = useMemo(() => {
    if (!activeBenchmark) return null;
    return computeSleepDisruptionIndex(
      activeBenchmark.L_eq_db,
      activeBenchmark.L_max_db,
      zone,
      timePeriod === 'night' ? 23 : 14,
    );
  }, [activeBenchmark, zone, timePeriod]);

  const activeEnvelope =
    selectionMode === 'upload'
      ? uploadedWav?.envelopeBins ?? null
      : selectionMode === 'preset'
        ? presetEnvelope
        : null;

  if (loadingInit) {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mx-auto max-w-7xl space-y-4 px-3 py-4 sm:px-6"
      >
        <span className="sr-only">Loading Audio Check benchmarks...</span>
        <div className="h-14 w-full animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
        <div className="grid gap-4 lg:grid-cols-12">
          <div className="h-[360px] animate-pulse border border-[#D4D4D4] bg-[#F5F5F5] lg:col-span-5" />
          <div className="h-[360px] animate-pulse border border-[#D4D4D4] bg-[#F5F5F5] lg:col-span-7" />
        </div>
      </div>
    );
  }

  if (initError) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
        <div role="alert" className="border-2 border-black bg-white p-6">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#DC2626]" aria-hidden="true" />
            <div>
              <h2 className="text-lg font-extrabold text-black">
                Failed to load WAV benchmark profiles
              </h2>
              <p className="mt-1 text-sm text-[#404040]">{initError}</p>
              <button
                type="button"
                onClick={() => void loadPresets()}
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
    <div className="mx-auto max-w-7xl space-y-4 px-3 py-3 sm:px-6 sm:py-4">
      {/* Header */}
      <div className="flex flex-col gap-2 border-b border-black pb-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-lg font-extrabold tracking-tight text-black sm:text-xl">
            Audio Check — Sound Level &amp; Sleep-Disruption Diagnostic
          </h1>
          <p className="mt-0.5 text-xs text-[#404040]">
            Inspect 5-second 16 kHz WAV audio for <strong>Leq</strong> (average loudness),{' '}
            <strong>Lmax</strong> (peak burst), crest jump, noise class, and Sleep Score{' '}
            <strong>S</strong>.
          </p>
        </div>
        {selectionMode !== 'empty' && (
          <button
            type="button"
            onClick={handleClear}
            className="inline-flex min-h-[44px] shrink-0 items-center gap-1.5 border border-black bg-white px-3 py-2 text-xs font-bold uppercase tracking-wide text-black hover:bg-[#F5F5F5]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Clear selection
          </button>
        )}
      </div>

      {/* Explicit Static/No-Backend Disclosure */}
      <div
        role="note"
        className="flex items-start gap-2.5 border-[1.5px] border-black bg-[#F7F7F7] px-3 py-2.5 text-xs"
      >
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-black" aria-hidden="true" />
        <p className="leading-relaxed text-black">
          <strong>Sample Result Mode (No Live Backend):</strong> This front end has no server-side
          Python DSP/ML runtime. Uploaded <code>.wav</code> files are validated and parsed in your
          browser for real RIFF header metadata and waveform shape, then paired with a{' '}
          <strong>clearly labelled sample verification result</strong> computed from{' '}
          <code>src/audio_classifier.py</code> at default smartphone calibration offset{' '}
          <span className="tabular-nums font-semibold">+92.0 dB</span>.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left Column: Upload & Presets */}
        <div className="space-y-4 lg:col-span-5">
          {/* Custom WAV Upload */}
          <section
            aria-label="Upload WAV audio file"
            className="border-[1.5px] border-black bg-white p-4"
          >
            <h2 className="text-sm font-extrabold uppercase tracking-wide text-black">
              1. Upload a WAV Recording
            </h2>
            <p className="mt-1 text-xs text-[#404040]">
              Standard target format: 16 kHz mono PCM WAV, &ge; 3.0 s duration (standardized to 5.0 s).
            </p>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const file = e.dataTransfer.files?.[0];
                if (file) {
                  void handleWavFile(file);
                }
              }}
              className={`mt-3 border border-dashed border-black p-4 text-center transition-colors ${
                isDragging ? 'bg-[#EFEFEF]' : 'bg-[#FAFAFA]'
              }`}
            >
              <Upload className="mx-auto h-5 w-5 text-black" aria-hidden="true" />
              <p className="mt-2 text-xs font-semibold text-black">
                Drop a <code>.wav</code> file here or choose from your device
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,audio/wav"
                aria-label="Choose WAV file"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    void handleWavFile(file);
                  }
                }}
                className="sr-only"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="mt-3 inline-flex min-h-[44px] items-center justify-center border border-black bg-black px-4 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
              >
                Browse .wav file
              </button>
            </div>

            {uploadError && (
              <div
                role="alert"
                className="mt-3 flex items-start gap-2 border border-[#DC2626] bg-[#FEF2F2] p-3 text-xs text-[#B91C1C]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <div>
                  <p className="font-bold">WAV Validation Error</p>
                  <p className="mt-0.5 text-black">{uploadError}</p>
                </div>
              </div>
            )}
          </section>

          {/* 5 Synthetic Benchmark Presets */}
          <section
            aria-label="Synthetic benchmark WAV presets"
            className="border-[1.5px] border-black bg-white p-4"
          >
            <h2 className="text-sm font-extrabold uppercase tracking-wide text-black">
              2. Or Select a Synthetic Corridor Preset
            </h2>
            <p className="mt-1 text-xs text-[#404040]">
              Pre-generated 5.0 s 16 kHz mono WAVs from <code>data/sample_wavs/</code>.
            </p>

            <ul className="mt-3 divide-y divide-[#D4D4D4] border border-black">
              {presets.map((preset) => {
                const isActive =
                  selectionMode !== 'empty' && activeBenchmark?.id === preset.id;
                const previewScore = computeSleepDisruptionIndex(
                  preset.L_eq_db,
                  preset.L_max_db,
                  zone,
                  timePeriod === 'night' ? 23 : 14,
                );
                return (
                  <li key={preset.id}>
                    <button
                      type="button"
                      aria-pressed={selectionMode === 'preset' && isActive}
                      onClick={() => selectPreset(preset.id)}
                      className={`flex min-h-[52px] w-full items-center justify-between gap-2 px-3 py-2.5 text-left text-xs transition-colors ${
                        isActive
                          ? 'bg-[#F5F5F5] font-semibold ring-2 ring-inset ring-black'
                          : 'bg-white hover:bg-[#FAFAFA]'
                      }`}
                    >
                      <div className="min-w-0">
                        <p className="font-bold text-black">
                          {NOISE_CLASS_LABELS[preset.id]}
                        </p>
                        <p className="mt-0.5 text-[11px] text-[#525252] tabular-nums">
                          {preset.filename} · Leq {preset.L_eq_db} dB · Crest +
                          {preset.crest_factor_db} dB
                        </p>
                      </div>
                      <RiskBadge tier={previewScore.tier} score={previewScore.score} />
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>

          {/* Zone & Time Evaluation Context */}
          <section
            aria-label="Sleep score zone and time context"
            className="border-[1.5px] border-black bg-white p-4"
          >
            <h2 className="text-sm font-extrabold uppercase tracking-wide text-black">
              3. Evaluation Zone &amp; Time Window for S
            </h2>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="flex flex-col text-[11px] font-bold uppercase tracking-wide text-[#404040]">
                <span className="mb-1">CPCB Zone</span>
                <select
                  aria-label="Evaluation CPCB Zone"
                  value={zone}
                  onChange={(e) => setZone(e.target.value as CpcbZoneType)}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-1.5 text-xs font-semibold text-black"
                >
                  <option value="silence">Silence (40 night / 50 day)</option>
                  <option value="residential">Residential (45 night / 55 day)</option>
                  <option value="commercial">Commercial (55 night / 65 day)</option>
                  <option value="industrial">Industrial (70 night / 75 day)</option>
                </select>
              </label>

              <label className="flex flex-col text-[11px] font-bold uppercase tracking-wide text-[#404040]">
                <span className="mb-1">Time Window</span>
                <select
                  aria-label="Evaluation Time Window"
                  value={timePeriod}
                  onChange={(e) => setTimePeriod(e.target.value as 'night' | 'day')}
                  className="min-h-[44px] border border-black bg-white px-2.5 py-1.5 text-xs font-semibold text-black"
                >
                  <option value="night">Night: 22:00–06:00 (1.3&times;)</option>
                  <option value="day">Day: 06:00–22:00 (1.0&times;)</option>
                </select>
              </label>
            </div>
          </section>
        </div>

        {/* Right Column: Empty, Loading, or Sample Diagnostic Result */}
        <div className="lg:col-span-7">
          {checkingAudio ? (
            <div
              role="status"
              aria-live="polite"
              className="border-[1.5px] border-black bg-white p-6"
            >
              <p className="text-sm font-bold text-black">Reading WAV audio metadata...</p>
              <div className="mt-4 space-y-3">
                <div className="h-16 animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
                <div className="h-32 animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
              </div>
            </div>
          ) : selectionMode === 'empty' || !activeBenchmark || !sleepBreakdown ? (
            <section
              aria-label="No audio selected"
              className="border-[1.5px] border-black bg-white p-6"
            >
              <FileAudio className="h-7 w-7 text-black" aria-hidden="true" />
              <h2 className="mt-3 text-base font-extrabold text-black">
                No audio clip selected yet
              </h2>
              <p className="mt-1.5 max-w-xl text-xs leading-relaxed text-[#404040]">
                Choose one of the 5 synthetic corridor WAV presets on the left, or upload a custom{' '}
                <code>.wav</code> file (&ge; 3.0 s) to inspect its header metadata alongside a
                clearly labelled sample verification result (<strong>Leq</strong>,{' '}
                <strong>Lmax</strong>, crest factor, predicted class, and Sleep Score{' '}
                <strong>S</strong>).
              </p>

              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => selectPreset('vehicular_honking')}
                  className="min-h-[44px] border border-black bg-black px-3.5 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
                >
                  Load sample: Vehicular Honking
                </button>
                <button
                  type="button"
                  onClick={() => selectPreset('pa_loudspeaker')}
                  className="min-h-[44px] border border-black bg-white px-3.5 py-2 text-xs font-bold uppercase tracking-wide text-black hover:bg-[#F5F5F5]"
                >
                  Load sample: PA Loudspeaker
                </button>
              </div>
            </section>
          ) : (
            <section
              aria-label="Audio diagnostic result"
              aria-live="polite"
              className="space-y-4 border-[1.5px] border-black bg-white p-4 sm:p-5"
            >
              {/* Sample Result Label Header */}
              <div className="border-b border-black pb-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="border border-black bg-black px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white">
                    {selectionMode === 'upload'
                      ? 'SAMPLE RESULT (NO BACKEND) · UPLOADED WAV INSPECTED'
                      : 'SAMPLE BENCHMARK RESULT · SYNTHETIC 5S WAV'}
                  </span>
                  <RiskBadge tier={sleepBreakdown.tier} score={sleepBreakdown.score} />
                </div>

                {selectionMode === 'upload' && uploadedWav ? (
                  <div className="mt-2.5 border border-black bg-[#F7F7F7] p-3 text-xs">
                    <p className="font-bold text-black">
                      Uploaded file verified in browser: {uploadedWav.fileName}
                    </p>
                    <p className="mt-0.5 text-[#404040] tabular-nums">
                      {uploadedWav.formatLabel} · {uploadedWav.channels} ch ·{' '}
                      {uploadedWav.sampleRate} Hz · {uploadedWav.durationSec}s ·{' '}
                      {(uploadedWav.fileSizeBytes / 1024).toFixed(1)} KB
                    </p>
                    <div className="mt-2 flex flex-wrap items-center gap-2">
                      <label className="text-[11px] font-bold uppercase text-[#404040]">
                        Shown sample profile:
                        <select
                          aria-label="Sample benchmark profile for uploaded WAV"
                          value={activePresetId}
                          onChange={(e) => setActivePresetId(e.target.value as NoiseClassId)}
                          className="ml-2 min-h-[36px] border border-black bg-white px-2 py-1 text-xs font-semibold text-black"
                        >
                          {presets.map((p) => (
                            <option key={p.id} value={p.id}>
                              {NOISE_CLASS_LABELS[p.id]} ({p.filename})
                            </option>
                          ))}
                        </select>
                      </label>
                    </div>
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-[#404040] tabular-nums">
                    File: <strong>{activeBenchmark.filename}</strong> · PCM{' '}
                    {activeBenchmark.bits_per_sample}-bit · {activeBenchmark.channels} ch ·{' '}
                    {activeBenchmark.sample_rate} Hz · {activeBenchmark.duration_sec.toFixed(1)}s
                  </p>
                )}

                {/* Audio Playback */}
                {(selectionMode === 'upload' ? uploadedAudioUrl : activeBenchmark.audioUrl) && (
                  <div className="mt-3">
                    <audio
                      controls
                      src={
                        selectionMode === 'upload'
                          ? uploadedAudioUrl ?? undefined
                          : activeBenchmark.audioUrl
                      }
                      className="h-10 w-full"
                    />
                  </div>
                )}
              </div>

              {/* Plain-Language Metric Strip */}
              <div className="grid grid-cols-2 gap-3 border-b border-[#D4D4D4] pb-4 sm:grid-cols-4">
                <div>
                  <p className="text-[11px] font-bold uppercase text-[#525252]">
                    Leq (Avg loudness)
                  </p>
                  <p className="mt-0.5 text-xl font-extrabold tabular-nums text-black">
                    {activeBenchmark.L_eq_db} <span className="text-xs font-semibold">dB(A)</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] font-bold uppercase text-[#525252]">
                    Lmax (Peak burst)
                  </p>
                  <p className="mt-0.5 text-xl font-extrabold tabular-nums text-black">
                    {activeBenchmark.L_max_db} <span className="text-xs font-semibold">dB(A)</span>
                  </p>
                </div>
                <div>
                  <p className="text-[11px] font-bold uppercase text-[#525252]">
                    Crest factor
                  </p>
                  <p className="mt-0.5 text-xl font-extrabold tabular-nums text-black">
                    +{activeBenchmark.crest_factor_db}{' '}
                    <span className="text-xs font-semibold">dB</span>
                  </p>
                  <p className="text-[11px] text-[#525252]">Lmax &minus; Leq jump</p>
                </div>
                <div>
                  <p className="text-[11px] font-bold uppercase text-[#525252]">
                    Sleep Score S
                  </p>
                  <p
                    className="mt-0.5 text-xl font-extrabold tabular-nums"
                    style={{ color: sleepBreakdown.tierColor }}
                  >
                    {sleepBreakdown.score} <span className="text-xs font-semibold text-black">/ 100</span>
                  </p>
                  <p className="text-[11px] font-semibold text-black">{sleepBreakdown.tier}</p>
                </div>
              </div>

              {/* Statutory & Sleep Evaluation */}
              <div className="border border-[#D4D4D4] bg-[#F7F7F7] p-3 text-xs leading-relaxed">
                <p className="font-bold text-black">
                  CPCB &amp; Sleep Impact ({zone.toUpperCase()} ·{' '}
                  {sleepBreakdown.isNight ? 'Night 22:00–06:00' : 'Day 06:00–22:00'})
                </p>
                <p className="mt-1 tabular-nums text-[#262626]">
                  Statutory limit: <strong>{sleepBreakdown.statutoryLimit} dB(A)</strong> ·{' '}
                  {sleepBreakdown.isViolation ? (
                    <span className="font-bold text-[#DC2626]">
                      Exceeds limit by +{sleepBreakdown.deltaDb} dB(A)
                    </span>
                  ) : (
                    <span className="font-bold text-[#15803D]">
                      Within limit ({sleepBreakdown.deltaDb} dB(A))
                    </span>
                  )}{' '}
                  · WHO bedroom benchmark: &lt; {WHO_SLEEP_BENCHMARKS.indoorBedroomLaeq}–
                  {WHO_SLEEP_BENCHMARKS.indoorBedroomLamax} dB(A).
                </p>
                <p className="mt-1 tabular-nums text-[#404040]">
                  Formula: <code>E_base = {sleepBreakdown.eBase}</code> +{' '}
                  <code>P_impulse = {sleepBreakdown.pImpulse}</code> &times;{' '}
                  <code>W_time = {sleepBreakdown.wTime}&times;</code> &rarr;{' '}
                  <strong>S = {sleepBreakdown.score}/100</strong>
                </p>
              </div>

              {/* Client-Decoded Waveform Amplitude Envelope */}
              {activeEnvelope && (
                <div>
                  <div className="flex items-center justify-between text-xs">
                    <h3 className="font-bold uppercase tracking-wide text-black">
                      Waveform Peak Envelope (Decoded in Browser)
                    </h3>
                    <span className="text-[11px] text-[#525252] tabular-nums">
                      0.0 s &rarr;{' '}
                      {selectionMode === 'upload' && uploadedWav
                        ? `${uploadedWav.durationSec} s`
                        : `${activeBenchmark.duration_sec.toFixed(1)} s`}
                    </span>
                  </div>
                  <div className="mt-1.5 border border-black bg-[#FAFAFA] p-2">
                    <svg
                      role="img"
                      aria-label="Normalized waveform amplitude envelope"
                      viewBox="0 0 320 64"
                      className="h-16 w-full"
                      preserveAspectRatio="none"
                    >
                      <line x1="0" y1="32" x2="320" y2="32" stroke="#D4D4D4" strokeWidth="1" />
                      {activeEnvelope.map((amp, idx) => {
                        const barH = Math.max(2, amp * 58);
                        const x = idx * 4;
                        const y = 32 - barH / 2;
                        return (
                          <rect
                            key={idx}
                            x={x}
                            y={y}
                            width="2.6"
                            height={barH}
                            fill="#000000"
                          />
                        );
                      })}
                    </svg>
                  </div>
                </div>
              )}

              {/* Predicted Noise Class & 5-Class Probabilities */}
              <div className="grid gap-4 border-t border-[#D4D4D4] pt-4 sm:grid-cols-2">
                <div>
                  <h3 className="text-xs font-bold uppercase tracking-wide text-[#525252]">
                    Predicted Noise Class (Sample Result)
                  </h3>
                  <p className="mt-1 text-base font-extrabold text-black">
                    {NOISE_CLASS_LABELS[activeBenchmark.predicted_class]}
                  </p>
                  <p className="mt-0.5 text-xs text-[#404040] tabular-nums">
                    Sample clip confidence:{' '}
                    <strong>{(activeBenchmark.confidence * 100).toFixed(1)}%</strong>
                  </p>

                  {activeBenchmark.predicted_class === 'pa_loudspeaker' && (
                    <div className="mt-2.5 border border-black bg-[#FFFBEB] p-2.5 text-xs text-black">
                      <strong>Honest Model Note (pa_loudspeaker):</strong> Although the synthetic
                      master WAV matches cleanly, 5-fold CV across the 150-clip set yielded{' '}
                      <strong className="tabular-nums">F1 0.625</strong> and{' '}
                      <strong className="tabular-nums">recall 0.455</strong> (6 of 11 PA clips were
                      confused with continuous traffic or construction piling).
                    </div>
                  )}
                </div>

                <div>
                  <h3 className="text-xs font-bold uppercase tracking-wide text-[#525252]">
                    5-Class Probability Split
                  </h3>
                  <ul className="mt-2 space-y-2">
                    {CLASS_ORDER.map((cls) => {
                      const pct = Math.round((activeBenchmark.probabilities[cls] ?? 0) * 1000) / 10;
                      const isWinner = cls === activeBenchmark.predicted_class;
                      return (
                        <li key={cls} className="text-xs">
                          <div className="flex justify-between gap-2">
                            <span className={isWinner ? 'font-bold text-black' : 'text-[#525252]'}>
                              {NOISE_CLASS_LABELS[cls]}
                            </span>
                            <span className="tabular-nums font-semibold text-black">
                              {pct.toFixed(1)}%
                            </span>
                          </div>
                          <div className="mt-1 h-2 w-full border border-[#D4D4D4] bg-white">
                            <div
                              className="h-full"
                              style={{
                                width: `${Math.max(pct, pct > 0 ? 2 : 0)}%`,
                                backgroundColor: isWinner ? '#000000' : '#A3A3A3',
                              }}
                            />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              </div>

              {/* Extracted Acoustic Features */}
              <div className="border-t border-[#D4D4D4] pt-3 text-xs">
                <h3 className="font-bold uppercase tracking-wide text-[#525252]">
                  Extracted Spectral Signatures (from Python Audio Pipeline)
                </h3>
                <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-5">
                  <div className="border border-[#D4D4D4] p-2">
                    <span className="block text-[10px] font-bold uppercase text-[#525252]">
                      Centroid
                    </span>
                    <span className="tabular-nums font-bold">
                      {activeBenchmark.features.spectral_centroid.toFixed(0)} Hz
                    </span>
                  </div>
                  <div className="border border-[#D4D4D4] p-2">
                    <span className="block text-[10px] font-bold uppercase text-[#525252]">
                      Low (&lt;300 Hz)
                    </span>
                    <span className="tabular-nums font-bold">
                      {(activeBenchmark.features.low_ratio * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="border border-[#D4D4D4] p-2">
                    <span className="block text-[10px] font-bold uppercase text-[#525252]">
                      Mid/Horn Band
                    </span>
                    <span className="tabular-nums font-bold">
                      {(activeBenchmark.features.horn_ratio * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="border border-[#D4D4D4] p-2">
                    <span className="block text-[10px] font-bold uppercase text-[#525252]">
                      85% Rolloff
                    </span>
                    <span className="tabular-nums font-bold">
                      {activeBenchmark.features.rolloff.toFixed(0)} Hz
                    </span>
                  </div>
                  <div className="col-span-2 border border-[#D4D4D4] p-2 sm:col-span-1">
                    <span className="block text-[10px] font-bold uppercase text-[#525252]">
                      Zero-Crossing
                    </span>
                    <span className="tabular-nums font-bold">
                      {activeBenchmark.features.zcr.toFixed(4)}
                    </span>
                  </div>
                </div>
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
