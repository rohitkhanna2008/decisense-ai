import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Download,
  RefreshCw,
} from 'lucide-react';
import { GlossaryStrip } from '../components/GlossaryStrip';
import { RiskBadge } from '../components/RiskBadge';
import {
  CPCB_LIMITS,
  NOISE_CLASS_LABELS,
  WHO_SLEEP_BENCHMARKS,
  computeSleepDisruptionIndex,
  getRiskTier,
} from '../lib/acousticMath';
import {
  fetchCpcbComplianceSummary,
  fetchModelEvaluationReport,
} from '../services/api';
import type {
  CpcbZoneComplianceRow,
  ModelEvaluationReport,
  NoiseClassId,
} from '../types/decisense';

const CLASS_ORDER: NoiseClassId[] = [
  'vehicular_honking',
  'continuous_traffic',
  'construction_piling',
  'pa_loudspeaker',
  'ambient_baseline',
];

// Exact normalized confusion matrix counts from Fig. 5 / evaluate_model.py (Stratified 5-Fold CV, n=150)
const CONFUSION_MATRIX_ROWS: {
  truth: NoiseClassId;
  counts: Record<NoiseClassId, number>;
}[] = [
  {
    truth: 'vehicular_honking',
    counts: {
      vehicular_honking: 42,
      continuous_traffic: 0,
      construction_piling: 0,
      pa_loudspeaker: 0,
      ambient_baseline: 0,
    },
  },
  {
    truth: 'continuous_traffic',
    counts: {
      vehicular_honking: 0,
      continuous_traffic: 44,
      construction_piling: 0,
      pa_loudspeaker: 0,
      ambient_baseline: 0,
    },
  },
  {
    truth: 'construction_piling',
    counts: {
      vehicular_honking: 0,
      continuous_traffic: 0,
      construction_piling: 12,
      pa_loudspeaker: 0,
      ambient_baseline: 0,
    },
  },
  {
    truth: 'pa_loudspeaker',
    counts: {
      vehicular_honking: 0,
      continuous_traffic: 4,
      construction_piling: 2,
      pa_loudspeaker: 5,
      ambient_baseline: 0,
    },
  },
  {
    truth: 'ambient_baseline',
    counts: {
      vehicular_honking: 0,
      continuous_traffic: 0,
      construction_piling: 0,
      pa_loudspeaker: 0,
      ambient_baseline: 41,
    },
  },
];

// Table V from IEEE paper — analytical verification scenarios
const PAPER_SCENARIOS = [
  {
    id: 'A',
    label: 'A. Commercial night, at limit + horns',
    zone: 'commercial' as const,
    hour: 23,
    leq: 55.0,
    lmax: 80.0,
    paperScore: 29.3,
  },
  {
    id: 'B',
    label: 'B. Residential day, steady traffic',
    zone: 'residential' as const,
    hour: 14,
    leq: 60.0,
    lmax: 68.0,
    paperScore: 10.0,
  },
  {
    id: 'C',
    label: 'C. Steady night (no impulse)',
    zone: 'commercial' as const,
    hour: 23,
    leq: 62.56,
    lmax: 70.0,
    paperScore: 19.7,
  },
  {
    id: "C'",
    label: "C'. Same night + 10 horns (88 dB)",
    zone: 'commercial' as const,
    hour: 23,
    leq: 62.56,
    lmax: 88.0,
    paperScore: 49.8,
  },
  {
    id: 'D',
    label: 'D. Silence zone night',
    zone: 'silence' as const,
    hour: 23,
    leq: 48.0,
    lmax: 60.0,
    paperScore: 24.7,
  },
  {
    id: 'E',
    label: 'E. Residential night, severe impulse',
    zone: 'residential' as const,
    hour: 23,
    leq: 70.0,
    lmax: 100.0,
    paperScore: 100.0,
  },
];

export function ModelComplianceScreen() {
  const [report, setReport] = useState<ModelEvaluationReport | null>(null);
  const [cpcbRows, setCpcbRows] = useState<CpcbZoneComplianceRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [zoneView, setZoneView] = useState<'all' | 'Night' | 'Day'>('all');

  const loadComplianceData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [rep, audit] = await Promise.all([
        fetchModelEvaluationReport(),
        fetchCpcbComplianceSummary(),
      ]);
      setReport(rep);
      setCpcbRows(audit);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to load CPCB compliance summary or model evaluation report.',
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadComplianceData();
  }, [loadComplianceData]);

  const filteredCpcbRows = useMemo(() => {
    if (zoneView === 'all') return cpcbRows;
    return cpcbRows.filter((r) => r.time_window === zoneView);
  }, [cpcbRows, zoneView]);

  const triggerDownload = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleDownloadReportJson = () => {
    if (!report) return;
    triggerDownload(
      JSON.stringify(report, null, 2),
      'model_evaluation_report.json',
      'application/json',
    );
  };

  const handleDownloadCpcbCsv = () => {
    if (cpcbRows.length === 0) return;
    const header =
      'zone_type,time_window,sample_count,cpcb_limit_db,mean_l_eq_db,peak_l_max_db,mean_sleep_score,cpcb_violation_rate_pct\n';
    const body = cpcbRows
      .map((r) =>
        [
          r.zone_type,
          r.time_window,
          r.sample_count,
          r.cpcb_limit_db,
          r.mean_l_eq_db,
          r.peak_l_max_db,
          r.mean_sleep_score,
          r.cpcb_violation_rate_pct,
        ].join(','),
      )
      .join('\n');
    triggerDownload(header + body, 'cpcb_zone_compliance_summary.csv', 'text/csv;charset=utf-8');
  };

  if (loading) {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mx-auto max-w-7xl space-y-4 px-3 py-4 sm:px-6"
      >
        <span className="sr-only">Loading model benchmarks and CPCB compliance data...</span>
        <div className="h-14 w-full animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="h-72 animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
          <div className="h-72 animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
        </div>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
        <div role="alert" className="border-2 border-black bg-white p-6">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#DC2626]" aria-hidden="true" />
            <div>
              <h2 className="text-lg font-extrabold text-black">
                Failed to load model &amp; compliance artifacts
              </h2>
              <p className="mt-1 text-sm text-[#404040]">
                {error ?? 'Evaluation report JSON is missing.'}
              </p>
              <button
                type="button"
                onClick={() => void loadComplianceData()}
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

  const deep = report.primary_deep_classifier;
  const rf = report.baseline_feature_classifier;
  const paMetric = report.per_class_metrics.pa_loudspeaker;

  return (
    <div className="mx-auto max-w-7xl space-y-4 px-3 py-3 sm:px-6 sm:py-4">
      {/* Header + Artifact Downloads */}
      <div className="flex flex-col gap-3 border-b border-black pb-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-lg font-extrabold tracking-tight text-black sm:text-xl">
            Model Evaluation, CPCB Statutory Limits &amp; Limitations
          </h1>
          <p className="mt-0.5 text-xs text-[#404040]">
            {report.validation_strategy} on{' '}
            <span className="tabular-nums font-semibold">{report.dataset_sample_count}</span>{' '}
            synthetic clips ({report.inference_latency_ms_per_clip} ms/clip feature + inference
            latency) · Generated {report.timestamp}.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handleDownloadCpcbCsv}
            disabled={cpcbRows.length === 0}
            className="inline-flex min-h-[44px] items-center gap-1.5 border border-black bg-white px-3 py-2 text-xs font-bold uppercase tracking-wide text-black hover:bg-[#F5F5F5] disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Audit CSV
          </button>
          <button
            type="button"
            onClick={handleDownloadReportJson}
            className="inline-flex min-h-[44px] items-center gap-1.5 border border-black bg-black px-3 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Eval Report JSON
          </button>
        </div>
      </div>

      <GlossaryStrip />

      {/* Two-Column Core: CPCB Limits + Audit (Left) & Per-Class F1 (Right) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* CPCB Statutory Limits & Synthetic Zone Audit */}
        <section
          aria-label="CPCB statutory limits and zone audit"
          className="space-y-4 lg:col-span-6"
        >
          <div className="border-[1.5px] border-black bg-white">
            <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
              <h2 className="font-bold uppercase tracking-wide text-black">
                1. CPCB Noise Rules (2000) &amp; WHO Sleep Targets
              </h2>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-black text-[11px] uppercase text-[#525252]">
                    <th className="px-3 py-2 font-bold">Zone Category</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Day (06:00–22:00)</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Night (22:00–06:00)</th>
                    <th className="px-3 py-2 font-bold">WHO Sleep Target</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D4D4]">
                  <tr className="bg-[#FAFAFA]">
                    <td className="px-3 py-2.5 font-bold text-black">
                      Silence (&le;100 m, Zone D)
                    </td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.day.silence} dB(A)
                    </td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.night.silence} dB(A)
                    </td>
                    <td className="px-3 py-2.5 tabular-nums text-[#404040]">
                      {WHO_SLEEP_BENCHMARKS.facadeNightLaeq} / {WHO_SLEEP_BENCHMARKS.facadeNightLamax}{' '}
                      dB(A) Lmax (facade)
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-2.5 font-bold text-black">Residential (Zone C)</td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.day.residential} dB(A)
                    </td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.night.residential} dB(A)
                    </td>
                    <td className="px-3 py-2.5 tabular-nums text-[#404040]">
                      {WHO_SLEEP_BENCHMARKS.indoorBedroomLaeq} /{' '}
                      {WHO_SLEEP_BENCHMARKS.indoorBedroomLamax} dB(A) (bedroom / facade LAeq)
                    </td>
                  </tr>
                  <tr>
                    <td className="px-3 py-2.5 font-bold text-black">Commercial (Zone B)</td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.day.commercial} dB(A)
                    </td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.night.commercial} dB(A)
                    </td>
                    <td className="px-3 py-2.5 text-[#525252]">Not specified</td>
                  </tr>
                  <tr>
                    <td className="px-3 py-2.5 font-bold text-black">Industrial (Zone A)</td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.day.industrial} dB(A)
                    </td>
                    <td className="px-3 py-2.5 tabular-nums font-bold">
                      {CPCB_LIMITS.night.industrial} dB(A)
                    </td>
                    <td className="px-3 py-2.5 text-[#525252]">Not specified</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p className="border-t border-[#D4D4D4] px-3 py-2 text-[11px] text-[#404040]">
              Enforced in Tamil Nadu by TNPCB. Night is strictly{' '}
              <strong className="tabular-nums">22:00–06:00</strong>; WHO 2018 sets road traffic{' '}
              <span className="tabular-nums">Lnight = {WHO_SLEEP_BENCHMARKS.who2018Lnight} dB</span>{' '}
              and <span className="tabular-nums">Lden = {WHO_SLEEP_BENCHMARKS.who2018Lden} dB</span>{' '}
              without an LAmax spike cap.
            </p>
          </div>

          {/* Synthetic Zone Audit Summary */}
          <div className="border-[1.5px] border-black bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
              <h2 className="font-bold uppercase tracking-wide text-black">
                2. Synthetic Zone Audit (cpcb_zone_compliance_summary.csv)
              </h2>
              <div className="flex gap-1" role="group" aria-label="Filter zone audit window">
                {(['all', 'Night', 'Day'] as const).map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    aria-pressed={zoneView === opt}
                    onClick={() => setZoneView(opt)}
                    className={`min-h-[30px] border px-2 py-0.5 text-[11px] font-bold uppercase ${
                      zoneView === opt
                        ? 'border-black bg-black text-white'
                        : 'border-black bg-white text-black hover:bg-[#EFEFEF]'
                    }`}
                  >
                    {opt === 'all' ? 'All' : opt}
                  </button>
                ))}
              </div>
            </div>

            {filteredCpcbRows.length === 0 ? (
              <p className="p-4 text-xs text-[#404040]">
                No CPCB audit rows found for the selected time window.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-black text-[11px] uppercase text-[#525252]">
                      <th className="px-3 py-2 font-bold">Zone</th>
                      <th className="px-3 py-2 font-bold">Window</th>
                      <th className="px-3 py-2 font-bold tabular-nums">n</th>
                      <th className="px-3 py-2 font-bold tabular-nums">Limit</th>
                      <th className="px-3 py-2 font-bold tabular-nums">Mean Leq</th>
                      <th className="px-3 py-2 font-bold tabular-nums">Peak Lmax</th>
                      <th className="px-3 py-2 font-bold">Mean S</th>
                      <th className="px-3 py-2 font-bold tabular-nums">Breach</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#D4D4D4]">
                    {filteredCpcbRows.map((row) => {
                      const roundedS = Math.round(row.mean_sleep_score);
                      return (
                        <tr key={`${row.zone_type}-${row.time_window}`}>
                          <td className="px-3 py-2 font-bold text-black">{row.zone_type}</td>
                          <td className="px-3 py-2 text-[#404040]">{row.time_window}</td>
                          <td className="px-3 py-2 tabular-nums">{row.sample_count}</td>
                          <td className="px-3 py-2 tabular-nums">{row.cpcb_limit_db} dB</td>
                          <td className="px-3 py-2 tabular-nums font-semibold">
                            {row.mean_l_eq_db} dB
                          </td>
                          <td className="px-3 py-2 tabular-nums">{row.peak_l_max_db} dB</td>
                          <td className="px-3 py-2">
                            <RiskBadge
                              tier={getRiskTier(roundedS)}
                              score={row.mean_sleep_score}
                            />
                          </td>
                          <td className="px-3 py-2 tabular-nums font-bold">
                            {row.cpcb_violation_rate_pct}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        {/* Per-Class F1 & Confusion Matrix */}
        <section
          aria-label="Synthetic 5-fold CV model performance"
          className="space-y-4 lg:col-span-6"
        >
          <div className="border-[1.5px] border-black bg-white">
            <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
              <h2 className="font-bold uppercase tracking-wide text-black">
                3. Synthetic Verification Benchmarks (5-Fold Stratified CV)
              </h2>
            </div>

            {/* Summary Strip */}
            <div className="grid grid-cols-2 gap-3 border-b border-black p-3 sm:grid-cols-4">
              <div>
                <p className="text-[11px] font-bold uppercase text-[#525252]">Deep MLP Acc</p>
                <p className="mt-0.5 text-lg font-extrabold tabular-nums text-black">
                  {(deep.accuracy * 100).toFixed(1)}%
                </p>
                <p className="text-[11px] text-[#525252]">Synthetic test set</p>
              </div>
              <div>
                <p className="text-[11px] font-bold uppercase text-[#525252]">Macro F1</p>
                <p className="mt-0.5 text-lg font-extrabold tabular-nums text-black">
                  {deep.macro_f1.toFixed(3)}
                </p>
                <p className="text-[11px] text-[#525252]">
                  Rec {deep.macro_recall.toFixed(3)}
                </p>
              </div>
              <div>
                <p className="text-[11px] font-bold uppercase text-[#525252]">RF Baseline</p>
                <p className="mt-0.5 text-lg font-extrabold tabular-nums text-black">
                  {rf.macro_f1.toFixed(3)} F1
                </p>
                <p className="text-[11px] text-[#525252]">100% on synth features</p>
              </div>
              <div>
                <p className="text-[11px] font-bold uppercase text-[#525252]">Latency</p>
                <p className="mt-0.5 text-lg font-extrabold tabular-nums text-black">
                  {report.inference_latency_ms_per_clip} ms
                </p>
                <p className="text-[11px] text-[#525252]">Per 5 s clip</p>
              </div>
            </div>

            {/* Per-Class F1 Table (with honest pa_loudspeaker emphasis) */}
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-black text-[11px] uppercase text-[#525252]">
                    <th className="px-3 py-2 font-bold">Noise Class</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Precision</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Recall</th>
                    <th className="px-3 py-2 font-bold tabular-nums">F1-Score</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Support (n)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D4D4]">
                  {CLASS_ORDER.map((cls) => {
                    const m = report.per_class_metrics[cls];
                    const isWeak = cls === 'pa_loudspeaker';
                    return (
                      <tr
                        key={cls}
                        className={isWeak ? 'bg-[#FFFBEB]' : 'bg-white'}
                      >
                        <td className="px-3 py-2.5 font-bold text-black">
                          <span>{NOISE_CLASS_LABELS[cls]}</span>
                          {isWeak && (
                            <span className="ml-2 inline-block border border-black bg-white px-1.5 py-0.5 text-[10px] font-bold uppercase">
                              Weak class
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 tabular-nums">{m.precision.toFixed(3)}</td>
                        <td className="px-3 py-2.5 tabular-nums font-bold">
                          {m.recall.toFixed(3)}
                        </td>
                        <td className="px-3 py-2.5 tabular-nums font-extrabold">
                          {m.f1_score.toFixed(3)}
                        </td>
                        <td className="px-3 py-2.5 tabular-nums">{m.support}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Honest callout on pa_loudspeaker */}
            <div
              role="note"
              className="border-t border-black bg-[#FFFBEB] p-3 text-xs leading-relaxed text-black"
            >
              <p className="font-bold">
                Honest Result — <code>pa_loudspeaker</code> (F1{' '}
                <span className="tabular-nums">{paMetric.f1_score.toFixed(3)}</span>, Recall{' '}
                <span className="tabular-nums">{paMetric.recall.toFixed(3)}</span>, n=
                <span className="tabular-nums">{paMetric.support}</span>):
              </p>
              <p className="mt-1 text-[#262626]">
                While precision is <span className="tabular-nums">1.000</span>, the 66-feature MLP
                misses more than half of PA loudspeaker clips in 5-fold CV (only{' '}
                <span className="tabular-nums">5/11</span> recalled correctly;{' '}
                <span className="tabular-nums">4/11</span> are misclassified as{' '}
                <em>Continuous Traffic</em> and <span className="tabular-nums">2/11</span> as{' '}
                <em>Construction Piling</em>) due to low sample support and mid-band overlap.
                Fine-tuning the proposed YAMNet (1024-D) + 1D-CNN branch awaits real field data.
              </p>
            </div>
          </div>

          {/* Normalized Confusion Matrix (Fig. 5) */}
          <div className="border-[1.5px] border-black bg-white">
            <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
              <h2 className="font-bold uppercase tracking-wide text-black">
                4. Normalized Confusion Matrix (5-Fold CV, Synthetic n=150)
              </h2>
            </div>

            <div className="overflow-x-auto p-3">
              <table className="w-full border-collapse text-center text-[11px]">
                <thead>
                  <tr>
                    <th className="border border-black bg-[#F7F7F7] px-2 py-1.5 text-left font-bold">
                      Truth \ Pred
                    </th>
                    {CLASS_ORDER.map((pred) => (
                      <th
                        key={pred}
                        className="border border-black bg-[#F7F7F7] px-2 py-1.5 font-bold"
                      >
                        {NOISE_CLASS_LABELS[pred].split(' ')[0]}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {CONFUSION_MATRIX_ROWS.map((row) => {
                    const rowTotal = Object.values(row.counts).reduce((a, b) => a + b, 0);
                    return (
                      <tr key={row.truth}>
                        <th className="border border-black bg-[#FAFAFA] px-2 py-2 text-left font-bold text-black">
                          {NOISE_CLASS_LABELS[row.truth]}
                        </th>
                        {CLASS_ORDER.map((pred) => {
                          const n = row.counts[pred];
                          const ratio = rowTotal > 0 ? n / rowTotal : 0;
                          const pct = (ratio * 100).toFixed(1);
                          const isDark = ratio >= 0.5;
                          const bg =
                            ratio === 1
                              ? '#000000'
                              : ratio >= 0.45
                                ? '#525252'
                                : ratio >= 0.3
                                  ? '#A3A3A3'
                                  : ratio > 0
                                    ? '#E5E5E5'
                                    : '#FFFFFF';
                          return (
                            <td
                              key={pred}
                              className="border border-black px-2 py-2 tabular-nums font-bold"
                              style={{
                                backgroundColor: bg,
                                color: isDark ? '#FFFFFF' : '#000000',
                              }}
                            >
                              {pct}%
                              <span className="block text-[10px] font-normal">(n={n})</span>
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>

      {/* Analytical Proof & Table V Verification */}
      <section
        aria-label="Analytical verification of nocturnal impulse masking"
        className="border-[1.5px] border-black bg-white"
      >
        <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
          <h2 className="font-bold uppercase tracking-wide text-black">
            5. Why Leq Alone Masks Night Sleep Disruption (Paper Section VII.C &amp; Table V)
          </h2>
        </div>
        <div className="p-3 text-xs leading-relaxed text-[#262626]">
          <p>
            Over an 8-hour commercial night (<span className="tabular-nums">28,800 s</span>) at{' '}
            <span className="tabular-nums">Lb = 62.0 dB(A)</span>, adding ten 1-second horn blasts
            at <span className="tabular-nums">88.0 dB(A)</span> (<span className="tabular-nums">0.035%</span>{' '}
            of night duration, carrying <span className="tabular-nums">12.1%</span> of total
            acoustic energy) lifts 8-hour <strong>Leq</strong> by only{' '}
            <strong className="tabular-nums">+0.56 dB(A)</strong> (to{' '}
            <span className="tabular-nums">62.56 dB(A)</span>), while crest factor jumps to{' '}
            <span className="tabular-nums">25.44 dB</span> and Sleep Score <strong>S</strong> surges
            from <span className="tabular-nums font-bold">19.7</span> (Low) to{' '}
            <span className="tabular-nums font-bold">49.8</span> (Moderate,{' '}
            <span className="tabular-nums">+30.1 pts</span>).
          </p>
        </div>
        <div className="overflow-x-auto border-t border-[#D4D4D4]">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-black text-[11px] uppercase text-[#525252]">
                <th className="px-3 py-2 font-bold">Paper Scenario</th>
                <th className="px-3 py-2 font-bold tabular-nums">Limit</th>
                <th className="px-3 py-2 font-bold tabular-nums">Leq</th>
                <th className="px-3 py-2 font-bold tabular-nums">Crest (Cf)</th>
                <th className="px-3 py-2 font-bold tabular-nums">E_base</th>
                <th className="px-3 py-2 font-bold tabular-nums">P_imp</th>
                <th className="px-3 py-2 font-bold">Sleep Score S</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#D4D4D4]">
              {PAPER_SCENARIOS.map((sc) => {
                const res = computeSleepDisruptionIndex(sc.leq, sc.lmax, sc.zone, sc.hour);
                return (
                  <tr key={sc.id}>
                    <td className="px-3 py-2 font-semibold text-black">{sc.label}</td>
                    <td className="px-3 py-2 tabular-nums">{res.statutoryLimit} dB</td>
                    <td className="px-3 py-2 tabular-nums">{sc.leq} dB</td>
                    <td className="px-3 py-2 tabular-nums">{res.crestFactor} dB</td>
                    <td className="px-3 py-2 tabular-nums">{res.eBase}</td>
                    <td className="px-3 py-2 tabular-nums">{res.pImpulse}</td>
                    <td className="px-3 py-2">
                      <RiskBadge tier={res.tier} score={res.score} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Documented Limitations & Field Readiness */}
      <section
        aria-label="System limitations and pending validation"
        className="border-[1.5px] border-black bg-white p-4"
      >
        <h2 className="text-sm font-extrabold uppercase tracking-wide text-black">
          6. Known Limitations &amp; Pre-Deployment Status (Paper Sections VIII, XII &amp; XV)
        </h2>
        <div className="mt-3 grid gap-3 text-xs leading-relaxed text-[#262626] sm:grid-cols-2">
          <div className="border border-[#D4D4D4] p-3">
            <h3 className="font-bold text-black">Synthetic Verification vs. Field Corpus</h3>
            <p className="mt-1">
              All accuracy (<span className="tabular-nums">96.0%</span> MLP,{' '}
              <span className="tabular-nums">100%</span> Random Forest) and compliance percentages
              come from <span className="tabular-nums">150</span> synthetic verification clips, not
              live sensors. The <span className="tabular-nums">N &ge; 300</span> multi-seasonal
              Chennai field campaign, session-grouped CV, and human sleep-survey correlation (
              <code>r &ge; 0.70</code> target) remain pending.
            </p>
          </div>

          <div className="border border-[#D4D4D4] p-3">
            <h3 className="font-bold text-black">Acoustic &amp; Classifier Gaps</h3>
            <p className="mt-1">
              <code>pa_loudspeaker</code> recall is <span className="tabular-nums">0.455</span> (F1{' '}
              <span className="tabular-nums">0.625</span>). Consumer MEMS smartphone microphones
              vary by <span className="tabular-nums">&sim;&plusmn;2 dB</span> and can clip on
              close-range air-horns; wind (&lt;100 Hz) and rain (1–8 kHz) interfere without
              weather gating.
            </p>
          </div>

          <div className="border border-[#D4D4D4] p-3">
            <h3 className="font-bold text-black">Spatial &amp; Interpolation Simplifications</h3>
            <p className="mt-1">
              Euclidean k-NN IDW (<span className="tabular-nums">k=5, p=2</span>) ignores building
              shielding and street-canyon reflections, and smartphone GNSS drifts{' '}
              <span className="tabular-nums">5–15 m</span>. Neighbor class attribution uses an
              unweighted majority vote, so quiet campus logs can label an adjacent noisy arterial as{' '}
              <em>Ambient Baseline</em>.
            </p>
          </div>

          <div className="border border-[#D4D4D4] p-3">
            <h3 className="font-bold text-black">Privacy &amp; Edge Power Constraints</h3>
            <p className="mt-1">
              On-device processing and waveform deletion are planned. Streamlit uploads are processed on the server. The browser-only React demo parses WAVs locally. Planned edge processing would discard waveforms after A-weighting
              and feature extraction, logging only anonymized metrics (Leq, Lmax, S), labels, and
              snapped coordinates; continuous edge DSP incurs smartphone battery drain.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
