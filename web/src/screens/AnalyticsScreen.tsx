import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Download,
  RefreshCw,
  RotateCcw,
} from 'lucide-react';
import { GlossaryStrip } from '../components/GlossaryStrip';
import { RiskBadge } from '../components/RiskBadge';
import {
  CPCB_LIMITS,
  NOISE_CLASS_LABELS,
  computeSleepDisruptionIndex,
  getRiskTier,
} from '../lib/acousticMath';
import { fetchAudioLogs } from '../services/api';
import type {
  AudioLogRecord,
  CpcbZoneType,
  NoiseClassId,
  TimeWindowFilter,
} from '../types/decisense';

const CLASS_ORDER: NoiseClassId[] = [
  'continuous_traffic',
  'vehicular_honking',
  'ambient_baseline',
  'construction_piling',
  'pa_loudspeaker',
];

const ZONE_ORDER: Exclude<CpcbZoneType, 'industrial'>[] = [
  'silence',
  'residential',
  'commercial',
];

const PAGE_SIZE = 15;

interface EnrichedLog extends AudioLogRecord {
  sleepScore: number;
  isViolation: boolean;
  statutoryLimit: number;
}

export function AnalyticsScreen() {
  const [logs, setLogs] = useState<AudioLogRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [timeWindow, setTimeWindow] = useState<TimeWindowFilter>('all');
  const [zoneFilter, setZoneFilter] = useState<'all' | Exclude<CpcbZoneType, 'industrial'>>('all');
  const [classFilter, setClassFilter] = useState<'all' | NoiseClassId>('all');

  const [chartMetric, setChartMetric] = useState<'score' | 'leq'>('score');
  const [selectedHour, setSelectedHour] = useState<number>(23);
  const [page, setPage] = useState(0);

  const loadLogs = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchAudioLogs();
      setLogs(data);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Unable to load Chennai corridor CSV logs.',
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadLogs();
  }, [loadLogs]);

  const enrichedLogs = useMemo<EnrichedLog[]>(() => {
    return logs.map((row) => {
      const sd = computeSleepDisruptionIndex(
        row.L_eq_db,
        row.L_max_db,
        row.zone_type,
        row.hour,
      );
      return {
        ...row,
        sleepScore: sd.score,
        isViolation: sd.isViolation,
        statutoryLimit: sd.statutoryLimit,
      };
    });
  }, [logs]);

  const filteredLogs = useMemo(() => {
    return enrichedLogs.filter((row) => {
      if (timeWindow === 'night' && !row.is_night) return false;
      if (timeWindow === 'day' && row.is_night) return false;
      if (zoneFilter !== 'all' && row.zone_type !== zoneFilter) return false;
      if (classFilter !== 'all' && row.ground_truth_class !== classFilter) return false;
      return true;
    });
  }, [enrichedLogs, timeWindow, zoneFilter, classFilter]);

  useEffect(() => {
    setPage(0);
  }, [timeWindow, zoneFilter, classFilter]);

  const periodComparison = useMemo(() => {
    const summarize = (subset: EnrichedLog[]) => {
      const n = subset.length;
      if (n === 0) {
        return { count: 0, meanLeq: 0, peakLmax: 0, meanS: 0, breaches: 0, breachPct: 0 };
      }
      const meanLeq = Number(
        (subset.reduce((acc, r) => acc + r.L_eq_db, 0) / n).toFixed(1),
      );
      const peakLmax = Number(
        Math.max(...subset.map((r) => r.L_max_db)).toFixed(1),
      );
      const meanS = Math.round(
        subset.reduce((acc, r) => acc + r.sleepScore, 0) / n,
      );
      const breaches = subset.filter((r) => r.isViolation).length;
      const breachPct = Number(((breaches / n) * 100).toFixed(1));
      return { count: n, meanLeq, peakLmax, meanS, breaches, breachPct };
    };

    const nightRows = filteredLogs.filter((r) => r.is_night);
    const dayRows = filteredLogs.filter((r) => !r.is_night);
    return {
      all: summarize(filteredLogs),
      night: summarize(nightRows),
      day: summarize(dayRows),
    };
  }, [filteredLogs]);

  const sourceBreakdown = useMemo(() => {
    return CLASS_ORDER.map((cls) => {
      const subset = filteredLogs.filter((r) => r.ground_truth_class === cls);
      const count = subset.length;
      const nightCount = subset.filter((r) => r.is_night).length;
      const dayCount = count - nightCount;
      const meanLeq =
        count > 0
          ? Number((subset.reduce((a, r) => a + r.L_eq_db, 0) / count).toFixed(1))
          : 0;
      const peakLmax =
        count > 0 ? Number(Math.max(...subset.map((r) => r.L_max_db)).toFixed(1)) : 0;
      const meanS =
        count > 0
          ? Math.round(subset.reduce((a, r) => a + r.sleepScore, 0) / count)
          : 0;
      const breaches = subset.filter((r) => r.isViolation).length;
      return {
        cls,
        label: NOISE_CLASS_LABELS[cls],
        count,
        nightCount,
        dayCount,
        meanLeq,
        peakLmax,
        meanS,
        breaches,
      };
    });
  }, [filteredLogs]);

  const hourlyStats = useMemo(() => {
    return Array.from({ length: 24 }, (_, hour) => {
      const subset = filteredLogs.filter((r) => r.hour === hour);
      const count = subset.length;
      const isNight = hour >= 22 || hour < 6;
      if (count === 0) {
        return { hour, count: 0, meanLeq: 0, peakLmax: 0, meanS: 0, breaches: 0, isNight };
      }
      const meanLeq = Number(
        (subset.reduce((a, r) => a + r.L_eq_db, 0) / count).toFixed(1),
      );
      const peakLmax = Number(Math.max(...subset.map((r) => r.L_max_db)).toFixed(1));
      const meanS = Math.round(subset.reduce((a, r) => a + r.sleepScore, 0) / count);
      const breaches = subset.filter((r) => r.isViolation).length;
      return { hour, count, meanLeq, peakLmax, meanS, breaches, isNight };
    });
  }, [filteredLogs]);

  const selectedHourStat = hourlyStats[selectedHour] ?? hourlyStats[23];

  const zoneAuditRows = useMemo(() => {
    const rows: {
      zone: Exclude<CpcbZoneType, 'industrial'>;
      period: 'Night' | 'Day';
      count: number;
      limit: number;
      meanLeq: number;
      peakLmax: number;
      meanS: number;
      breachRate: number;
    }[] = [];

    for (const z of ZONE_ORDER) {
      for (const period of ['Night', 'Day'] as const) {
        const subset = filteredLogs.filter(
          (r) => r.zone_type === z && (period === 'Night' ? r.is_night : !r.is_night),
        );
        if (subset.length === 0) continue;
        const limit = CPCB_LIMITS[period === 'Night' ? 'night' : 'day'][z];
        const meanLeq = Number(
          (subset.reduce((a, r) => a + r.L_eq_db, 0) / subset.length).toFixed(1),
        );
        const peakLmax = Number(Math.max(...subset.map((r) => r.L_max_db)).toFixed(1));
        const meanS = Math.round(
          subset.reduce((a, r) => a + r.sleepScore, 0) / subset.length,
        );
        const breaches = subset.filter((r) => r.L_eq_db > limit).length;
        const breachRate = Number(((breaches / subset.length) * 100).toFixed(1));
        rows.push({
          zone: z,
          period,
          count: subset.length,
          limit,
          meanLeq,
          peakLmax,
          meanS,
          breachRate,
        });
      }
    }
    return rows;
  }, [filteredLogs]);

  const totalPages = Math.max(1, Math.ceil(filteredLogs.length / PAGE_SIZE));
  const pagedLogs = useMemo(() => {
    const start = page * PAGE_SIZE;
    return filteredLogs.slice(start, start + PAGE_SIZE);
  }, [filteredLogs, page]);

  const hasActiveFilters =
    timeWindow !== 'all' || zoneFilter !== 'all' || classFilter !== 'all';

  const handleResetFilters = () => {
    setTimeWindow('all');
    setZoneFilter('all');
    setClassFilter('all');
  };

  const handleDownloadFilteredCsv = () => {
    const header =
      'clip_id,timestamp,time_window,zone_type,ground_truth_class,L_eq_db,L_max_db,crest_factor_db,sleep_score,cpcb_limit_db,is_violation\n';
    const body = filteredLogs
      .map((r) =>
        [
          r.clip_id,
          r.timestamp,
          r.time_window,
          r.zone_type,
          r.ground_truth_class,
          r.L_eq_db,
          r.L_max_db,
          r.crest_factor_db,
          r.sleepScore,
          r.statutoryLimit,
          r.isViolation,
        ].join(','),
      )
      .join('\n');
    const blob = new Blob([header + body], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'decisense_filtered_analytics.csv';
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  if (loading) {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mx-auto max-w-7xl space-y-4 px-3 py-4 sm:px-6"
      >
        <span className="sr-only">Loading noise source and temporal analytics...</span>
        <div className="h-14 w-full animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="h-64 animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
          <div className="h-64 animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
        <div role="alert" className="border-2 border-black bg-white p-6">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#DC2626]" aria-hidden="true" />
            <div>
              <h2 className="text-lg font-extrabold text-black">
                Failed to load corridor analytics CSV
              </h2>
              <p className="mt-1 text-sm text-[#404040]">{error}</p>
              <button
                type="button"
                onClick={() => void loadLogs()}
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

  const maxSourceCount = Math.max(1, ...sourceBreakdown.map((s) => s.count));
  const chartMaxVal = chartMetric === 'score' ? 100 : 95;

  return (
    <div className="mx-auto max-w-7xl space-y-4 px-3 py-3 sm:px-6 sm:py-4">
      {/* Title + Filter Bar */}
      <div className="flex flex-col gap-3 border-b border-black pb-3 xl:flex-row xl:items-end xl:justify-between">
        <div>
          <h1 className="text-lg font-extrabold tracking-tight text-black sm:text-xl">
            Noise Sources &amp; Time-of-Day Variation
          </h1>
          <p className="mt-0.5 text-xs text-[#404040]">
            Synthetic verification dataset (<span className="tabular-nums font-semibold">150</span>{' '}
            clips, Nov 15–21, 2026) · Night is <span className="tabular-nums font-semibold">22:00–06:00</span>.
          </p>
        </div>

        <div className="grid grid-cols-2 gap-2 sm:flex sm:flex-wrap sm:items-end">
          <label className="col-span-2 flex min-w-0 flex-col text-[11px] font-bold uppercase tracking-wide text-[#404040] sm:col-span-1">
            <span className="mb-1">Time Window</span>
            <select
              aria-label="Analytics Time Window"
              value={timeWindow}
              onChange={(e) => setTimeWindow(e.target.value as TimeWindowFilter)}
              className="min-h-[44px] w-full border border-black bg-white px-2 py-1.5 text-xs font-semibold text-black sm:w-auto"
            >
              <option value="all">All Hours (150 clips)</option>
              <option value="night">Night: 22:00–06:00 (66)</option>
              <option value="day">Day: 06:00–22:00 (84)</option>
            </select>
          </label>

          <label className="flex min-w-0 flex-col text-[11px] font-bold uppercase tracking-wide text-[#404040]">
            <span className="mb-1">CPCB Zone</span>
            <select
              aria-label="Analytics CPCB Zone"
              value={zoneFilter}
              onChange={(e) =>
                setZoneFilter(e.target.value as 'all' | Exclude<CpcbZoneType, 'industrial'>)
              }
              className="min-h-[44px] w-full border border-black bg-white px-2 py-1.5 text-xs font-semibold text-black sm:w-auto"
            >
              <option value="all">All Zones</option>
              <option value="silence">Silence (&le;100 m)</option>
              <option value="residential">Residential</option>
              <option value="commercial">Commercial</option>
            </select>
          </label>

          <label className="flex min-w-0 flex-col text-[11px] font-bold uppercase tracking-wide text-[#404040]">
            <span className="mb-1">Noise Source</span>
            <select
              aria-label="Analytics Noise Source"
              value={classFilter}
              onChange={(e) => setClassFilter(e.target.value as 'all' | NoiseClassId)}
              className="min-h-[44px] w-full border border-black bg-white px-2 py-1.5 text-xs font-semibold text-black sm:w-auto"
            >
              <option value="all">All 5 Sources</option>
              {CLASS_ORDER.map((c) => (
                <option key={c} value={c}>
                  {NOISE_CLASS_LABELS[c]}
                </option>
              ))}
            </select>
          </label>

          <div className="col-span-2 flex flex-wrap gap-2 sm:col-span-1">
            {hasActiveFilters && (
              <button
                type="button"
                onClick={handleResetFilters}
                className="inline-flex min-h-[44px] items-center gap-1.5 border border-black bg-white px-3 py-2 text-xs font-bold uppercase tracking-wide text-black hover:bg-[#F5F5F5]"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Reset
              </button>
            )}
            <button
              type="button"
              onClick={handleDownloadFilteredCsv}
              disabled={filteredLogs.length === 0}
              className="inline-flex min-h-[44px] items-center gap-1.5 border border-black bg-black px-3 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626] disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              CSV ({filteredLogs.length})
            </button>
          </div>
        </div>
      </div>

      {/* Plain-language metrics guide */}
      <GlossaryStrip />

      {/* Empty Filter State */}
      {filteredLogs.length === 0 ? (
        <section className="border-[1.5px] border-black bg-white p-6">
          <h2 className="text-base font-extrabold text-black">
            No synthetic corridor clips match these filters
          </h2>
          <p className="mt-1 text-xs text-[#404040]">
            Adjust the Time Window, CPCB Zone, or Noise Source filter to inspect records from the
            150-clip verification dataset.
          </p>
          <button
            type="button"
            onClick={handleResetFilters}
            className="mt-4 inline-flex min-h-[44px] items-center gap-1.5 border border-black bg-black px-4 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset filters
          </button>
        </section>
      ) : (
        <>
          {/* Day vs Night Key Insight & Comparison Table */}
          <section
            aria-label="Night versus Day comparison"
            className="border-[1.5px] border-black bg-white"
          >
            <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
              <span className="font-bold uppercase tracking-wide">
                Night vs Day Exposure Comparison (Synthetic Verification Set)
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-black bg-white text-[11px] uppercase text-[#525252]">
                    <th className="px-3 py-2 font-bold">Period</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Clips</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Mean Leq</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Peak Lmax</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Mean S</th>
                    <th className="px-3 py-2 font-bold tabular-nums">CPCB Breaches</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D4D4]">
                  {periodComparison.night.count > 0 && (
                    <tr className="bg-[#FAFAFA]">
                      <td className="px-3 py-2.5 font-bold text-black">
                        Night (22:00–06:00, 1.3&times;)
                      </td>
                      <td className="px-3 py-2.5 tabular-nums">{periodComparison.night.count}</td>
                      <td className="px-3 py-2.5 tabular-nums font-semibold">
                        {periodComparison.night.meanLeq.toFixed(1)} dB(A)
                      </td>
                      <td className="px-3 py-2.5 tabular-nums font-semibold">
                        {periodComparison.night.peakLmax.toFixed(1)} dB(A)
                      </td>
                      <td className="px-3 py-2.5">
                        <RiskBadge
                          tier={getRiskTier(periodComparison.night.meanS)}
                          score={periodComparison.night.meanS}
                        />
                      </td>
                      <td className="px-3 py-2.5 tabular-nums font-semibold">
                        {periodComparison.night.breaches} / {periodComparison.night.count} (
                        {periodComparison.night.breachPct}%)
                      </td>
                    </tr>
                  )}
                  {periodComparison.day.count > 0 && (
                    <tr>
                      <td className="px-3 py-2.5 font-bold text-black">
                        Day (06:00–22:00, 1.0&times;)
                      </td>
                      <td className="px-3 py-2.5 tabular-nums">{periodComparison.day.count}</td>
                      <td className="px-3 py-2.5 tabular-nums font-semibold">
                        {periodComparison.day.meanLeq.toFixed(1)} dB(A)
                      </td>
                      <td className="px-3 py-2.5 tabular-nums font-semibold">
                        {periodComparison.day.peakLmax.toFixed(1)} dB(A)
                      </td>
                      <td className="px-3 py-2.5">
                        <RiskBadge
                          tier={getRiskTier(periodComparison.day.meanS)}
                          score={periodComparison.day.meanS}
                        />
                      </td>
                      <td className="px-3 py-2.5 tabular-nums font-semibold">
                        {periodComparison.day.breaches} / {periodComparison.day.count} (
                        {periodComparison.day.breachPct}%)
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {periodComparison.night.count > 0 && periodComparison.day.count > 0 && (
              <p className="border-t border-[#D4D4D4] px-3 py-2 text-xs text-[#404040]">
                <strong>Why Night S exceeds Day S:</strong> Even when average Night loudness (
                <span className="tabular-nums">{periodComparison.night.meanLeq} dB(A)</span>) is lower
                than Day (<span className="tabular-nums">{periodComparison.day.meanLeq} dB(A)</span>),
                stricter statutory night limits (40/45/55 dB(A)), impulse peaks up to{' '}
                <span className="tabular-nums font-semibold">
                  {periodComparison.night.peakLmax} dB(A)
                </span>
                , and the 1.3&times; night weight push nocturnal Sleep Score S higher.
              </p>
            )}
          </section>

          {/* 2-Column Main Analytics: Sources + 24-Hour Variation */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Noise Sources Breakdown */}
            <section
              aria-label="Noise source breakdown"
              className="border-[1.5px] border-black bg-white lg:col-span-5"
            >
              <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
                <h2 className="font-bold uppercase tracking-wide text-black">
                  1. What Causes Noise (5 Classes)
                </h2>
              </div>

              <ul className="divide-y divide-[#D4D4D4]">
                {sourceBreakdown.map((item) => {
                  const barPct = Math.round((item.count / maxSourceCount) * 100);
                  const tier = getRiskTier(item.meanS);
                  const isSelected = classFilter === item.cls;

                  return (
                    <li key={item.cls}>
                      <button
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() =>
                          setClassFilter((prev) => (prev === item.cls ? 'all' : item.cls))
                        }
                        className={`w-full px-3 py-3 text-left text-xs transition-colors ${
                          isSelected
                            ? 'bg-[#F5F5F5] ring-2 ring-inset ring-black'
                            : 'bg-white hover:bg-[#FAFAFA]'
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-extrabold text-black">{item.label}</span>
                          <div className="flex items-center gap-2">
                            <span className="tabular-nums font-bold text-black">
                              {item.count} clips
                            </span>
                            {item.count > 0 && (
                              <RiskBadge tier={tier} score={item.meanS} />
                            )}
                          </div>
                        </div>

                        {/* Monochrome proportional bar */}
                        <div className="mt-2 h-2.5 w-full border border-black bg-white">
                          <div
                            className="h-full bg-black"
                            style={{ width: `${item.count > 0 ? Math.max(3, barPct) : 0}%` }}
                          />
                        </div>

                        <div className="mt-1.5 flex flex-wrap justify-between gap-x-3 gap-y-0.5 text-[11px] text-[#525252] tabular-nums">
                          <span>
                            Night: <strong>{item.nightCount}</strong> · Day:{' '}
                            <strong>{item.dayCount}</strong>
                          </span>
                          {item.count > 0 ? (
                            <span>
                              Mean Leq {item.meanLeq.toFixed(1)} dB · Peak {item.peakLmax.toFixed(1)} dB ·{' '}
                              {item.breaches} breaches
                            </span>
                          ) : (
                            <span>0 clips in active filter</span>
                          )}
                        </div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </section>

            {/* 24-Hour Time-of-Day Profile */}
            <section
              aria-label="Hourly noise variation across 24 hours"
              className="flex flex-col border-[1.5px] border-black bg-white lg:col-span-7"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
                <h2 className="font-bold uppercase tracking-wide text-black">
                  2. Variation by Time of Day (00:00–23:00)
                </h2>
                <div className="flex gap-1" role="group" aria-label="Hourly chart metric">
                  <button
                    type="button"
                    aria-pressed={chartMetric === 'score'}
                    onClick={() => setChartMetric('score')}
                    className={`min-h-[32px] border px-2 py-1 text-[11px] font-bold uppercase ${
                      chartMetric === 'score'
                        ? 'border-black bg-black text-white'
                        : 'border-black bg-white text-black hover:bg-[#EFEFEF]'
                    }`}
                  >
                    Mean S
                  </button>
                  <button
                    type="button"
                    aria-pressed={chartMetric === 'leq'}
                    onClick={() => setChartMetric('leq')}
                    className={`min-h-[32px] border px-2 py-1 text-[11px] font-bold uppercase ${
                      chartMetric === 'leq'
                        ? 'border-black bg-black text-white'
                        : 'border-black bg-white text-black hover:bg-[#EFEFEF]'
                    }`}
                  >
                    Mean Leq
                  </button>
                </div>
              </div>

              <div className="p-3 sm:p-4">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#404040]">
                  <span>
                    Shaded band = <strong>Night (22:00–06:00)</strong> · Unshaded = Day (06:00–22:00)
                  </span>
                  <span className="tabular-nums">
                    {chartMetric === 'score'
                      ? 'Scale: Sleep Score S (0–100)'
                      : 'Scale: Mean Leq (0–95 dB(A))'}
                  </span>
                </div>

                {/* Responsive SVG 24-Hour Bar Chart */}
                <div className="w-full overflow-x-auto border border-black bg-white p-2">
                  <svg
                    role="img"
                    aria-label={`24-hour ${chartMetric === 'score' ? 'Sleep Score S' : 'Mean Leq'} bar chart`}
                    viewBox="0 0 720 210"
                    className="h-48 w-full min-w-[300px]"
                  >
                    {/* Night band shading: hours 00-05 and 22-23 */}
                    <rect x="30" y="12" width="172" height="162" fill="#F0F0F0" />
                    <rect x="662" y="12" width="56" height="162" fill="#F0F0F0" />

                    {/* Horizontal reference lines */}
                    {[0, 25, 50, 75, 100].map((val) => {
                      const displayVal = chartMetric === 'score' ? val : Math.round((val / 100) * 95);
                      const y = 174 - (val / 100) * 154;
                      return (
                        <g key={val}>
                          <line x1="30" y1={y} x2="718" y2={y} stroke="#E5E5E5" strokeWidth="1" />
                          <text
                            x="26"
                            y={y + 3}
                            textAnchor="end"
                            fontSize="9"
                            fill="#525252"
                          >
                            {displayVal}
                          </text>
                        </g>
                      );
                    })}

                    {/* 24 hourly bars */}
                    {hourlyStats.map((h) => {
                      const val = chartMetric === 'score' ? h.meanS : h.meanLeq;
                      const barHeight = h.count > 0 ? Math.max(3, (val / chartMaxVal) * 154) : 0;
                      const slotWidth = 28.6;
                      const x = 32 + h.hour * slotWidth;
                      const y = 174 - barHeight;
                      const isSel = selectedHour === h.hour;

                      return (
                        <g
                          key={h.hour}
                          onClick={() => setSelectedHour(h.hour)}
                          className="cursor-pointer"
                        >
                          <rect
                            x={x}
                            y="12"
                            width={slotWidth - 2}
                            height="162"
                            fill={isSel ? 'rgba(0,0,0,0.06)' : 'transparent'}
                          />
                          {h.count > 0 && (
                            <rect
                              x={x + 4}
                              y={y}
                              width={slotWidth - 10}
                              height={barHeight}
                              fill={h.isNight ? '#000000' : '#737373'}
                              stroke={isSel ? '#000000' : 'none'}
                              strokeWidth={isSel ? 1.5 : 0}
                            />
                          )}
                          <text
                            x={x + slotWidth / 2 - 1}
                            y="192"
                            textAnchor="middle"
                            fontSize="9"
                            fontWeight={isSel ? '700' : '400'}
                            fill="#000000"
                          >
                            {String(h.hour).padStart(2, '0')}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>

                {/* Keyboard-accessible hour selector */}
                <div className="mt-3 flex flex-wrap items-center gap-1.5">
                  <span className="mr-1 text-[11px] font-bold uppercase tracking-wide text-[#525252]">
                    Inspect hour:
                  </span>
                  {hourlyStats.map((h) => (
                    <button
                      key={h.hour}
                      type="button"
                      aria-pressed={selectedHour === h.hour}
                      onClick={() => setSelectedHour(h.hour)}
                      className={`min-h-[32px] min-w-[32px] border px-1.5 text-[11px] font-bold tabular-nums ${
                        selectedHour === h.hour
                          ? 'border-black bg-black text-white'
                          : h.count > 0
                            ? 'border-[#A3A3A3] bg-white text-black hover:border-black'
                            : 'border-[#E5E5E5] bg-[#FAFAFA] text-[#A3A3A3]'
                      }`}
                    >
                      {String(h.hour).padStart(2, '0')}
                    </button>
                  ))}
                </div>

                {/* Selected Hour Readout */}
                <div
                  aria-live="polite"
                  className="mt-3 border border-black bg-[#F7F7F7] p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="font-extrabold text-black tabular-nums">
                      Hour {String(selectedHourStat.hour).padStart(2, '0')}:00–
                      {String(selectedHourStat.hour).padStart(2, '0')}:59 (
                      {selectedHourStat.isNight ? 'Night 22:00–06:00' : 'Day 06:00–22:00'})
                    </p>
                    {selectedHourStat.count > 0 && (
                      <RiskBadge
                        tier={getRiskTier(selectedHourStat.meanS)}
                        score={selectedHourStat.meanS}
                      />
                    )}
                  </div>
                  {selectedHourStat.count === 0 ? (
                    <p className="mt-1 text-[#525252]">
                      0 clips recorded during this hour under current filters.
                    </p>
                  ) : (
                    <p className="mt-1 tabular-nums text-[#262626]">
                      Clips: <strong>{selectedHourStat.count}</strong> · Mean Leq:{' '}
                      <strong>{selectedHourStat.meanLeq.toFixed(1)} dB(A)</strong> · Peak Lmax:{' '}
                      <strong>{selectedHourStat.peakLmax.toFixed(1)} dB(A)</strong> · CPCB Breaches:{' '}
                      <strong>
                        {selectedHourStat.breaches}/{selectedHourStat.count}
                      </strong>
                    </p>
                  )}
                </div>
              </div>
            </section>
          </div>

          {/* Zone & Time-Window Compliance Summary */}
          <section
            aria-label="Zone compliance breakdown"
            className="border-[1.5px] border-black bg-white"
          >
            <div className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
              <h2 className="font-bold uppercase tracking-wide text-black">
                3. CPCB Zone &amp; Time-Window Breakdown
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-black text-[11px] uppercase text-[#525252]">
                    <th className="px-3 py-2 font-bold">Zone</th>
                    <th className="px-3 py-2 font-bold">Window</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Clips</th>
                    <th className="px-3 py-2 font-bold tabular-nums">CPCB Limit</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Mean Leq</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Peak Lmax</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Mean S</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Breach Rate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D4D4]">
                  {zoneAuditRows.map((row) => (
                    <tr key={`${row.zone}-${row.period}`}>
                      <td className="px-3 py-2 font-bold capitalize text-black">{row.zone}</td>
                      <td className="px-3 py-2 text-[#404040]">{row.period}</td>
                      <td className="px-3 py-2 tabular-nums">{row.count}</td>
                      <td className="px-3 py-2 tabular-nums">{row.limit.toFixed(1)} dB(A)</td>
                      <td className="px-3 py-2 tabular-nums font-semibold">
                        {row.meanLeq.toFixed(1)} dB(A)
                      </td>
                      <td className="px-3 py-2 tabular-nums">{row.peakLmax.toFixed(1)} dB(A)</td>
                      <td className="px-3 py-2">
                        <RiskBadge tier={getRiskTier(row.meanS)} score={row.meanS} />
                      </td>
                      <td className="px-3 py-2 tabular-nums font-bold">
                        {row.breachRate.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Paginated Synthetic Log Records Table */}
          <section
            aria-label="Corridor synthetic log records"
            className="border-[1.5px] border-black bg-white"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
              <h2 className="font-bold uppercase tracking-wide text-black">
                4. Synthetic Corridor Logs ({filteredLogs.length} records)
              </h2>
              <div className="flex items-center gap-2 tabular-nums">
                <span>
                  Page {page + 1} of {totalPages}
                </span>
                <button
                  type="button"
                  disabled={page === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  className="min-h-[36px] border border-black bg-white px-2.5 py-1 text-[11px] font-bold uppercase disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Prev
                </button>
                <button
                  type="button"
                  disabled={page >= totalPages - 1}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  className="min-h-[36px] border border-black bg-white px-2.5 py-1 text-[11px] font-bold uppercase disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Next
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
                    <th className="px-3 py-2 font-bold">Noise Source</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Leq</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Lmax</th>
                    <th className="px-3 py-2 font-bold tabular-nums">Crest</th>
                    <th className="px-3 py-2 font-bold">Score S</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D4D4D4]">
                  {pagedLogs.map((row) => (
                    <tr key={row.clip_id}>
                      <td className="px-3 py-2 font-bold tabular-nums text-black">
                        {row.clip_id}
                      </td>
                      <td className="px-3 py-2 tabular-nums text-[#404040]">
                        {row.timestamp}
                      </td>
                      <td className="px-3 py-2 capitalize text-black">{row.zone_type}</td>
                      <td className="px-3 py-2 text-black">
                        {NOISE_CLASS_LABELS[row.ground_truth_class]}
                      </td>
                      <td className="px-3 py-2 tabular-nums font-semibold">
                        {row.L_eq_db.toFixed(1)} dB
                      </td>
                      <td className="px-3 py-2 tabular-nums">{row.L_max_db.toFixed(1)} dB</td>
                      <td className="px-3 py-2 tabular-nums">+{row.crest_factor_db.toFixed(1)}</td>
                      <td className="px-3 py-2">
                        <RiskBadge tier={getRiskTier(row.sleepScore)} score={row.sleepScore} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
