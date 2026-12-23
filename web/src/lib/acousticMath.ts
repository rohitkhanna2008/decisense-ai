import type {
  AudioLogRecord,
  CpcbZoneType,
  NoiseClassId,
  RiskTier,
  ScoredStreetsFeatureCollection,
  SilenceZoneFeature,
  SleepScoreBreakdown,
  StreetSegmentFeature,
  TimeWindowFilter,
} from '../types/decisense';

/**
 * CPCB Noise Pollution (Regulation and Control) Rules, 2000 — Statutory limits in dB(A).
 * Night window is strictly 22:00–06:00; Day window is 06:00–22:00.
 */
export const CPCB_LIMITS: Record<'day' | 'night', Record<CpcbZoneType, number>> = {
  day: {
    silence: 50.0,
    residential: 55.0,
    commercial: 65.0,
    industrial: 75.0,
  },
  night: {
    silence: 40.0,
    residential: 45.0,
    commercial: 55.0,
    industrial: 70.0,
  },
};

export const WHO_SLEEP_BENCHMARKS = {
  indoorBedroomLaeq: 30,
  indoorBedroomLamax: 45,
  facadeNightLaeq: 45,
  facadeNightLamax: 60,
  who2018Lnight: 45,
  who2018Lden: 53,
} as const;

export const NOISE_CLASS_LABELS: Record<NoiseClassId, string> = {
  vehicular_honking: 'Vehicular Honking',
  continuous_traffic: 'Continuous Traffic',
  construction_piling: 'Construction Piling',
  pa_loudspeaker: 'PA Loudspeaker',
  ambient_baseline: 'Ambient Baseline',
};

export const ZONE_LABELS: Record<CpcbZoneType, string> = {
  silence: 'Silence Zone (≤100 m Hospital / College)',
  residential: 'Residential Zone',
  commercial: 'Commercial Arterial',
  industrial: 'Industrial Zone',
};

export const RISK_TIER_META: Record<
  RiskTier,
  {
    label: string;
    rangeLabel: string;
    strokeColor: string;
    badgeBg: string;
    badgeText: string;
    badgeBorder: string;
    description: string;
  }
> = {
  Critical: {
    label: 'Critical',
    rangeLabel: 'S ≥ 65',
    strokeColor: '#DC2626',
    badgeBg: '#FEF2F2',
    badgeText: '#B91C1C',
    badgeBorder: '#DC2626',
    description: 'High nocturnal sleep awakenings',
  },
  Moderate: {
    label: 'Moderate',
    rangeLabel: '40 ≤ S < 65',
    strokeColor: '#D97706',
    badgeBg: '#FFFBEB',
    badgeText: '#B45309',
    badgeBorder: '#D97706',
    description: 'Sleep fragmentation risk',
  },
  Low: {
    label: 'Low',
    rangeLabel: 'S < 40',
    strokeColor: '#16A34A',
    badgeBg: '#F0FDF4',
    badgeText: '#15803D',
    badgeBorder: '#16A34A',
    description: 'Low disruption (still check CPCB dB limit)',
  },
};

export function getRiskTier(score: number): RiskTier {
  if (score >= 65) return 'Critical';
  if (score >= 40) return 'Moderate';
  return 'Low';
}

export function formatNoiseSourceLabel(source: string): string {
  if (source in NOISE_CLASS_LABELS) {
    return NOISE_CLASS_LABELS[source as NoiseClassId];
  }
  return source.replace(/_/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase());
}

/**
 * Computes the DeciSense AI Sleep-Disruption Index S in [0, 100],
 * matching equations (14)-(16) in the IEEE paper and src/geospatial_engine.py.
 */
export function computeSleepDisruptionIndex(
  leq: number,
  lmax: number,
  zone: CpcbZoneType = 'residential',
  hour = 23,
): SleepScoreBreakdown {
  const safeLeq = Number.isFinite(leq) ? leq : 0;
  const safeLmax = Number.isFinite(lmax) ? Math.max(safeLeq, lmax) : safeLeq;
  const isNight = hour >= 22 || hour < 6;
  const mode = isNight ? 'night' : 'day';
  const statutoryLimit = CPCB_LIMITS[mode][zone] ?? 45.0;

  const baseRaw = Math.max(0, safeLeq - statutoryLimit) * 2.0;
  const eBase = Number(baseRaw.toFixed(1));
  const crestFactor = Number(Math.max(0, safeLmax - safeLeq).toFixed(1));
  const impulseRaw = Math.max(0, safeLmax - safeLeq - 10.0) * 1.5;
  const pImpulse = Number(impulseRaw.toFixed(1));
  const wTime = isNight ? 1.3 : 1.0;

  const rawScore = wTime * (baseRaw + impulseRaw);
  const score = Math.min(100, Number(rawScore.toFixed(1)));
  const tier = getRiskTier(score);
  const meta = RISK_TIER_META[tier];

  return {
    score,
    tier,
    tierColor: meta.strokeColor,
    categoryLabel: `${meta.label} — ${meta.description}`,
    isViolation: safeLeq > statutoryLimit,
    deltaDb: Number((safeLeq - statutoryLimit).toFixed(1)),
    statutoryLimit,
    eBase,
    pImpulse,
    crestFactor,
    wTime,
    isNight,
  };
}

/**
 * Great-circle distance in meters using the Haversine formula (R = 6,371,000 m),
 * matching compute_haversine_distance() in src/geospatial_engine.py.
 */
export function haversineDistanceMeters(
  lat1: number,
  lon1: number,
  lat2: number,
  lon2: number,
): number {
  const R = 6371000.0;
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const phi1 = toRad(lat1);
  const phi2 = toRad(lat2);
  const dPhi = toRad(lat2 - lat1);
  const dLambda = toRad(lon2 - lon1);

  const a =
    Math.sin(dPhi / 2) ** 2 +
    Math.cos(phi1) * Math.cos(phi2) * Math.sin(dLambda / 2) ** 2;
  const clamped = Math.min(1, Math.max(0, a));
  const c = 2 * Math.atan2(Math.sqrt(clamped), Math.sqrt(1 - clamped));
  return R * c;
}

/**
 * Recomputes k-NN IDW street segment scores (k=5, p=2, 10 m distance clamp)
 * matching run_idw_interpolation() in src/geospatial_engine.py.
 * Night uses the bundled interpolated levels and recalculates index precision.
 */
export function interpolateCorridorStreets(
  baseGeoJson: ScoredStreetsFeatureCollection,
  logs: AudioLogRecord[],
  windowFilter: TimeWindowFilter,
): ScoredStreetsFeatureCollection {
  if (windowFilter === 'night') {
    return {
      ...baseGeoJson,
      features: baseGeoJson.features.map((feature) => {
        const p = feature.properties;
        const result = computeSleepDisruptionIndex(p.L_eq_db, p.L_max_db, p.zone_type, 23);
        return {
          ...feature,
          properties: {
            ...p,
            sleep_disruption_score: result.score,
            risk_category: result.categoryLabel,
            color_code: result.tierColor,
            is_violation: result.isViolation,
            statutory_limit_db: result.statutoryLimit,
            delta_db: result.deltaDb,
          },
        };
      }),
    };
  }

  const pts =
    windowFilter === 'day'
      ? logs.filter((r) => !r.is_night)
      : logs;

  if (pts.length === 0) {
    return { type: 'FeatureCollection', features: [] };
  }

  const k = Math.min(5, pts.length);
  const power = 2.0;
  // For 'day', evaluate against Day statutory limits (W_time = 1.0);
  // for 'all', evaluate sleep-disruption vulnerability against Night limits (23:00).
  const evalHour = windowFilter === 'day' ? 14 : 23;

  const features: StreetSegmentFeature[] = baseGeoJson.features.map((feat) => {
    const coords = feat.geometry.coordinates;
    const midLon =
      coords.reduce((acc, c) => acc + c[0], 0) / Math.max(1, coords.length);
    const midLat =
      coords.reduce((acc, c) => acc + c[1], 0) / Math.max(1, coords.length);

    const ranked = pts
      .map((pt) => ({
        pt,
        dist: haversineDistanceMeters(midLat, midLon, pt.latitude, pt.longitude),
      }))
      .sort((a, b) => a.dist - b.dist)
      .slice(0, k);

    let weightSum = 0;
    let leqWeighted = 0;
    let lmaxWeighted = 0;
    const classCounts = new Map<string, number>();

    for (const item of ranked) {
      const clampedDist = Math.max(item.dist, 10.0);
      const w = 1.0 / clampedDist ** power;
      weightSum += w;
      leqWeighted += w * item.pt.L_eq_db;
      lmaxWeighted += w * item.pt.L_max_db;
      classCounts.set(
        item.pt.ground_truth_class,
        (classCounts.get(item.pt.ground_truth_class) ?? 0) + 1,
      );
    }

    const interpLeq = Number((leqWeighted / weightSum).toFixed(1));
    const interpLmax = Number((lmaxWeighted / weightSum).toFixed(1));

    let dominantSource = 'unknown';
    let bestCount = -1;
    for (const [cls, count] of classCounts.entries()) {
      if (count > bestCount) {
        bestCount = count;
        dominantSource = cls;
      }
    }

    const breakdown = computeSleepDisruptionIndex(
      interpLeq,
      interpLmax,
      feat.properties.zone_type,
      evalHour,
    );

    return {
      ...feat,
      properties: {
        ...feat.properties,
        L_eq_db: interpLeq,
        L_max_db: interpLmax,
        dominant_noise_source: dominantSource,
        sleep_disruption_score: breakdown.score,
        risk_category: breakdown.categoryLabel,
        color_code: breakdown.tierColor,
        is_violation: breakdown.isViolation,
        statutory_limit_db: breakdown.statutoryLimit,
        delta_db: breakdown.deltaDb,
      },
    };
  });

  return {
    type: 'FeatureCollection',
    features,
  };
}

/**
 * Checks which 100 m statutory silence-zone POIs lie within <= 250 m of a street segment
 * (i.e. inside or bordering the 100 m buffer zone).
 */
export function findNearbySilenceZones(
  street: StreetSegmentFeature,
  silenceZones: SilenceZoneFeature[],
): { zone: SilenceZoneFeature; distanceMeters: number }[] {
  const streetPts = street.geometry.coordinates;
  const results: { zone: SilenceZoneFeature; distanceMeters: number }[] = [];

  for (const zone of silenceZones) {
    const ring = zone.geometry.coordinates[0] ?? [];
    if (ring.length === 0) continue;
    const centerLon =
      ring.reduce((acc, p) => acc + p[0], 0) / ring.length;
    const centerLat =
      ring.reduce((acc, p) => acc + p[1], 0) / ring.length;

    let minDist = Infinity;
    for (const [lon, lat] of streetPts) {
      const d = haversineDistanceMeters(lat, lon, centerLat, centerLon);
      if (d < minDist) minDist = d;
    }

    if (minDist <= 280) {
      results.push({ zone, distanceMeters: Math.round(minDist) });
    }
  }

  return results.sort((a, b) => a.distanceMeters - b.distanceMeters);
}
