import { Fragment, useCallback, useEffect, useMemo, useState } from 'react';
import {
  CircleMarker,
  MapContainer,
  Polygon,
  Polyline,
  Popup,
  ScaleControl,
  TileLayer,
  useMap,
} from 'react-leaflet';
import type { LatLngBoundsExpression, Map as LeafletMap } from 'leaflet';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Download,
  RefreshCw,
  RotateCcw,
} from 'lucide-react';
import { GlossaryStrip } from '../components/GlossaryStrip';
import { RiskBadge } from '../components/RiskBadge';
import {
  CPCB_LIMITS,
  RISK_TIER_META,
  WHO_SLEEP_BENCHMARKS,
  computeSleepDisruptionIndex,
  findNearbySilenceZones,
  formatNoiseSourceLabel,
  getRiskTier,
  interpolateCorridorStreets,
} from '../lib/acousticMath';
import {
  fetchAudioLogs,
  fetchScoredStreets,
  fetchSilenceZones,
} from '../services/api';
import type {
  AudioLogRecord,
  CpcbZoneType,
  RiskTier,
  ScoredStreetsFeatureCollection,
  SilenceZoneFeature,
  SilenceZonesFeatureCollection,
  StreetSegmentFeature,
  TimeWindowFilter,
} from '../types/decisense';

const CORRIDOR_BOUNDS: LatLngBoundsExpression = [
  [13.028, 80.004],
  [13.064, 80.056],
];

function MapReadyBridge({ onMapReady }: { onMapReady: (map: LeafletMap) => void }) {
  const map = useMap();

  useEffect(() => {
    onMapReady(map);
    const container = map.getContainer();
    const ro = new ResizeObserver(() => {
      map.invalidateSize();
    });
    ro.observe(container);
    return () => {
      ro.disconnect();
    };
  }, [map, onMapReady]);

  return null;
}

export function MapScreen() {
  const [baseStreets, setBaseStreets] = useState<ScoredStreetsFeatureCollection | null>(null);
  const [silenceZones, setSilenceZones] = useState<SilenceZonesFeatureCollection | null>(null);
  const [audioLogs, setAudioLogs] = useState<AudioLogRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tileNotice, setTileNotice] = useState(false);

  const [timeWindow, setTimeWindow] = useState<TimeWindowFilter>('night');
  const [zoneFilter, setZoneFilter] = useState<'all' | Exclude<CpcbZoneType, 'industrial'>>('all');
  const [tierFilter, setTierFilter] = useState<'all' | RiskTier>('all');
  const [showSilenceRings, setShowSilenceRings] = useState(true);
  const [selectedStreetId, setSelectedStreetId] = useState<string | null>(null);
  const [selectedPoi, setSelectedPoi] = useState<SilenceZoneFeature | null>(null);
  const [downloadStatus, setDownloadStatus] = useState<string | null>(null);
  const [mapInstance, setMapInstance] = useState<LeafletMap | null>(null);

  const focusStreetOnMap = useCallback(
    (street: StreetSegmentFeature) => {
      if (!mapInstance) return;
      const coords = street.geometry.coordinates;
      if (coords.length === 0) return;
      const lats = coords.map((c) => c[1]);
      const lons = coords.map((c) => c[0]);
      const bounds: LatLngBoundsExpression = [
        [Math.min(...lats) - 0.0025, Math.min(...lons) - 0.0025],
        [Math.max(...lats) + 0.0025, Math.max(...lons) + 0.0025],
      ];
      mapInstance.fitBounds(bounds, { maxZoom: 15, padding: [28, 28], animate: true });
    },
    [mapInstance],
  );

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [streetsRes, silenceRes, logsRes] = await Promise.all([
        fetchScoredStreets(),
        fetchSilenceZones(),
        fetchAudioLogs(),
      ]);
      setBaseStreets(streetsRes);
      setSilenceZones(silenceRes);
      setAudioLogs(logsRes);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to load NH-48 corridor geospatial files.',
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const activeCollection = useMemo<ScoredStreetsFeatureCollection>(() => {
    if (!baseStreets) {
      return { type: 'FeatureCollection', features: [] };
    }
    return interpolateCorridorStreets(baseStreets, audioLogs, timeWindow);
  }, [baseStreets, audioLogs, timeWindow]);

  const filteredFeatures = useMemo(() => {
    return activeCollection.features
      .filter((feat) => {
        if (zoneFilter !== 'all' && feat.properties.zone_type !== zoneFilter) {
          return false;
        }
        const tier = getRiskTier(feat.properties.sleep_disruption_score);
        if (tierFilter !== 'all' && tier !== tierFilter) {
          return false;
        }
        return true;
      })
      .sort(
        (a, b) =>
          b.properties.sleep_disruption_score - a.properties.sleep_disruption_score ||
          b.properties.delta_db - a.properties.delta_db,
      );
  }, [activeCollection, zoneFilter, tierFilter]);

  useEffect(() => {
    if (filteredFeatures.length === 0) {
      setSelectedStreetId(null);
      return;
    }
    const stillExists = filteredFeatures.some(
      (f) => f.properties.street_id === selectedStreetId,
    );
    if (!stillExists) {
      setSelectedStreetId(filteredFeatures[0].properties.street_id);
    }
  }, [filteredFeatures, selectedStreetId]);

  const selectedStreet = useMemo(() => {
    if (!selectedStreetId) return filteredFeatures[0] ?? null;
    return (
      filteredFeatures.find((f) => f.properties.street_id === selectedStreetId) ??
      filteredFeatures[0] ??
      null
    );
  }, [filteredFeatures, selectedStreetId]);

  const selectedBreakdown = useMemo(() => {
    if (!selectedStreet) return null;
    const p = selectedStreet.properties;
    const evalHour = timeWindow === 'day' ? 14 : 23;
    return computeSleepDisruptionIndex(p.L_eq_db, p.L_max_db, p.zone_type, evalHour);
  }, [selectedStreet, timeWindow]);

  const nearbySilencePois = useMemo(() => {
    if (!selectedStreet || !silenceZones) return [];
    return findNearbySilenceZones(selectedStreet, silenceZones.features);
  }, [selectedStreet, silenceZones]);

  const summaryCounts = useMemo(() => {
    let critical = 0;
    let moderate = 0;
    let low = 0;
    let breaches = 0;
    for (const f of filteredFeatures) {
      const t = getRiskTier(f.properties.sleep_disruption_score);
      if (t === 'Critical') critical += 1;
      else if (t === 'Moderate') moderate += 1;
      else low += 1;
      if (f.properties.is_violation) breaches += 1;
    }
    return { critical, moderate, low, breaches, total: filteredFeatures.length };
  }, [filteredFeatures]);

  const handleResetFilters = () => {
    setTimeWindow('night');
    setZoneFilter('all');
    setTierFilter('all');
    setShowSilenceRings(true);
    setSelectedPoi(null);
    mapInstance?.fitBounds(CORRIDOR_BOUNDS, { padding: [20, 20], animate: true });
  };

  const handleDownloadGeoJson = () => {
    const payload: ScoredStreetsFeatureCollection = {
      type: 'FeatureCollection',
      features: filteredFeatures,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/geo+json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `decisense_scored_streets_${timeWindow}.geojson`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setDownloadStatus(
      `Exported ${filteredFeatures.length} street segment(s) as RFC 7946 GeoJSON.`,
    );
  };

  const stepSelectedStreet = (direction: -1 | 1) => {
    if (filteredFeatures.length === 0 || !selectedStreet) return;
    const idx = filteredFeatures.findIndex(
      (f) => f.properties.street_id === selectedStreet.properties.street_id,
    );
    const nextIdx =
      (idx + direction + filteredFeatures.length) % filteredFeatures.length;
    const nextStreet = filteredFeatures[nextIdx];
    setSelectedPoi(null);
    setSelectedStreetId(nextStreet.properties.street_id);
    focusStreetOnMap(nextStreet);
  };

  if (loading) {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mx-auto max-w-7xl space-y-4 px-3 py-4 sm:px-6"
      >
        <span className="sr-only">Loading NH-48 Chennai corridor noise map...</span>
        <div className="h-12 w-full animate-pulse border border-[#D4D4D4] bg-[#F5F5F5]" />
        <div className="grid gap-4 lg:grid-cols-12">
          <div className="h-[460px] animate-pulse border border-[#D4D4D4] bg-[#F5F5F5] lg:col-span-7" />
          <div className="h-[460px] animate-pulse border border-[#D4D4D4] bg-[#F5F5F5] lg:col-span-5" />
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
                Failed to load corridor spatial layers
              </h2>
              <p className="mt-1 text-sm text-[#404040]">{error}</p>
              <button
                type="button"
                onClick={() => void loadData()}
                className="mt-4 inline-flex min-h-[44px] items-center gap-2 border border-black bg-black px-4 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
              >
                <RefreshCw className="h-4 w-4" aria-hidden="true" />
                Retry loading map data
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  const evalModeLabel =
    timeWindow === 'day'
      ? 'Day (06:00–22:00) · CPCB Day Limits (50/55/65 dB)'
      : timeWindow === 'all'
        ? 'All 150 Logs (24h) evaluated vs Night Sleep Limits'
        : 'Night (22:00–06:00) · CPCB Night Limits (40/45/55 dB)';

  return (
    <div className="mx-auto max-w-7xl space-y-3 px-3 py-3 sm:px-6 sm:py-4">
      {/* Header + Filter Controls */}
      <div className="flex flex-col gap-3 border-b border-black pb-3 xl:flex-row xl:items-end xl:justify-between">
        <div className="min-w-0">
          <h1 className="text-lg font-extrabold tracking-tight text-black sm:text-xl">
            NH-48 Poonamallee–Kuthambakkam–Porur Corridor Sleep-Disruption Map
          </h1>
          <p className="mt-0.5 text-xs text-[#404040]">
            {evalModeLabel} · <span className="tabular-nums font-semibold">{summaryCounts.breaches}</span> of{' '}
            <span className="tabular-nums font-semibold">{summaryCounts.total}</span> visible interpolated street segments exceed
            statutory CPCB limits
          </p>
        </div>

        <div className="grid grid-cols-2 gap-2 sm:flex sm:flex-wrap sm:items-end">
          <label className="col-span-2 flex min-w-0 flex-col text-[11px] font-bold uppercase tracking-wide text-[#404040] sm:col-span-1">
            <span className="mb-1">Time Window</span>
            <select
              aria-label="Time Window"
              value={timeWindow}
              onChange={(e) => setTimeWindow(e.target.value as TimeWindowFilter)}
              className="min-h-[44px] w-full border border-black bg-white px-2 py-1.5 text-xs font-semibold text-black sm:w-auto"
            >
              <option value="night">Night: 22:00–06:00 (Sleep)</option>
              <option value="day">Day: 06:00–22:00</option>
              <option value="all">All Hours (150 Logs)</option>
            </select>
          </label>

          <label className="flex min-w-0 flex-col text-[11px] font-bold uppercase tracking-wide text-[#404040]">
            <span className="mb-1">CPCB Zone</span>
            <select
              aria-label="CPCB Zone"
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
            <span className="mb-1">Risk Tier (S)</span>
            <select
              aria-label="Risk Tier"
              value={tierFilter}
              onChange={(e) => setTierFilter(e.target.value as 'all' | RiskTier)}
              className="min-h-[44px] w-full border border-black bg-white px-2 py-1.5 text-xs font-semibold text-black sm:w-auto"
            >
              <option value="all">All Tiers</option>
              <option value="Critical">Critical (S &ge; 65)</option>
              <option value="Moderate">Moderate (40–64)</option>
              <option value="Low">Low (S &lt; 40)</option>
            </select>
          </label>

          <button
            type="button"
            onClick={handleDownloadGeoJson}
            disabled={filteredFeatures.length === 0}
            className="col-span-2 inline-flex min-h-[44px] shrink-0 items-center justify-center gap-1.5 border border-black bg-black px-3 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626] disabled:cursor-not-allowed disabled:opacity-40 sm:col-span-1"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            GeoJSON ({filteredFeatures.length})
          </button>
        </div>
      </div>

      {/* Plain-language definitions where Leq, Lmax, and S first appear */}
      <GlossaryStrip />

      {/* Live status announcement for screen readers & GeoJSON downloads */}
      <div aria-live="polite" className="sr-only">
        {downloadStatus ?? `${filteredFeatures.length} street segments visible.`}
      </div>
      {downloadStatus && (
        <div className="flex items-center justify-between border border-black bg-[#F7F7F7] px-3 py-1.5 text-xs">
          <span>{downloadStatus}</span>
          <button
            type="button"
            onClick={() => setDownloadStatus(null)}
            className="font-bold underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {tileNotice && (
        <div role="status" className="border border-black bg-[#FFFBEB] px-3 py-2 text-xs text-black">
          OpenStreetMap base tiles did not load (offline or blocked network). Street risk polylines,
          100 m silence zones, and the ranked street directory remain fully interactive.
        </div>
      )}

      {/* Centrepiece Map + Segment Inspector Grid */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Map Column (Centrepiece) */}
        <div className="flex min-w-0 flex-col lg:col-span-7">
          <div className="relative h-[52vh] min-h-[320px] w-full overflow-hidden border-[1.5px] border-black lg:h-[620px]">
            <MapContainer
              bounds={CORRIDOR_BOUNDS}
              boundsOptions={{ padding: [20, 20] }}
              scrollWheelZoom={true}
              className="h-full w-full"
            >
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                eventHandlers={{
                  tileerror: () => setTileNotice(true),
                }}
              />
              <ScaleControl position="bottomright" />
              <MapReadyBridge onMapReady={setMapInstance} />

              {/* 100 m CPCB Silence Zone Rings (dashed red polygons from EPSG:32644 buffers) */}
              {showSilenceRings &&
                silenceZones?.features.map((poi) => {
                  const ring = (poi.geometry.coordinates[0] ?? []).map(
                    ([lon, lat]) => [lat, lon] as [number, number],
                  );
                  if (ring.length === 0) return null;
                  const centerLat =
                    ring.reduce((acc, p) => acc + p[0], 0) / ring.length;
                  const centerLon =
                    ring.reduce((acc, p) => acc + p[1], 0) / ring.length;
                  const isFocused = selectedPoi?.properties.id === poi.properties.id;

                  return (
                    <Fragment key={poi.properties.id}>
                      <Polygon
                        positions={ring}
                        pathOptions={{
                          color: '#DC2626',
                          weight: isFocused ? 3 : 2,
                          dashArray: '6, 6',
                          fillColor: '#FEE2E2',
                          fillOpacity: isFocused ? 0.45 : 0.25,
                        }}
                        eventHandlers={{
                          click: () => setSelectedPoi(poi),
                        }}
                      >
                        <Popup>
                          <div className="text-xs leading-snug">
                            <p className="font-bold text-[#B91C1C]">
                              100 m CPCB Silence Zone
                            </p>
                            <p className="mt-0.5 font-bold text-black">
                              {poi.properties.name}
                            </p>
                            <p className="text-[#404040]">{poi.properties.category}</p>
                            <p className="mt-1 tabular-nums">
                              Night limit: <strong>{poi.properties.cpcb_night_limit} dB(A)</strong> ·
                              Day: <strong>{poi.properties.cpcb_day_limit} dB(A)</strong>
                            </p>
                          </div>
                        </Popup>
                      </Polygon>
                      <CircleMarker
                        center={[centerLat, centerLon]}
                        radius={4}
                        pathOptions={{
                          color: '#000000',
                          weight: 1.5,
                          fillColor: '#DC2626',
                          fillOpacity: 1,
                        }}
                        eventHandlers={{
                          click: () => setSelectedPoi(poi),
                        }}
                      />
                    </Fragment>
                  );
                })}

              {/* IDW Street Polylines colored strictly by Sleep Score S tier */}
              {filteredFeatures.map((feat) => {
                const props = feat.properties;
                const positions = feat.geometry.coordinates.map(
                  ([lon, lat]) => [lat, lon] as [number, number],
                );
                const tier = getRiskTier(props.sleep_disruption_score);
                const strokeColor = RISK_TIER_META[tier].strokeColor;
                const isSelected =
                  selectedStreet?.properties.street_id === props.street_id;

                return (
                  <Fragment key={props.street_id}>
                    {isSelected && (
                      <Polyline
                        positions={positions}
                        pathOptions={{
                          color: '#000000',
                          weight: 12,
                          opacity: 0.9,
                        }}
                      />
                    )}
                    <Polyline
                      positions={positions}
                      pathOptions={{
                        color: strokeColor,
                        weight: isSelected ? 7 : props.is_violation ? 6 : 4,
                        opacity: 0.92,
                      }}
                      eventHandlers={{
                        click: () => {
                          setSelectedPoi(null);
                          setSelectedStreetId(props.street_id);
                        },
                      }}
                    >
                      <Popup>
                        <div className="min-w-[200px] text-xs leading-snug">
                          <p className="font-bold text-black">{props.street_name}</p>
                          <p className="mt-0.5 text-[#404040]">
                            Zone: <strong className="uppercase">{props.zone_type}</strong> ·{' '}
                            {tier} (S {props.sleep_disruption_score}/100)
                          </p>
                          <p className="mt-1 tabular-nums">
                            Leq: <strong>{props.L_eq_db} dB(A)</strong> · Lmax:{' '}
                            <strong>{props.L_max_db} dB(A)</strong>
                          </p>
                          <p className="mt-0.5">
                            Source: <strong>{formatNoiseSourceLabel(props.dominant_noise_source)}</strong>
                          </p>
                        </div>
                      </Popup>
                    </Polyline>
                  </Fragment>
                );
              })}
            </MapContainer>

            {/* Keyboard-accessible map reset control */}
            {mapInstance && (
              <div className="pointer-events-auto absolute right-2.5 top-2.5 z-[500]">
                <button
                  type="button"
                  onClick={() => mapInstance.fitBounds(CORRIDOR_BOUNDS, { padding: [20, 20] })}
                  className="min-h-[36px] border border-black bg-white px-2.5 py-1 text-[11px] font-bold uppercase tracking-wide text-black hover:bg-[#F5F5F5]"
                >
                  Reset map view
                </button>
              </div>
            )}

            {/* Empty filter overlay centered inside map area (clear of zoom & reset controls) */}
            {filteredFeatures.length === 0 && (
              <div className="pointer-events-auto absolute left-1/2 top-1/2 z-[950] w-[calc(100%-2.5rem)] max-w-sm -translate-x-1/2 -translate-y-1/2 border-2 border-black bg-white p-3.5 text-xs">
                <p className="font-bold text-black">No street segments match these filters.</p>
                <p className="mt-0.5 text-[#404040]">
                  The 100 m silence rings remain visible for reference. Reset filters to view all
                  12 NH-48 corridor segments.
                </p>
                <button
                  type="button"
                  onClick={handleResetFilters}
                  className="mt-2.5 inline-flex min-h-[40px] items-center gap-1.5 border border-black bg-black px-3 py-1.5 font-bold text-white"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  Reset filters
                </button>
              </div>
            )}
          </div>

          {/* Map Legend Bar directly below map (never covers streets on 360px screens) */}
          <div className="border-x-[1.5px] border-b-[1.5px] border-black bg-white px-3 py-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
                <span className="font-bold uppercase tracking-wide">Legend (Score S):</span>
                {(['Critical', 'Moderate', 'Low'] as RiskTier[]).map((tier) => {
                  const m = RISK_TIER_META[tier];
                  return (
                    <span key={tier} className="inline-flex items-center gap-1.5 font-medium">
                      <span
                        className="inline-block h-1.5 w-5"
                        style={{ backgroundColor: m.strokeColor }}
                        aria-hidden="true"
                      />
                      <span>
                        <strong>{m.label}</strong> ({m.rangeLabel})
                      </span>
                    </span>
                  );
                })}
                <span className="inline-flex items-center gap-1.5 font-medium">
                  <span
                    className="inline-block h-3.5 w-3.5 rounded-full border-2 border-dashed border-[#DC2626] bg-[#FEE2E2]"
                    aria-hidden="true"
                  />
                  <span>100 m Silence Zone (50 dB day / 40 dB night)</span>
                </span>
              </div>

              <label className="inline-flex min-h-[36px] cursor-pointer items-center gap-2 font-semibold">
                <input
                  type="checkbox"
                  checked={showSilenceRings}
                  onChange={(e) => setShowSilenceRings(e.target.checked)}
                  className="h-4 w-4 accent-black"
                />
                <span>Show 100 m rings ({silenceZones?.features.length ?? 0})</span>
              </label>
            </div>
          </div>
        </div>

        {/* Right Panel: Segment Detail + Keyboard-Accessible Street Directory */}
        <div className="flex min-w-0 flex-col gap-3 lg:col-span-5">
          {/* Empty State in Panel */}
          {filteredFeatures.length === 0 ? (
            <div className="border-[1.5px] border-black bg-white p-5">
              <h2 className="text-base font-extrabold text-black">No matching street segments</h2>
              <p className="mt-1 text-xs leading-relaxed text-[#404040]">
                Your current Zone and Risk Tier combination returns 0 segments out of 12 (for
                example, there are no Moderate Residential streets in the Night verification run).
              </p>
              <button
                type="button"
                onClick={handleResetFilters}
                className="mt-4 inline-flex min-h-[44px] items-center gap-1.5 border border-black bg-black px-4 py-2 text-xs font-bold uppercase tracking-wide text-white hover:bg-[#262626]"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Reset all filters
              </button>
            </div>
          ) : (
            selectedStreet &&
            selectedBreakdown && (
              <section
                aria-label="Selected street segment details"
                className="border-[1.5px] border-black bg-white p-4"
              >
                <div className="flex items-start justify-between gap-2 border-b border-[#D4D4D4] pb-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="border border-black px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider">
                        {selectedStreet.properties.street_id}
                      </span>
                      <span className="border border-[#A3A3A3] px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[#404040]">
                        {selectedStreet.properties.zone_type} zone
                      </span>
                      <RiskBadge
                        tier={selectedBreakdown.tier}
                        score={selectedStreet.properties.sleep_disruption_score}
                      />
                    </div>
                    <h2 className="mt-2 text-base font-extrabold leading-snug text-black">
                      {selectedStreet.properties.street_name}
                    </h2>
                  </div>

                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onClick={() => stepSelectedStreet(-1)}
                      aria-label="Previous street segment"
                      className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center border border-black bg-white hover:bg-[#F5F5F5]"
                    >
                      <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() => stepSelectedStreet(1)}
                      aria-label="Next street segment"
                      className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center border border-black bg-white hover:bg-[#F5F5F5]"
                    >
                      <ArrowRight className="h-4 w-4" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                {/* Why this street disrupts sleep */}
                <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs sm:grid-cols-3">
                  <div>
                    <p className="text-[11px] font-bold uppercase text-[#525252]">
                      Leq (Avg loudness)
                    </p>
                    <p className="mt-0.5 text-base font-extrabold tabular-nums text-black">
                      {selectedStreet.properties.L_eq_db.toFixed(1)} dB(A)
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] font-bold uppercase text-[#525252]">
                      Lmax (Peak burst)
                    </p>
                    <p className="mt-0.5 text-base font-extrabold tabular-nums text-black">
                      {selectedStreet.properties.L_max_db.toFixed(1)} dB(A)
                    </p>
                  </div>
                  <div className="col-span-2 sm:col-span-1">
                    <p className="text-[11px] font-bold uppercase text-[#525252]">
                      CPCB Limit Gap
                    </p>
                    <p
                      className="mt-0.5 text-base font-extrabold tabular-nums"
                      style={{
                        color: selectedStreet.properties.is_violation ? '#DC2626' : '#15803D',
                      }}
                    >
                      {selectedStreet.properties.delta_db > 0 ? '+' : ''}
                      {selectedStreet.properties.delta_db} dB
                    </p>
                    <p className="text-[11px] text-[#525252] tabular-nums">
                      vs {selectedStreet.properties.statutory_limit_db} dB(A) limit
                    </p>
                  </div>
                </div>

                {/* Formula & Sleep-Disruption Driver Explanation */}
                <div className="mt-3 border border-[#D4D4D4] bg-[#F7F7F7] p-3 text-xs leading-relaxed">
                  <p className="font-bold text-black">
                    Why it affects sleep ({selectedBreakdown.isNight ? 'Night 22:00–06:00' : 'Day 06:00–22:00'}):
                  </p>
                  <ul className="mt-1.5 list-disc space-y-1 pl-4 text-[#262626]">
                    <li>
                      <strong>Dominant neighbor class:</strong>{' '}
                      {formatNoiseSourceLabel(selectedStreet.properties.dominant_noise_source)}.
                      {selectedStreet.properties.dominant_noise_source === 'ambient_baseline' &&
                        selectedStreet.properties.L_eq_db >= 55 && (
                          <span className="text-[#525252]">
                            {' '}
                            (Note: k-NN IDW weights dB levels by 1/d&sup2; while taking an unweighted
                            majority vote of the k=5 nearest logs, so quiet campus logs can outvote
                            adjacent arterial sensors.)
                          </span>
                        )}
                    </li>
                    <li className="tabular-nums">
                      <strong>Score breakdown:</strong> Base excess{' '}
                      <code>E_base = {selectedBreakdown.eBase}</code> + impulse crest penalty{' '}
                      <code>
                        P_impulse = {selectedBreakdown.pImpulse}
                      </code>{' '}
                      (crest +{selectedBreakdown.crestFactor} dB vs 10 dB hinge) &times;{' '}
                      <code>W_time = {selectedBreakdown.wTime}&times;</code> &rarr;{' '}
                      <strong>S = {selectedStreet.properties.sleep_disruption_score}/100</strong>.
                    </li>
                    {selectedStreet.properties.zone_type !== 'commercial' && (
                      <li>
                        <strong>WHO sleep benchmark:</strong> Indoor bedroom targets are{' '}
                        {WHO_SLEEP_BENCHMARKS.indoorBedroomLaeq} dB(A) Leq /{' '}
                        {WHO_SLEEP_BENCHMARKS.indoorBedroomLamax} dB(A) Lmax ({WHO_SLEEP_BENCHMARKS.facadeNightLaeq}/
                        {WHO_SLEEP_BENCHMARKS.facadeNightLamax} dB(A) outside facade).
                      </li>
                    )}
                    <li>
                      <strong>CPCB Silence rule:</strong>{' '}
                      {CPCB_LIMITS.day.silence} dB(A) day / {CPCB_LIMITS.night.silence} dB(A) night
                      within 100 m of hospitals and colleges.
                    </li>
                  </ul>
                </div>

                {/* Nearby 100 m Silence Zones */}
                {nearbySilencePois.length > 0 && (
                  <div className="mt-3 text-xs">
                    <p className="font-bold uppercase tracking-wide text-[#525252]">
                      Nearby 100 m Silence Buffers (EPSG:32644)
                    </p>
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {nearbySilencePois.map(({ zone, distanceMeters }) => (
                        <button
                          key={zone.properties.id}
                          type="button"
                          onClick={() => {
                            setShowSilenceRings(true);
                            setSelectedPoi(zone);
                          }}
                          className="min-h-[36px] border border-[#DC2626] bg-[#FEF2F2] px-2.5 py-1 text-left text-[11px] font-semibold text-[#B91C1C] hover:bg-[#FEE2E2]"
                        >
                          {zone.properties.name} (~{distanceMeters} m)
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {selectedPoi && (
                  <div className="mt-3 border border-[#DC2626] bg-[#FEF2F2] p-2.5 text-xs text-black">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <p className="font-bold text-[#B91C1C]">
                          Focused Silence Ring: {selectedPoi.properties.name}
                        </p>
                        <p className="mt-0.5 text-[#404040]">
                          {selectedPoi.properties.category} · 100 m statutory buffer · Day limit{' '}
                          {selectedPoi.properties.cpcb_day_limit} dB(A) / Night limit{' '}
                          {selectedPoi.properties.cpcb_night_limit} dB(A)
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => setSelectedPoi(null)}
                        className="text-[11px] font-bold underline"
                      >
                        Clear
                      </button>
                    </div>
                  </div>
                )}
              </section>
            )
          )}

          {/* Keyboard-Accessible Ranked Street Directory */}
          {filteredFeatures.length > 0 && (
            <section
              aria-label="Ranked corridor streets by sleep disruption score"
              className="border-[1.5px] border-black bg-white"
            >
              <div className="flex items-center justify-between border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs">
                <span className="font-bold uppercase tracking-wide">
                  Ranked Corridor Streets ({filteredFeatures.length})
                </span>
                <span className="text-[#525252] tabular-nums">
                  {summaryCounts.critical} Crit · {summaryCounts.moderate} Mod · {summaryCounts.low} Low
                </span>
              </div>

              <ul className="max-h-[300px] divide-y divide-[#D4D4D4] overflow-y-auto">
                {filteredFeatures.map((feat) => {
                  const p = feat.properties;
                  const tier = getRiskTier(p.sleep_disruption_score);
                  const active = selectedStreet?.properties.street_id === p.street_id;

                  return (
                    <li key={p.street_id}>
                      <button
                        type="button"
                        aria-pressed={active}
                        onClick={() => {
                          setSelectedPoi(null);
                          setSelectedStreetId(p.street_id);
                          focusStreetOnMap(feat);
                        }}
                        className={`flex min-h-[52px] w-full items-center justify-between gap-2.5 px-3 py-2.5 text-left text-xs transition-colors ${
                          active
                            ? 'bg-[#F5F5F5] font-semibold ring-2 ring-inset ring-black'
                            : 'bg-white hover:bg-[#FAFAFA]'
                        }`}
                      >
                        <div className="min-w-0 flex-1">
                          <p className="break-words font-bold leading-snug text-black">{p.street_name}</p>
                          <p className="mt-0.5 text-[11px] text-[#525252] tabular-nums">
                            <span className="uppercase">{p.zone_type}</span> · Leq{' '}
                            {p.L_eq_db.toFixed(1)} dB · Lmax {p.L_max_db.toFixed(1)} dB (
                            {p.delta_db > 0 ? `+${p.delta_db}` : p.delta_db} dB)
                          </p>
                        </div>
                        <div className="shrink-0">
                          <RiskBadge tier={tier} score={p.sleep_disruption_score} />
                        </div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
