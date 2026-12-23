import { useState } from 'react';
import { SyntheticBanner } from './components/SyntheticBanner';
import { AnalyticsScreen } from './screens/AnalyticsScreen';
import { AudioCheckScreen } from './screens/AudioCheckScreen';
import { FieldLoggerScreen } from './screens/FieldLoggerScreen';
import { MapScreen } from './screens/MapScreen';
import { ModelComplianceScreen } from './screens/ModelComplianceScreen';
import type { ScreenId } from './types/decisense';

const NAV_ITEMS: { id: ScreenId; label: string }[] = [
  { id: 'map', label: 'Map' },
  { id: 'audio', label: 'Audio Check' },
  { id: 'analytics', label: 'Analytics' },
  { id: 'compliance', label: 'Model & Compliance' },
  { id: 'logger', label: 'Field Logger' },
];

export function App() {
  const [activeScreen, setActiveScreen] = useState<ScreenId>('map');

  return (
    <div className="min-h-screen overflow-x-hidden bg-white text-black">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-[2000] focus:border-2 focus:border-black focus:bg-white focus:px-3 focus:py-2 focus:text-xs focus:font-bold"
      >
        Skip to main content
      </a>

      <header className="border-b-[1.5px] border-black bg-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-3 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-base font-extrabold tracking-tight text-black sm:text-lg">
                DeciSense AI
              </span>
              <span className="border border-black bg-black px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white">
                NH-48 Chennai
              </span>
            </div>
            <p className="text-[11px] text-[#525252]">
              Short noise bursts can disrupt sleep even when average levels look similar.
            </p>
          </div>

          <nav aria-label="Primary sections" className="flex flex-wrap gap-1.5">
            {NAV_ITEMS.map((item) => {
              const isActive = activeScreen === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={isActive ? 'page' : undefined}
                  onClick={() => setActiveScreen(item.id)}
                  className={`min-h-[44px] border px-3 py-1.5 text-xs font-bold transition-colors ${
                    isActive
                      ? 'border-black bg-black text-white'
                      : 'border-black bg-white text-black hover:bg-[#F5F5F5]'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <SyntheticBanner />
      <p className="mx-auto max-w-7xl px-3 py-2 text-xs sm:px-6">Residents can flag hotspots for TNPCB and GCC to investigate; planners can prioritize field surveys.</p>

      <main id="main-content" className="pb-10">
        {activeScreen === 'map' && <MapScreen />}
        {activeScreen === 'audio' && <AudioCheckScreen />}
        {activeScreen === 'analytics' && <AnalyticsScreen />}
        {activeScreen === 'compliance' && <ModelComplianceScreen />}
        {activeScreen === 'logger' && <FieldLoggerScreen />}
      </main>
    </div>
  );
}

export default App;
