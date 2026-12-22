import { AlertCircle } from 'lucide-react';

interface SyntheticBannerProps {
  contextLabel?: string;
}

export function SyntheticBanner({
  contextLabel = '150 synthetic corridor clips & 5 benchmark WAVs (Nov 2026)',
}: SyntheticBannerProps) {
  return (
    <div
      role="note"
      aria-label="Synthetic verification data notice"
      className="border-b border-black bg-[#F7F7F7] px-3 py-2 text-xs text-black sm:px-6"
    >
      <div className="mx-auto flex max-w-7xl items-start gap-2 sm:items-center">
        <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-black sm:mt-0" aria-hidden="true" />
        <p className="leading-snug">
          <span className="font-bold uppercase tracking-wide">Synthetic Verification Data:</span>{' '}
          <span>
            {contextLabel}. Not live sensor telemetry — the planned{' '}
            <span className="tabular-nums font-medium">N &ge; 300</span> Chennai field campaign is
            pending.
          </span>
        </p>
      </div>
    </div>
  );
}
