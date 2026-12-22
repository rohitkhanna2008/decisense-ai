import { RISK_TIER_META } from '../lib/acousticMath';
import type { RiskTier } from '../types/decisense';

interface RiskBadgeProps {
  tier: RiskTier;
  score?: number;
  compact?: boolean;
}

export function RiskBadge({ tier, score, compact = false }: RiskBadgeProps) {
  const meta = RISK_TIER_META[tier];

  return (
    <span
      className="inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-xs font-bold tabular-nums"
      style={{
        backgroundColor: meta.badgeBg,
        color: meta.badgeText,
        borderColor: meta.badgeBorder,
      }}
    >
      <span
        className="inline-block h-2 w-2 shrink-0 rounded-full"
        style={{ backgroundColor: meta.strokeColor }}
        aria-hidden="true"
      />
      <span>{meta.label}</span>
      {score !== undefined && !compact && <span>S {score}</span>}
    </span>
  );
}
