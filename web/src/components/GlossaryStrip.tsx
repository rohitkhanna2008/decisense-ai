import { useState } from 'react';
import { ChevronDown, ChevronUp, HelpCircle } from 'lucide-react';

export function GlossaryStrip() {
  const [expanded, setExpanded] = useState(false);

  return (
    <section
      aria-label="Plain-language metric guide"
      className="border border-black bg-white px-3 py-2.5 text-xs text-black"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-start gap-1.5 font-semibold sm:items-center">
          <HelpCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 sm:mt-0" aria-hidden="true" />
          <span>
            Plain-language guide:{' '}
            <span className="font-normal text-[#404040]">
              <strong>Leq</strong> = average loudness · <strong>Lmax</strong> = loudest peak burst ·{' '}
              <strong>S</strong> = sleep disruption score (0–100)
            </span>
          </span>
        </div>
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
          className="inline-flex min-h-[32px] items-center gap-1 border border-black bg-white px-2 py-1 text-[11px] font-bold uppercase tracking-wide hover:bg-[#F5F5F5]"
        >
          {expanded ? (
            <>
              Hide details <ChevronUp className="h-3 w-3" aria-hidden="true" />
            </>
          ) : (
            <>
              How S works <ChevronDown className="h-3 w-3" aria-hidden="true" />
            </>
          )}
        </button>
      </div>

      {expanded && (
        <dl className="mt-2.5 grid gap-2 border-t border-[#D4D4D4] pt-2.5 sm:grid-cols-3">
          <div>
            <dt className="font-bold">Leq (dB(A)) — Average Loudness</dt>
            <dd className="mt-0.5 leading-relaxed text-[#404040]">
              Equivalent continuous sound level filtered to human hearing sensitivity (IEC 61672-1
              A-weighting). Long-window Leq averages dilute brief horn blasts: ten 1 s blasts at 88
              dB(A) add only +0.56 dB(A) over an 8-hour night.
            </dd>
          </div>
          <div>
            <dt className="font-bold">Lmax (dB(A)) — Peak Burst Level</dt>
            <dd className="mt-0.5 leading-relaxed text-[#404040]">
              Loudest short-window impulse (100–125 ms fast detector). When the jump above average
              loudness (crest factor Lmax &minus; Leq) exceeds 10 dB, sudden spikes trigger
              micro-awakenings even if average Leq looks modest.
            </dd>
          </div>
          <div>
            <dt className="font-bold">S (0–100) — Sleep-Disruption Score</dt>
            <dd className="mt-0.5 leading-relaxed text-[#404040]">
              Combines CPCB statutory exceedance (2 &times; excess above limit) plus spike penalty
              (1.5 &times; crest beyond 10 dB), multiplied by 1.3&times; at night (22:00–06:00).
              Tiers: Low &lt; 40, Moderate 40–64, Critical &ge; 65.
            </dd>
          </div>
        </dl>
      )}
    </section>
  );
}
