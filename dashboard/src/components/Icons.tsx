/**
 * Inline SVG icons. Everything is drawn with currentColor so icons inherit the
 * token-driven text colour of whatever control they sit in.
 */
interface IconProps {
  className?: string;
}

const COMMON = {
  width: 16,
  height: 16,
  viewBox: '0 0 16 16',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.5,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
  focusable: false,
};

export function RefreshIcon({ className }: IconProps) {
  return (
    <svg {...COMMON} className={className}>
      <path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9" />
      <path d="M13.5 2v3.2h-3.2" />
    </svg>
  );
}

export function EscalationIcon({ className }: IconProps) {
  return (
    <svg {...COMMON} className={className}>
      <path d="M8 12.5V3.5" />
      <path d="M4.5 7 8 3.5 11.5 7" />
    </svg>
  );
}

export function AlertIcon({ className }: IconProps) {
  return (
    <svg {...COMMON} className={className}>
      <path d="M8 2.5 14.5 13.5h-13L8 2.5Z" />
      <path d="M8 6.8v3" />
      <path d="M8 11.8h.01" />
    </svg>
  );
}
