import React from 'react';
import { ALPHABET_DATA, DOT_FONT_5X7, NUMBERS_DATA } from '../data/signCatalog';
import type { PageId } from '../types/handsign';

export function HandSignLogo({
  size = 30,
  accentHex = '#6366F1',
  darkMode = true,
}: {
  size?: number;
  accentHex?: string;
  darkMode?: boolean;
}) {
  return (
    <svg width={size} height={size} viewBox="0 0 36 36" fill="none" aria-label="HandSign mark">
      <rect
        x="1"
        y="1"
        width="34"
        height="34"
        rx="9"
        fill={darkMode ? '#141418' : '#FFFFFF'}
        stroke={darkMode ? 'rgba(255,255,255,0.14)' : 'rgba(28,25,23,0.14)'}
        strokeWidth="1.2"
      />
      <path
        d="M11 24.5V16.5C11 15.6 11.7 15 12.5 15C13.3 15 14 15.6 14 16.5V19M14 19V11.5C14 10.7 14.7 10 15.5 10C16.3 10 17 10.7 17 11.5V18.5M17 18.5V10.5C17 9.7 17.7 9 18.5 9C19.3 9 20 9.7 20 10.5V18.5M20 18.5V12.5C20 11.7 20.7 11 21.5 11C22.3 11 23 11.7 23 12.5V21.5C23 24.8 20.4 27 17.2 27H15.8C13.1 27 11 26 11 24.5Z"
        stroke={darkMode ? '#F4F4F5' : '#1C1917'}
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="15.5" cy="10" r="1.5" fill={accentHex} />
      <circle cx="18.5" cy="9" r="1.5" fill={accentHex} />
      <circle cx="21.5" cy="11" r="1.5" fill={accentHex} />
      <circle cx="26.5" cy="10" r="1.8" fill={accentHex} opacity="0.85" />
    </svg>
  );
}

export function DotMatrixGlyphSVG({
  char = 'H',
  accentHex = '#6366F1',
  size = 40,
}: {
  char?: string;
  accentHex?: string;
  size?: number;
}) {
  const key = char && char.length === 1 && DOT_FONT_5X7[char.toUpperCase()] ? char.toUpperCase() : 'HAND';
  const grid = DOT_FONT_5X7[key];
  return (
    <svg width={size} height={Math.round(size * 1.28)} viewBox="0 0 38 50" fill="none" aria-hidden="true">
      {grid.map((row, rIdx) =>
        row.split('').map((bit, cIdx) => (
          <circle
            key={`${rIdx}-${cIdx}`}
            cx={5 + cIdx * 7}
            cy={5 + rIdx * 6.5}
            r={bit === '1' ? 2.4 : 1.15}
            fill={bit === '1' ? accentHex : 'currentColor'}
            opacity={bit === '1' ? 1 : 0.14}
          />
        ))
      )}
    </svg>
  );
}

export function ConfidenceDotMeterSVG({
  value = 0,
  accentHex = '#6366F1',
}: {
  value?: number;
  accentHex?: string;
}) {
  const clamped = Math.max(0, Math.min(100, value));
  const activeCount = Math.round((clamped / 100) * 20);
  return (
    <svg viewBox="0 0 180 12" className="w-full h-3" fill="none" aria-label={`Confidence ${Math.round(clamped)}%`}>
      {Array.from({ length: 20 }).map((_, i) => (
        <circle
          key={i}
          cx={5 + i * 8.9}
          cy={6}
          r={i < activeCount ? 2.7 : 1.7}
          fill={i < activeCount ? accentHex : 'currentColor'}
          opacity={i < activeCount ? 0.95 : 0.16}
          className="transition-[opacity,fill,r] duration-200 ease-out"
        />
      ))}
    </svg>
  );
}

function renderSchematicHand(
  fingers: number[],
  curve: boolean,
  accentHex: string,
  offsetX = 0,
  mirrored = false,
) {
  const [thumb, index, middle, ring, pinky] = fingers;
  const tx = (x: number) => (mirrored ? offsetX + (64 - x) : offsetX + x);
  const cols = [
    { active: index, x: 24, top: curve ? 17 : 12 },
    { active: middle, x: 30, top: curve ? 15 : 9 },
    { active: ring, x: 36, top: curve ? 16 : 11 },
    { active: pinky, x: 42, top: curve ? 20 : 16 },
  ];
  return (
    <g>
      <rect
        x={offsetX + 20}
        y="31"
        width="24"
        height="22"
        rx="7"
        stroke="currentColor"
        strokeOpacity="0.7"
        strokeWidth="1.6"
        fill="currentColor"
        fillOpacity="0.04"
      />
      {thumb ? (
        <path
          d={
            curve
              ? `M${tx(20)} 42 C${tx(11)} 39 ${tx(11)} 29 ${tx(18)} 25`
              : `M${tx(20)} 42 L${tx(11)} 33`
          }
          stroke={accentHex}
          strokeWidth="2.4"
          strokeLinecap="round"
        />
      ) : (
        <path
          d={`M${tx(21)} 41 L${tx(29)} 39`}
          stroke="currentColor"
          strokeOpacity="0.4"
          strokeWidth="2"
          strokeLinecap="round"
        />
      )}
      {cols.map((f, idx) => {
        const fx = tx(f.x);
        const tipX = curve ? tx(f.x - 3) : fx;
        const ctrlX = tx(f.x + 2);
        return f.active ? (
          <g key={idx}>
            <path
              d={curve ? `M${fx} 31 Q${ctrlX} ${(31 + f.top) / 2} ${tipX} ${f.top}` : `M${fx} 31 L${fx} ${f.top}`}
              stroke={accentHex}
              strokeWidth="2.3"
              strokeLinecap="round"
            />
            <circle cx={tipX} cy={f.top} r="1.6" fill={accentHex} />
          </g>
        ) : (
          <circle key={idx} cx={fx} cy={33.5} r="2.1" stroke="currentColor" strokeOpacity="0.35" strokeWidth="1.4" />
        );
      })}
    </g>
  );
}

export function HandSchematicSVG({
  fingers = [1, 1, 1, 1, 1],
  secondaryFingers,
  twoHands = false,
  touching = false,
  curve = false,
  dynamic = false,
  accentHex = '#6366F1',
  size = 64,
}: {
  fingers?: number[];
  secondaryFingers?: number[];
  twoHands?: boolean;
  touching?: boolean;
  curve?: boolean;
  dynamic?: boolean;
  accentHex?: string;
  size?: number;
}) {
  const isTwoHand = Boolean(twoHands || secondaryFingers);
  const viewW = isTwoHand ? 96 : 64;
  const svgW = isTwoHand ? Math.round(size * 1.45) : size;
  return (
    <svg width={svgW} height={size} viewBox={`0 0 ${viewW} 64`} fill="none" aria-hidden="true">
      <line x1={viewW / 2} y1="6" x2={viewW / 2} y2="58" stroke="currentColor" strokeOpacity="0.06" strokeDasharray="2 2" />
      <line x1="8" y1="36" x2={viewW - 8} y2="36" stroke="currentColor" strokeOpacity="0.06" strokeDasharray="2 2" />
      {isTwoHand ? (
        <>
          {renderSchematicHand(secondaryFingers || fingers, curve, accentHex, -4, true)}
          {renderSchematicHand(fingers, curve, accentHex, 36, false)}
          {touching && (
            <line
              x1="38"
              y1="28"
              x2="58"
              y2="28"
              stroke={accentHex}
              strokeOpacity="0.7"
              strokeWidth="1.6"
              strokeDasharray="2 2"
            />
          )}
        </>
      ) : (
        renderSchematicHand(fingers, curve, accentHex, 0, false)
      )}
      {dynamic && (
        <path
          d={`M${viewW - 17} 16 C${viewW - 9} 20 ${viewW - 9} 32 ${viewW - 17} 36`}
          stroke={accentHex}
          strokeWidth="1.5"
          strokeDasharray="2.5 2.5"
          strokeLinecap="round"
        />
      )}
    </svg>
  );
}

export function FingerStateStrip({
  fingers = [0, 0, 0, 0, 0],
  accentHex = '#6366F1',
  textMuted = 'text-zinc-400',
}: {
  fingers?: number[];
  accentHex?: string;
  textMuted?: string;
}) {
  const labels = ['THB', 'IDX', 'MID', 'RNG', 'PNK'];
  return (
    <div className="grid grid-cols-5 gap-1.5">
      {labels.map((label, i) => {
        const up = Boolean(fingers[i]);
        return (
          <div key={label} className="text-center">
            <div className="h-7 rounded-md border border-current/10 flex items-end justify-center p-1">
              <div
                className="w-full rounded-sm transition-all"
                style={{
                  height: up ? '100%' : '26%',
                  backgroundColor: up ? accentHex : 'currentColor',
                  opacity: up ? 0.9 : 0.18,
                }}
              />
            </div>
            <div className={`text-[9px] font-mono mt-1 ${textMuted}`} style={{ fontFamily: "'JetBrains Mono', monospace" }}>
              {label}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function PipelineDiagramSVG({
  activeStage = 0,
  accentHex = '#6366F1',
}: {
  activeStage?: number;
  accentHex?: string;
}) {
  const stages = [
    { id: 0, code: '01', title: 'Optical Capture', sub: 'Browser / Host Cam' },
    { id: 1, code: '02', title: 'Hybrid Mesh', sub: 'Hands + Face + Body' },
    { id: 2, code: '03', title: 'ISL Classifier', sub: 'Hand, Face & Body' },
    { id: 3, code: '04', title: 'Compose & Speech', sub: '4-State + TTS' },
  ];

  return (
    <svg viewBox="0 0 720 96" className="w-full h-auto" fill="none" role="img" aria-label="HandSign Recognition Pipeline">
      {stages.map((st, idx) => {
        const x = 8 + idx * 178;
        const lit = idx <= activeStage;
        return (
          <g key={st.id}>
            <rect
              x={x}
              y="12"
              width="154"
              height="72"
              rx="10"
              stroke={lit ? accentHex : 'currentColor'}
              strokeOpacity={lit ? 0.75 : 0.14}
              strokeWidth={lit ? 1.5 : 1}
              fill={lit ? accentHex : 'currentColor'}
              fillOpacity={lit ? 0.08 : 0.02}
            />
            <text
              x={x + 14}
              y="33"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
              fill={lit ? accentHex : 'currentColor'}
              opacity={lit ? 0.95 : 0.45}
            >
              {st.code}
            </text>
            <text x={x + 14} y="53" fontSize="13" fontWeight="600" fill="currentColor" opacity={lit ? 0.95 : 0.65}>
              {st.title}
            </text>
            <text x={x + 14} y="70" fontSize="10" fill="currentColor" opacity="0.5">
              {st.sub}
            </text>
            {idx < stages.length - 1 && (
              <g>
                <line
                  x1={x + 154}
                  y1="48"
                  x2={x + 178}
                  y2="48"
                  stroke={idx < activeStage ? accentHex : 'currentColor'}
                  strokeOpacity={idx < activeStage ? 0.85 : 0.2}
                  strokeWidth="1.5"
                  strokeDasharray={idx < activeStage ? 'none' : '3 3'}
                />
                <circle cx={x + 174} cy="48" r="2.2" fill={idx < activeStage ? accentHex : 'currentColor'} opacity={idx < activeStage ? 1 : 0.25} />
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}

export function HandTopologyDiagramSVG({
  activeChain = 'all',
  onSelectChain,
  accentHex = '#6366F1',
}: {
  activeChain?: string;
  onSelectChain?: (chain: string) => void;
  accentHex?: string;
}) {
  const chains: Record<string, number[]> = {
    thumb: [0, 1, 2, 3, 4],
    index: [0, 5, 6, 7, 8],
    middle: [0, 9, 10, 11, 12],
    ring: [0, 13, 14, 15, 16],
    pinky: [0, 17, 18, 19, 20],
  };

  const coords: [number, number][] = [
    [130, 182],
    [92, 162], [72, 140], [56, 120], [42, 102],
    [104, 120], [98, 88], [94, 62], [92, 38],
    [126, 114], [126, 80], [126, 52], [126, 26],
    [148, 120], [154, 88], [158, 64], [160, 42],
    [168, 134], [180, 110], [188, 88], [194, 68],
  ];

  const isNodeHighlighted = (idx: number) => {
    if (activeChain === 'all') return true;
    return chains[activeChain]?.includes(idx) ?? false;
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1.5">
        {['all', 'thumb', 'index', 'middle', 'ring', 'pinky'].map((ch) => (
          <button
            key={ch}
            type="button"
            onClick={() => onSelectChain && onSelectChain(ch)}
            className="px-2 py-0.5 rounded text-[10px] font-mono uppercase transition-colors"
            style={{
              fontFamily: "'JetBrains Mono', monospace",
              border: activeChain === ch ? `1px solid ${accentHex}` : '1px solid rgba(128,128,128,0.22)',
              color: activeChain === ch ? accentHex : 'inherit',
              backgroundColor: activeChain === ch ? `${accentHex}18` : 'transparent',
            }}
          >
            {ch}
          </button>
        ))}
      </div>

      <svg viewBox="0 0 250 205" className="w-full max-w-[260px] mx-auto h-auto" fill="none">
        {Array.from({ length: 12 }).map((_, r) =>
          Array.from({ length: 14 }).map((__, c) => (
            <circle key={`${r}-${c}`} cx={10 + c * 18} cy={10 + r * 18} r="0.8" fill="currentColor" opacity="0.12" />
          ))
        )}
        <path d="M104 120 L126 114 L148 120 L168 134" stroke="currentColor" strokeOpacity="0.22" strokeDasharray="3 3" />
        {Object.entries(chains).map(([name, nodes]) => {
          const active = activeChain === 'all' || activeChain === name;
          return nodes.slice(0, -1).map((fromIdx, i) => {
            const toIdx = nodes[i + 1];
            return (
              <line
                key={`${name}-${i}`}
                x1={coords[fromIdx][0]}
                y1={coords[fromIdx][1]}
                x2={coords[toIdx][0]}
                y2={coords[toIdx][1]}
                stroke={active ? accentHex : 'currentColor'}
                strokeOpacity={active ? 0.85 : 0.14}
                strokeWidth={active ? 2 : 1.2}
              />
            );
          });
        })}
        {coords.map(([x, y], idx) => {
          const lit = isNodeHighlighted(idx);
          const isTip = [4, 8, 12, 16, 20].includes(idx);
          return (
            <g key={idx}>
              <circle
                cx={x}
                cy={y}
                r={isTip ? 4.2 : 2.8}
                fill={lit ? (isTip ? accentHex : 'currentColor') : 'currentColor'}
                fillOpacity={lit ? 0.95 : 0.18}
              />
              {lit && (isTip || idx === 0) && (
                <text x={x + 6} y={y + 3} fontSize="8.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.65">
                  #{idx}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function DotMatrixAtlasSVG({
  masteredAlphabets,
  masteredNumbers,
  accentHex = '#6366F1',
  onJump,
}: {
  masteredAlphabets: string[];
  masteredNumbers: string[];
  accentHex?: string;
  onJump: (page: PageId) => void;
}) {
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-7 sm:grid-cols-9 md:grid-cols-13 gap-1.5">
        {ALPHABET_DATA.map((item) => {
          const mastered = masteredAlphabets.includes(item.letter);
          const isDynamic = item.type === 'dynamic';
          return (
            <button
              key={item.letter}
              type="button"
              onClick={() => onJump('alphabet')}
              title={`${item.letter}${isDynamic ? ' (Dynamic Motion)' : ''}${mastered ? ' — Mastered' : ''}`}
              className="aspect-square rounded-md flex items-center justify-center text-[10.5px] font-mono transition-transform hover:scale-105"
              style={{
                fontFamily: "'JetBrains Mono', monospace",
                border: isDynamic ? `1px dashed ${accentHex}` : `1px solid ${mastered ? accentHex : 'rgba(128,128,128,0.18)'}`,
                backgroundColor: mastered ? `${accentHex}24` : 'transparent',
                color: mastered ? accentHex : 'inherit',
                opacity: mastered ? 1 : 0.65,
              }}
            >
              {item.letter}
            </button>
          );
        })}
      </div>
      <div className="grid grid-cols-5 sm:grid-cols-10 gap-1.5 pt-1">
        {NUMBERS_DATA.map((item) => {
          const mastered = masteredNumbers.includes(item.num);
          return (
            <button
              key={item.num}
              type="button"
              onClick={() => onJump('numbers')}
              title={`Digit ${item.num}${mastered ? ' — Mastered' : ''}`}
              className="py-1.5 rounded-md flex items-center justify-center text-[10.5px] font-mono transition-transform hover:scale-105"
              style={{
                fontFamily: "'JetBrains Mono', monospace",
                border: `1px solid ${mastered ? accentHex : 'rgba(128,128,128,0.18)'}`,
                backgroundColor: mastered ? `${accentHex}24` : 'transparent',
                color: mastered ? accentHex : 'inherit',
                opacity: mastered ? 1 : 0.65,
              }}
            >
              {item.num}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function AudioWaveformDiagramSVG({
  active = false,
  accentHex = '#6366F1',
}: {
  active?: boolean;
  accentHex?: string;
}) {
  const heights = [6, 12, 18, 9, 20, 14, 7, 16, 10, 6];
  return (
    <svg width="56" height="22" viewBox="0 0 56 22" fill="none" aria-hidden="true">
      {heights.map((h, idx) => {
        const barH = active ? h : Math.max(3, Math.round(h * 0.3));
        return (
          <rect
            key={idx}
            x={idx * 5.6}
            y={(22 - barH) / 2}
            width="2.6"
            height={barH}
            rx="1.3"
            fill={active ? accentHex : 'currentColor'}
            opacity={active ? 0.95 : 0.25}
          />
        );
      })}
    </svg>
  );
}

export function DynamicMotionSketchSVG({ accentHex = '#6366F1' }: { accentHex?: string }) {
  return (
    <svg viewBox="0 0 520 112" className="w-full h-auto" fill="none" role="img" aria-label="Dynamic motion sketch for J and Z">
      <rect x="2" y="4" width="248" height="104" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="16" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.03A · LETTER J (PINKY ARC)
      </text>
      <path d="M98 38 L98 68 C98 86 64 88 58 72" stroke={accentHex} strokeWidth="2.2" strokeLinecap="round" strokeDasharray="4 3" />
      <circle cx="98" cy="38" r="3.5" fill={accentHex} />
      <circle cx="58" cy="72" r="4" stroke={accentHex} strokeWidth="1.8" />
      <text x="122" y="56" fontSize="10.5" fill="currentColor" opacity="0.72">Downward sweep</text>
      <text x="122" y="72" fontSize="10.5" fill="currentColor" opacity="0.5">+ inward wrist scoop</text>

      <rect x="270" y="4" width="248" height="104" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="284" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.03B · LETTER Z (3-VECTOR ZIGZAG)
      </text>
      <path d="M300 44 L362 44 L306 84 L368 84" stroke={accentHex} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" strokeDasharray="4 3" />
      <circle cx="300" cy="44" r="3.5" fill={accentHex} />
      <circle cx="368" cy="84" r="4" stroke={accentHex} strokeWidth="1.8" />
      <text x="392" y="56" fontSize="10.5" fill="currentColor" opacity="0.72">Index-tip 3-stroke</text>
      <text x="392" y="72" fontSize="10.5" fill="currentColor" opacity="0.5">temporal path</text>
    </svg>
  );
}

export function DigitArticulationSketchSVG({ accentHex = '#6366F1' }: { accentHex?: string }) {
  return (
    <svg viewBox="0 0 520 96" className="w-full h-auto" fill="none" role="img" aria-label="Digit articulation diagram">
      <rect x="2" y="4" width="248" height="88" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="16" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.04A · ADDITIVE EXTENSION (1–5)
      </text>
      {[1, 2, 3, 4, 5].map((n, i) => (
        <g key={n}>
          <rect x={22 + i * 42} y={66 - n * 6} width="24" height={n * 6} rx="3" fill={accentHex} opacity={0.25 + i * 0.16} />
          <text x={30 + i * 42} y="80" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.65">{n}</text>
        </g>
      ))}
      <rect x="270" y="4" width="248" height="88" rx="10" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <text x="284" y="23" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.04B · THUMB-TIP CONTACT (6–9)
      </text>
      {[
        { num: '6', lbl: 'PNK' },
        { num: '7', lbl: 'RNG' },
        { num: '8', lbl: 'MID' },
        { num: '9', lbl: 'IDX' },
      ].map((d, i) => (
        <g key={d.num}>
          <circle cx={308 + i * 54} cy="52" r="14" stroke={accentHex} strokeWidth="1.4" strokeDasharray="2 2" />
          <circle cx={308 + i * 54} cy="52" r="3" fill={accentHex} />
          <text x={304 + i * 54} y="80" fontSize="9" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.65">
            {d.num}:{d.lbl}
          </text>
        </g>
      ))}
    </svg>
  );
}

export function GestureTrajectorySVG({
  trajectory = 'forward',
  accentHex = '#6366F1',
}: {
  trajectory?: string;
  accentHex?: string;
}) {
  const paths: Record<string, string> = {
    converge: 'M12 24 L26 24 M52 24 L38 24',
    forward: 'M16 32 Q32 10 50 22',
    backward: 'M48 32 Q32 10 14 22',
    down: 'M32 12 L32 36 M24 28 L32 36 L40 28',
    mouth: 'M46 34 Q38 20 26 16',
    circle: 'M32 12 A12 12 0 1 1 31.9 12',
    tap: 'M20 20 L32 30 L44 20',
    lift: 'M32 36 L32 12 M24 20 L32 12 L40 20',
    nod: 'M24 14 Q38 24 24 34',
    sweep: 'M14 24 C24 14 40 34 50 24',
  };
  return (
    <svg width="64" height="48" viewBox="0 0 64 48" fill="none" aria-hidden="true">
      <circle cx="32" cy="24" r="20" stroke="currentColor" strokeOpacity="0.1" strokeDasharray="2 2" />
      <path d={paths[trajectory] || paths.forward} stroke={accentHex} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="32" cy="24" r="2.2" fill={accentHex} />
    </svg>
  );
}

export function KinematicPlaneSketchSVG({ accentHex = '#6366F1' }: { accentHex?: string }) {
  return (
    <svg viewBox="0 0 260 90" className="w-full max-w-[260px] h-auto" fill="none">
      <circle cx="48" cy="45" r="32" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="2 3" />
      <circle cx="48" cy="45" r="18" stroke={accentHex} strokeOpacity="0.6" strokeDasharray="3 2" />
      <circle cx="48" cy="45" r="3.5" fill={accentHex} />
      <text x="96" y="34" fontSize="9.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.55">
        FIG.05 · BODY-AWARE ZONE
      </text>
      <text x="96" y="51" fontSize="10.5" fill="currentColor" opacity="0.8">
        Inner ring: Chest &amp; chin refs
      </text>
      <text x="96" y="67" fontSize="10.5" fill="currentColor" opacity="0.55">
        Outer ring: Extended sweeps
      </text>
    </svg>
  );
}

export function OpticalApertureSketchSVG({
  resolution = '640x480',
  targetFps = 18,
  accentHex = '#6366F1',
}: {
  resolution?: string;
  targetFps?: number;
  accentHex?: string;
}) {
  const isWide = resolution.includes('1280');
  const w = isWide ? 168 : 132;
  const x = (240 - w) / 2;
  return (
    <svg viewBox="0 0 240 120" className="w-full max-w-[260px] h-auto" fill="none">
      <rect x="4" y="4" width="232" height="112" rx="10" stroke="currentColor" strokeOpacity="0.12" strokeDasharray="3 3" />
      <rect x={x} y="20" width={w} height="76" rx="6" stroke={accentHex} strokeWidth="1.6" fill={accentHex} fillOpacity="0.07" />
      <circle cx="120" cy="58" r="14" stroke={accentHex} strokeWidth="1.2" strokeDasharray="3 2" />
      <circle cx="120" cy="58" r="3" fill={accentHex} />
      <text x="14" y="109" fontSize="8.5" fontFamily="JetBrains Mono, monospace" fill="currentColor" opacity="0.6">
        {isWide ? '16:9 WIDE' : '4:3 SD'} · {resolution} · {targetFps} FPS
      </text>
    </svg>
  );
}

export function FramingGuideDiagramSVG({ accentHex = '#6366F1' }: { accentHex?: string }) {
  return (
    <svg viewBox="0 0 540 160" className="w-full h-auto" fill="none" role="img" aria-label="Optimal camera framing guide">
      <rect x="4" y="4" width="532" height="152" rx="12" stroke="currentColor" strokeOpacity="0.14" strokeDasharray="3 3" />
      <rect x="24" y="24" width="210" height="112" rx="8" stroke="currentColor" strokeOpacity="0.22" fill="currentColor" fillOpacity="0.03" />
      <rect x="54" y="48" width="150" height="72" rx="6" stroke={accentHex} strokeWidth="1.5" strokeDasharray="4 3" fill={accentHex} fillOpacity="0.07" />
      <circle cx="129" cy="40" r="11" stroke="currentColor" strokeOpacity="0.55" strokeWidth="1.4" />
      <path d="M98 118 C98 84 160 84 160 118" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.4" />
      <text x="64" y="112" fontSize="8.5" fontFamily="JetBrains Mono, monospace" fill={accentHex}>
        OPTIMAL SIGNING ZONE
      </text>
      <text x="260" y="44" fontSize="10" fontFamily="JetBrains Mono, monospace" fill={accentHex}>
        FIG.06 · FRAMING &amp; LIGHTING
      </text>
      <text x="260" y="68" fontSize="11.5" fill="currentColor" opacity="0.85">
        • Distance: 50–80 cm from lens (chest-to-head visible)
      </text>
      <text x="260" y="92" fontSize="11.5" fill="currentColor" opacity="0.85">
        • Lighting: Soft front illumination; avoid strong backlight
      </text>
      <text x="260" y="116" fontSize="11.5" fill="currentColor" opacity="0.85">
        • Background: Calm surface behind hands and torso
      </text>
    </svg>
  );
}
