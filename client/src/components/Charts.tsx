const W = 600;

export function LineChart({
  labels,
  series,
  min = 0.7,
  max = 1,
  h = 260,
}: {
  labels: string[];
  series: { name: string; color: string; vals: number[] }[];
  min?: number;
  max?: number;
  h?: number;
}) {
  const allVals = series.flatMap((s) => s.vals);
  const dataMin = allVals.length ? Math.min(...allVals) : min;
  const effMin = dataMin < min ? Math.max(0, Math.floor(dataMin * 10) / 10) : min;
  const effMax = Math.max(max, ...allVals, effMin + 0.1);

  const left = 44;
  const right = 34;
  const top = 12;
  const bottom = 46;
  const plotH = h - top - bottom;
  const plotW = W - left - right;

  const px = (i: number, n: number) => left + (i * plotW) / Math.max(n - 1, 1);
  const py = (v: number) => {
    const clamped = Math.max(effMin, Math.min(effMax, v));
    return top + (1 - (clamped - effMin) / (effMax - effMin)) * plotH;
  };

  return (
    <svg viewBox={`0 0 ${W} ${h}`} width="100%" role="img" aria-label="Line chart">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const y = top + t * plotH;
        const pctLabel = Math.round((effMax - t * (effMax - effMin)) * 100);
        return (
          <g key={t}>
            <line x1={left} x2={W - right} y1={y} y2={y} stroke="var(--line)" />
            <text x={left - 8} y={y + 4} fontSize="11" fill="var(--mut)" textAnchor="end">
              {pctLabel}%
            </text>
          </g>
        );
      })}
      {series.map((s) => {
        const d = s.vals
          .map((v, i) => `${i ? "L" : "M"}${px(i, s.vals.length).toFixed(1)} ${py(v).toFixed(1)}`)
          .join(" ");
        return (
          <g key={s.name}>
            <path
              d={d}
              fill="none"
              stroke={s.color}
              strokeWidth="2.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            {s.vals.map((v, i) => (
              <circle key={i} cx={px(i, s.vals.length)} cy={py(v)} r="3.4" fill={s.color}>
                <title>{`${labels[i] ?? ""}: ${s.name} ${Math.round(v * 100)}%`}</title>
              </circle>
            ))}
          </g>
        );
      })}
      {(() => {
        const n = labels.length;
        if (n === 0) return null;
        if (n === 1) {
          const l = labels[0];
          return (
            <text x={px(0, 1)} y={h - 24} fontSize="11" fill="var(--mut)" textAnchor="start">
              {l.length > 13 ? `${l.slice(0, 12)}…` : l}
            </text>
          );
        }
        const minGap = 96;
        const lastX = px(n - 1, n);
        const maxLabels = Math.max(2, Math.floor(plotW / minGap) + 1);
        const step = Math.max(1, Math.ceil((n - 1) / (maxLabels - 1)));
        const shownIndices: number[] = [0];
        let lastPlacedX = px(0, n);
        for (let i = step; i < n - 1; i += step) {
          const x = px(i, n);
          if (x - lastPlacedX >= minGap && lastX - x >= minGap) {
            shownIndices.push(i);
            lastPlacedX = x;
          }
        }
        if (lastX - lastPlacedX >= minGap * 0.65) {
          shownIndices.push(n - 1);
        }
        return shownIndices.map((i) => {
          const l = labels[i];
          const isFirst = i === 0;
          const isLast = i === n - 1;
          return (
            <text
              key={i}
              x={px(i, n)}
              y={h - 24}
              fontSize="11"
              fill="var(--mut)"
              textAnchor={isFirst ? "start" : isLast ? "end" : "middle"}
            >
              <title>{l}</title>
              {l.length > 13 ? `${l.slice(0, 12)}…` : l}
            </text>
          );
        });
      })()}
      {series.map((s, j) => (
        <g key={s.name} transform={`translate(${left + j * 120},${h - 6})`}>
          <rect width="10" height="10" y="-9" rx="3" fill={s.color} />
          <text x="15" fontSize="11" fill="var(--mut)">
            {s.name}
          </text>
        </g>
      ))}
    </svg>
  );
}

export function Bars({
  names,
  groups,
  h = 260,
}: {
  names: string[];
  groups: { name: string; color: string; vals: number[] }[];
  h?: number;
}) {
  const allVals = groups.flatMap((g) => g.vals);
  const dataMin = allVals.length ? Math.min(...allVals) : 0.6;
  const effMin = dataMin < 0.6 ? Math.max(0, Math.floor(dataMin * 10) / 10) : 0.6;
  const gw = (W - 50) / Math.max(names.length, 1);
  const bw = Math.min(26, (gw - 16) / groups.length);
  const y = (v: number) => 10 + (1 - (Math.max(effMin, v) - effMin) / (1 - effMin)) * (h - 56);
  return (
    <svg viewBox={`0 0 ${W} ${h}`} width="100%" role="img" aria-label="Bar chart">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => {
        const v = effMin + t * (1 - effMin);
        return (
          <g key={t}>
            <line x1="40" x2={W} y1={y(v)} y2={y(v)} stroke="var(--line)" />
            <text x="0" y={y(v) + 4} fontSize="11" fill="var(--mut)">
              {Math.round(v * 100)}%
            </text>
          </g>
        );
      })}
      {names.map((n, i) => (
        <g key={n + i}>
          {groups.map((g, j) => {
            const x = 46 + i * gw + (gw - bw * groups.length) / 2 + j * bw;
            const top = y(g.vals[i]);
            return (
              <rect
                key={g.name}
                x={x}
                y={top}
                width={bw - 3}
                height={Math.max(0, y(effMin) - top)}
                rx="5"
                fill={g.color}
              />
            );
          })}
          <text
            x={46 + i * gw + gw / 2}
            y={h - 24}
            fontSize="11"
            fill="var(--mut)"
            textAnchor="middle"
          >
            <title>{n}</title>
            {(() => {
              const maxChars = Math.min(16, Math.max(6, Math.floor((gw - 8) / 6.5)));
              return n.length > maxChars ? `${n.slice(0, maxChars - 1)}…` : n;
            })()}
          </text>
        </g>
      ))}
      {groups.map((g, j) => (
        <g key={g.name} transform={`translate(${46 + j * 120},${h - 8})`}>
          <rect width="10" height="10" y="-9" rx="3" fill={g.color} />
          <text x="15" fontSize="11" fill="var(--mut)">
            {g.name}
          </text>
        </g>
      ))}
    </svg>
  );
}
