import { useState } from "react";
import { fmt, type Context } from "./api";
import { useWidth } from "./Chart";
type Pt = { x: number; y: number; label: string; group: string };
function Cloud({
  points,
  xlab,
  ylab,
  centers = [],
}: {
  points: Pt[];
  xlab: string;
  ylab: string;
  centers?: Pt[];
}) {
  const [ref, w] = useWidth(),
    [selected, select] = useState(0),
    [group, focus] = useState("");
  const groups = Array.from(new Set(points.map((v) => v.group))).sort();
  const colors = [
    "var(--primary)",
    "var(--alt)",
    "#ec874b",
    "#448ddc",
    "#df669b",
    "#87a947",
    "#b48256",
    "#6b8597",
  ];
  const color = (p: Pt) =>
    colors[groups.indexOf(p.group) % colors.length] ?? "var(--weak)";
  const highlighted = points.filter((p) => !group || p.group === group),
    value = highlighted[selected] || highlighted[0];
  const all = [...points, ...centers],
    xvals = all.map((p) => p.x),
    yvals = all.map((p) => p.y);
  const minX = Math.min(...xvals),
    minY = Math.min(...yvals),
    dx = Math.max(...xvals) - minX || 1,
    dy = Math.max(...yvals) - minY || 1;
  const h = w < 500 ? 248 : 305;
  const x = (v: number) => 50 + ((w - 69) * (v - minX)) / dx,
    y = (v: number) => h - 32 - ((h - 48) * (v - minY)) / dy;
  if (!points.length)
    return <p className="hint">There are no points in this selection.</p>;
  function nearest(X: number, Y: number) {
    let best = Infinity,
      idx = 0;
    highlighted.forEach((p, i) => {
      const d = (x(p.x) - X) ** 2 + (y(p.y) - Y) ** 2;
      if (d < best) {
        best = d;
        idx = i;
      }
    });
    select(idx);
  }
  return (
    <div ref={ref}>
      <div className="rail">
        <span className="sm">{ylab} ↑</span>
        <span className="sm">{fmt(highlighted.length)} displayed</span>
      </div>
      <svg
        viewBox={"0 0 " + w + " " + h}
        width="100%"
        style={{ cursor: "crosshair", touchAction: "pan-y" }}
        role="group"
        aria-label="Point map. Use the arrow keys to inspect points."
        tabIndex={0}
        onKeyDown={(e) => {
          if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
            e.preventDefault();
            select(
              (selected +
                (e.key === "ArrowRight" ? 1 : -1) +
                highlighted.length) %
                highlighted.length,
            );
          }
        }}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          nearest(e.clientX - r.left, e.clientY - r.top);
        }}
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          nearest(e.clientX - r.left, e.clientY - r.top);
        }}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t} fill="var(--muted)" fontSize="11" fontFamily="var(--mono)">
            <path
              stroke="var(--grid)"
              strokeDasharray="3 4"
              d={
                "M46 " +
                y(minY + dy * t) +
                "H" +
                (w - 12) +
                " M" +
                x(minX + dx * t) +
                " 12V" +
                (h - 28)
              }
            />
            <text x={40} textAnchor="end" y={y(minY + dy * t) + 4}>
              {fmt(minY + dy * t, 2)}
            </text>
            <text
              x={x(minX + dx * t)}
              textAnchor={t === 1 ? "end" : "middle"}
              y={h - 8}
            >
              {fmt(minX + dx * t, 2)}
            </text>
          </g>
        ))}
        {minY < 0 && minY + dy > 0 && (
          <line stroke="var(--weak)" x1={46} x2={w - 12} y1={y(0)} y2={y(0)} />
        )}
        {points.map((p, i) => (
          <circle
            key={i}
            cx={x(p.x)}
            cy={y(p.y)}
            r={points.length > 600 ? 2.8 : 4.2}
            fill={color(p)}
            opacity={group && group !== p.group?.toString() ? 0.075 : 0.72}
          />
        ))}
        {centers
          .filter((p) => !group || p.group === group)
          .map((p) => (
            <path
              key={p.group}
              transform={"translate(" + x(p.x) + " " + y(p.y) + ")"}
              d="M0 -8 L8 0 L0 8 L-8 0Z"
              fill={color(p)}
              stroke="var(--ink)"
              strokeWidth={2}
            />
          ))}
        {value && (
          <circle
            cx={x(value.x)}
            cy={y(value.y)}
            r={7}
            stroke="var(--ink)"
            fill={color(value)}
            strokeWidth={2}
          />
        )}
      </svg>
      <div className="rail">
        <div className="toolsline" style={{ marginTop: 0 }}>
          {groups.map((g, i) => (
            <button
              className="chip"
              key={g}
              aria-pressed={g === group}
              onClick={() => {
                focus(group === g ? "" : g);
                select(0);
              }}
            >
              <span style={{ color: colors[i] }}>●</span> {g}
            </button>
          ))}
        </div>
        <span className="sm">{xlab} →</span>
      </div>
      {value && (
        <div className="inspect">
          <div style={{ flex: 3, minWidth: "min(100%,200px)" }}>
            <small>{value.group}</small>
            <strong>{value.label}</strong>
          </div>
          <div>
            <small>{xlab}</small>
            <b>{fmt(value.x, 3)}</b>
          </div>
          <div>
            <small>{ylab}</small>
            <b>{fmt(value.y, 3)}</b>
          </div>
        </div>
      )}
    </div>
  );
}
export default function Experience({ run }: Context) {
  const [pca, set] = useState(false),
    d = run.extra;
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">Artist holdout</div>
          <h2>Track map</h2>
        </div>
        <div className="seg">
          <button aria-pressed={!pca} onClick={() => set(false)}>
            Audio features
          </button>
          <button aria-pressed={pca} onClick={() => set(true)}>
            PCA
          </button>
        </div>
      </div>
      <Cloud
        key={String(pca)}
        points={pca ? d.pca_points : d.points}
        centers={pca ? d.centroids_pca : []}
        xlab={pca ? "Component 1" : String(run.params.x_feature)}
        ylab={pca ? "Component 2" : String(run.params.y_feature)}
      />
      <p className="hint">
        Select a cluster to isolate its tracks. Move over the sample or use the
        arrow keys to inspect individual tracks.{" "}
        {pca && "Diamonds are training centroids."} The map shows a sample. See
        Method for the sample used by each metric.
      </p>
    </section>
  );
}
