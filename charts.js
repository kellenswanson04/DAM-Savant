/* Dark player-page charts: movement, Goss Stadium spray, season xwOBA. */

const PITCH_COLORS = {
  FF: "#d64545",
  SI: "#e0a100",
  FC: "#8d5a3c",
  CH: "#3cb371",
  FS: "#6aa84f",
  SL: "#e6d24a",
  SW: "#c77dff",
  CU: "#3db7d8",
  OT: "#8b9aab",
};

const HIT_COLORS = {
  Single: "#f28c28",
  Double: "#7b61d1",
  Triple: "#e0c341",
  "Home Run": "#e05a8c",
};

const GOSS_WALL = [
  [-45, 326],
  [-22.5, 365],
  [-11.25, 402],
  [0, 396],
  [11.25, 402],
  [22.5, 365],
  [45, 326],
];

function pitchColor(code) {
  return PITCH_COLORS[code] || PITCH_COLORS.OT;
}

function drawMovementChart(canvas, chart, averages) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#121820";
  ctx.fillRect(0, 0, width, height);

  const pad = { l: 46, r: 18, t: 28, b: 42 };
  const plotW = width - pad.l - pad.r;
  const plotH = height - pad.t - pad.b;
  const min = -24;
  const max = 24;
  const xOf = (hb) => pad.l + ((hb - min) / (max - min)) * plotW;
  const yOf = (ivb) => pad.t + ((max - ivb) / (max - min)) * plotH;

  ctx.strokeStyle = "#2a3544";
  ctx.lineWidth = 1;
  for (const tick of [-24, -12, 0, 12, 24]) {
    ctx.beginPath();
    ctx.moveTo(xOf(tick), pad.t);
    ctx.lineTo(xOf(tick), pad.t + plotH);
    ctx.moveTo(pad.l, yOf(tick));
    ctx.lineTo(pad.l + plotW, yOf(tick));
    ctx.stroke();
    ctx.fillStyle = "#8b9aab";
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(String(tick) + '"', xOf(tick), pad.t + plotH + 16);
    ctx.textAlign = "right";
    ctx.fillText(String(tick) + '"', pad.l - 6, yOf(tick) + 4);
  }

  ctx.strokeStyle = "#5c6b7c";
  ctx.beginPath();
  ctx.moveTo(xOf(0), pad.t);
  ctx.lineTo(xOf(0), pad.t + plotH);
  ctx.moveTo(pad.l, yOf(0));
  ctx.lineTo(pad.l + plotW, yOf(0));
  ctx.stroke();

  ctx.fillStyle = "#8b9aab";
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("1B  MOVES TOWARD  3B", pad.l, 16);
  ctx.save();
  ctx.translate(14, pad.t + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText("MORE RISE", 0, 0);
  ctx.restore();

  const hand = chart.throws === "Left" ? "Left" : "Right";
  const handAvg = (averages && averages[hand]) || {};
  const used = new Set((chart.summary || []).map((row) => row.avg_group).filter(Boolean));
  for (const group of used) {
    const avg = handAvg[group];
    if (!avg || avg.hb == null || avg.ivb == null) continue;
    const rx = Math.max(8, ((avg.hb_sd || 4) / (max - min)) * plotW);
    const ry = Math.max(8, ((avg.ivb_sd || 4) / (max - min)) * plotH);
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(xOf(avg.hb), yOf(avg.ivb), rx, ry, 0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(180, 196, 214, 0.12)";
    ctx.fill();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "rgba(200, 212, 224, 0.7)";
    ctx.stroke();
    ctx.restore();
  }

  for (const pitch of chart.pitches || []) {
    const hb = pitch[0];
    const ivb = pitch[1];
    if (hb == null || ivb == null) continue;
    if (hb < min - 4 || hb > max + 4 || ivb < min - 4 || ivb > max + 4) continue;
    ctx.beginPath();
    ctx.fillStyle = pitchColor(pitch[2]);
    ctx.globalAlpha = 0.82;
    ctx.arc(xOf(hb), yOf(ivb), 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

function renderMovementLegend(root, summary) {
  const rows = summary || [];
  if (!rows.length) {
    root.innerHTML = "";
    return;
  }
  const heads = rows.map((row) =>
    `<th><span class="swatch" style="background:${pitchColor(row.type)}"></span> ${row.type}</th>`
  ).join("");
  const usage = rows.map((row) => `<td>${row.usage == null ? "—" : row.usage + "%"}</td>`).join("");
  const mph = rows.map((row) => `<td>${row.mph == null ? "—" : row.mph}</td>`).join("");
  root.innerHTML =
    `<table class="pitch-table"><thead><tr><th></th>${heads}</tr></thead>` +
    `<tbody><tr><td>Usage</td>${usage}</tr><tr><td>MPH</td>${mph}</tr></tbody></table>`;
}

function sprayPoint(distance, bearing) {
  const angle = (bearing * Math.PI) / 180;
  return [distance * Math.sin(angle), distance * Math.cos(angle)];
}

function drawSprayChart(canvas, hits) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#121820";
  ctx.fillRect(0, 0, width, height);

  const xMin = -340;
  const xMax = 340;
  const yMin = -40;
  const yMax = 480;
  const pad = 18;
  const scale = Math.min((width - pad * 2) / (xMax - xMin), (height - pad * 2) / (yMax - yMin));
  const originX = width / 2;
  const originY = height - pad - (0 - yMin) * scale;
  const xOf = (xFt) => originX + xFt * scale;
  const yOf = (yFt) => originY - yFt * scale;

  const wall = GOSS_WALL.map(([angle, distance]) => sprayPoint(distance, angle));
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(0));
  wall.forEach(([x, y]) => ctx.lineTo(xOf(x), yOf(y)));
  ctx.closePath();
  ctx.fillStyle = "#1d3b2c";
  ctx.fill();
  ctx.strokeStyle = "#d5dde6";
  ctx.lineWidth = 2;
  ctx.beginPath();
  wall.forEach(([x, y], index) => {
    if (index === 0) ctx.moveTo(xOf(x), yOf(y));
    else ctx.lineTo(xOf(x), yOf(y));
  });
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(0));
  ctx.lineTo(xOf(wall[0][0]), yOf(wall[0][1]));
  ctx.moveTo(xOf(0), yOf(0));
  ctx.lineTo(xOf(wall[wall.length - 1][0]), yOf(wall[wall.length - 1][1]));
  ctx.stroke();

  const base = 90 * Math.sin(Math.PI / 4);
  const second = 90 * Math.SQRT2;
  ctx.strokeStyle = "#c4b2a8";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(0));
  ctx.lineTo(xOf(base), yOf(base));
  ctx.lineTo(xOf(0), yOf(second));
  ctx.lineTo(xOf(-base), yOf(base));
  ctx.closePath();
  ctx.stroke();

  ctx.fillStyle = "#f4f7fb";
  [[0, 0], [base, base], [0, second], [-base, base]].forEach(([x, y]) => {
    ctx.fillRect(xOf(x) - 3, yOf(y) - 3, 6, 6);
  });

  ctx.fillStyle = "#c5d0dc";
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.textAlign = "center";
  GOSS_WALL.forEach(([angle, distance]) => {
    const [x, y] = sprayPoint(distance * 1.08, angle);
    ctx.fillText(`${distance}'`, xOf(x), yOf(y));
  });

  for (const hit of hits || []) {
    const distance = Number(hit[0]);
    const bearing = Number(hit[1]);
    if (!Number.isFinite(distance) || !Number.isFinite(bearing)) continue;
    const [xFt, yFt] = sprayPoint(distance, bearing);
    ctx.beginPath();
    ctx.fillStyle = HIT_COLORS[hit[2]] || "#ffffff";
    ctx.strokeStyle = "#0d1218";
    ctx.lineWidth = 1;
    ctx.arc(xOf(xFt), yOf(yFt), hit[2] === "Home Run" ? 4.6 : 3.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

function drawXwobaChart(canvas, series) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#121820";
  ctx.fillRect(0, 0, width, height);

  const points = (series && series.points) || [];
  const lg = series && series.lg != null ? Number(series.lg) * 1000 : null;
  const values = points.map((point) => Number(point[1]) * 1000);
  if (lg != null) values.push(lg);
  let yMin = 200;
  let yMax = 500;
  if (values.length) {
    yMin = Math.min(yMin, Math.floor(Math.min(...values) / 50) * 50);
    yMax = Math.max(yMax, Math.ceil(Math.max(...values) / 50) * 50);
  }

  const pad = { l: 42, r: 52, t: 18, b: 32 };
  const plotW = width - pad.l - pad.r;
  const plotH = height - pad.t - pad.b;
  const xMin = points.length ? points[0][0] : 6;
  const xMax = points.length ? points[points.length - 1][0] : 6;
  const xOf = (pa) => pad.l + ((pa - xMin) / Math.max(1, xMax - xMin)) * plotW;
  const yOf = (val) => pad.t + ((yMax - val) / (yMax - yMin)) * plotH;

  ctx.font = "11px Segoe UI, sans-serif";
  for (let tick = yMin; tick <= yMax; tick += 100) {
    const y = yOf(tick);
    ctx.strokeStyle = "#3a4656";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + plotW, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#8b9aab";
    ctx.textAlign = "right";
    ctx.fillText(String(tick), pad.l - 6, y + 4);
  }

  if (lg != null) {
    const y = yOf(lg);
    ctx.strokeStyle = "#c5ced8";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + plotW, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#c5ced8";
    ctx.textAlign = "left";
    ctx.fillText("LG AVG", pad.l + plotW + 6, y + 4);
  }

  if (points.length) {
    ctx.strokeStyle = "#e23b3b";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = xOf(point[0]);
      const y = yOf(Number(point[1]) * 1000);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.lineWidth = 1;
  }

  ctx.fillStyle = "#8b9aab";
  ctx.textAlign = "center";
  ctx.fillText(String(xMin), xOf(xMin), height - 10);
  ctx.fillText(String(xMax), xOf(xMax), height - 10);
}
