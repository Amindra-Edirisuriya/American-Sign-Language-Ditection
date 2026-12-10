// MediaPipe hand connections and a drawing helper (coordinates are normalised 0..1).
export const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const FINGER = i => (i === 0 ? 5 : Math.floor((i - 1) / 4));
const COLORS = ['#f2994a', '#5b8def', '#34c47c', '#b07cf0', '#f06b6b', '#ffffff'];

export function drawHand(ctx, points, width, height, { line = 4, radius = 5 } = {}) {
  ctx.clearRect(0, 0, width, height);
  if (!points) return;
  ctx.lineCap = 'round';
  ctx.lineWidth = line;
  for (const [a, b] of CONNECTIONS) {
    ctx.strokeStyle = COLORS[FINGER(b)];
    ctx.beginPath();
    ctx.moveTo(points[a].x * width, points[a].y * height);
    ctx.lineTo(points[b].x * width, points[b].y * height);
    ctx.stroke();
  }
  for (let i = 0; i < points.length; i++) {
    ctx.fillStyle = COLORS[FINGER(i)];
    ctx.strokeStyle = '#0d1020';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(points[i].x * width, points[i].y * height, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}
