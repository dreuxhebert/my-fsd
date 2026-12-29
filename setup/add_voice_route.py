"""Lets the route change while the car is driving, which jaywalk can't do by itself.

Jaywalk plans the whole route once, before the drive. This adds one order, "redirect", that keeps the route up to the
end of the lane the car is in (or past the junction, when it is too late to stop for it) and plans the rest again.

    python -m setup.add_voice_route          apply
    python -m setup.add_voice_route --undo   put jaywalk back
"""
import sys
from paths import jaywalk_root

FILE = jaywalk_root() / "cities" / "nyc" / "game" / "cab" / "bench.js"
BEFORE_ROUTE = "/* metres along the route, from the last known place; and how far beside it */"
BEFORE_ORDER = "  async order({ id, set }) {"

ROUTE = r"""/* my-fsd: begin */
function redirect({ turns = [], metres = 400, lane = 0 }) {
  const { lanes, graph } = B.traffic, at = { x: 0, y: 0, z: 0, yaw: 0, piece: 0 }, done = route.done;
  const spot = (piece, s) => { at.piece = 0; piece.path.at(s, 0, at); return [at.x, at.z, at.yaw, piece.bend ? 5 : piece.speed]; };
  const beside = piece => lanes.of(piece.edge.index).filter(l => l.dir === piece.dir && l.use === 'car');
  const corner = w => Math.abs(w.turn) > .5 ? Math.sign(w.turn) : 0;
  const turnsTo = (piece, side) => lanes.onward(piece).some(w => corner(w) === side);
  /* the piece we are on; past the junction when it is too close to change our mind */
  let k = route.pieces.findLastIndex(p => p.from <= done); if (k < 0) k = 0;
  const end = i => route.pieces[i].from + route.pieces[i].piece.length;
  while (k + 1 < route.pieces.length && (route.pieces[k].piece.bend || end(k) - done < 6 + car.speed ** 2 / 4)) k++;
  const pieces = route.pieces.slice(0, k + 1), points = route.points.slice(0, Math.min(route.points.length, Math.ceil(end(k)))), wanted = turns.map(t => ({ ...t })), out = { turned: [], lane: 0 };
  let last = pieces[k];
  /* over to a lane beside this one, in 30 m or what there is of it */
  const slide = (entry, to, from) => {
    const old = entry.piece, first = Math.max(Math.ceil(from), Math.ceil(entry.from)), stop = Math.min(points.length, Math.ceil(entry.from + old.length)), room = Math.min(30, stop - first - 8);
    if (room < 12) return false;
    for (let i = first; i < stop; i++) {
      const s = i - entry.from, u = Math.min(1, (i - first) / room), w = u * u * (3 - 2 * u), a = spot(old, s), b = spot(to, clamp(to.length - old.length + s, 0, to.length));
      const across = Math.hypot(b[0] - a[0], b[1] - a[1]), way = Math.sign((b[0] - a[0]) * Math.cos(a[2]) + (b[1] - a[1]) * Math.sin(a[2]));
      points[i] = [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + way * Math.atan(across * 6 * u * (1 - u) / room), a[3]];
    }
    entry.from += old.length - to.length; entry.piece = to; return true;      // both lanes end at the same place
  };
  if (lane && !last.piece.bend) {
    const to = beside(last.piece).find(l => l.rank === last.piece.rank - lane);      // rank 0 is the right lane
    if (to && slide(last = pieces[k] = { ...last }, to, Math.max(done + 4, last.from + 2))) out.lane = lane;
  }
  let start = Math.max(done + 4, last.from + 2), skipped = null;
  while (points.length < done + metres + 90) {
    let side = { left: -1, right: 1 }[wanted[0]?.turn] ?? 0;
    if (side && !last.piece.bend) {
      const able = beside(last.piece).filter(l => turnsTo(l, side));
      if (able.length && wanted[0].skip) { wanted[0].skip--; side = 0; skipped = last; }
      /* get into a lane that turns, one lane at a time */
      while (side && able.length && !able.includes(last.piece)) {
        const goal = able.reduce((a, b) => Math.abs(b.rank - last.piece.rank) < Math.abs(a.rank - last.piece.rank) ? b : a);
        const to = beside(last.piece).find(l => l.rank === last.piece.rank + Math.sign(goal.rank - last.piece.rank));
        if (!to || !slide(last = pieces[pieces.length - 1] = { ...last }, to, start)) break;
        start += 35;
      }
    }
    let next = last.piece.after;
    if (!last.piece.bend) {
      const ways = lanes.onward(last.piece), choice = ways.filter(w => corner(w) === side); if (!ways.length) break;
      if (wanted.length && last !== skipped && choice.length && (side || ways.some(w => corner(w)))) out.turned.push({ turn: wanted.shift().turn, in: Math.round(end2(last) - done) });
      next = (choice.length ? choice : ways).reduce((a, b) => Math.abs(b.turn) < Math.abs(a.turn) ? b : a);
    }
    last = { piece: next, from: end2(last) }; pieces.push(last); start = last.from + 2;
    for (let i = points.length; i < end2(last); i++) points.push(spot(next, i - last.from));
  }
  function end2(p) { return p.from + p.piece.length; }
  for (const p of pieces.slice(k)) if (!p.piece.bend) {
    const node = graph.nodes[p.piece.to], old = p.light; p.light = undefined;
    if (node.signal) p.light = { at: p.from + p.piece.stop, end: end2(p), node: p.piece.to, edge: p.piece.edge.index, passed: old?.passed };
  }
  route.pieces = pieces; route.points = points; route.length = Math.min(done + metres, points.length - 2);
  return { ...out, missed: wanted.map(w => w.turn), length: route.length };
}
/* my-fsd: end */
"""
ORDER = "  async redirect(o) { return redirect(o); },      // my-fsd\n"


def change(undo=False, file=FILE):
    text = file.read_bytes().decode()
    line = "\r\n" if "\r\n" in text else "\n"            # git on Windows may have changed the line ends
    route, order = ROUTE.replace("\n", line), ORDER.replace("\n", line)
    if undo:
        if route not in text:
            return "nothing to undo"
        file.write_bytes(text.replace(route, "").replace(order, "").encode())
        return "undone"
    if "my-fsd: begin" in text:
        if route in text:
            return "already done"
        head, rest = text.split("/* my-fsd: begin */", 1)     # an older version of this
        text = (head + rest.split("/* my-fsd: end */" + line, 1)[1]).replace(order, "")
    if text.count(BEFORE_ROUTE) != 1 or text.count(BEFORE_ORDER) != 1:
        raise SystemExit("bench.js is not the version this was written for. Nothing changed.")
    file.write_bytes(text.replace(BEFORE_ROUTE, route + BEFORE_ROUTE).replace(BEFORE_ORDER, order + BEFORE_ORDER).encode())
    return "done"


if __name__ == "__main__":
    print(change("--undo" in sys.argv))
