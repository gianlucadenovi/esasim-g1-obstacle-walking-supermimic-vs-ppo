"""Robot Lab · islands: routes that turn (2026-12-05). Loaded by rl_fixes2, after rl_course and rl_loco.

An island's start and end pair may pass points on the way: "ab": [[ax, ay, x1, y1, ..., bx, by]] (an even count of
numbers, at least four; four is the straight pair, as before). A robot sent toward its goal is steered to the first
point on the way, then the next (each passed within PASS_M), then to the end; one going down the island (B to A) takes
them the other way round, and starts facing its first point. The goal stays the end: arriving, the at_goal condition and
the islands' rows are judged there, and the share of the way (an easier row below down_share) is measured along the
route. The training view's arrows show the command toward the point it is steered to.

Why: the L stairs. Their top is round a corner, and a robot steered straight at it walked beside the first flight into
the side of the landing and the second flight (1.35 m of concrete); one sent down from the top was steered straight off
its 1.35 m edge. The L stairs' route is start -> the landing's middle -> the top.
"""
import rl_course as C
import rl_env
import rl_loco  # noqa: F401  (its steer is the one wrapped here)

E = rl_env.RobotEnv
PASS_M = 0.5        # a point on the way counts as passed within this (m); the goal's own radius is 0.4


def _routes(e):
    """the islands' routes: points (columns, pairs, M, 2) in the tile's frame, their count (columns, pairs), the pairs per
    column (columns,)"""
    import torch
    got = e.mem.get("island_routes")
    if got is not None:
        return got
    T_ = e.terrain
    lanes = T_.L.get("course_lane") or []
    abl = T_.L.get("course_ab") or []
    mxp = max([1] + [len(p) for p in abl])
    M = max([2] + [len(r) // 2 for ps in abl for r in ps])
    R = torch.zeros(len(lanes), mxp, M, 2, device=e.dev)
    Np = torch.full((len(lanes), mxp), 2, dtype=torch.long, device=e.dev)
    cnt = torch.ones(len(lanes), dtype=torch.long, device=e.dev)
    for ci, ln in enumerate(lanes):
        pairs = abl[ln] if 0 <= ln < len(abl) else []
        if not pairs:
            pairs = [[-3.0, 0.0, 3.0, 0.0]]
        for j, p in enumerate(pairs[:mxp]):
            pts = [(float(p[2 * i]), float(p[2 * i + 1])) for i in range(len(p) // 2)]
            if len(pts) < 2:
                pts = [(-3.0, 0.0), (3.0, 0.0)]
            R[ci, j, :len(pts)] = torch.tensor(pts, device=e.dev)
            Np[ci, j] = len(pts)
        cnt[ci] = min(len(pairs), mxp)
    e.mem["island_routes"] = (R, Np, cnt, M)
    return e.mem["island_routes"]


def _route_state(e, M):
    import torch
    rt = e.mem.get("route")
    if rt is None or rt["pts"].shape[1] != M:
        rt = e.mem["route"] = {"pts": torch.zeros(e.n, M, 2, device=e.dev), "cnt": torch.zeros(e.n, dtype=torch.long, device=e.dev),
                               "k": torch.ones(e.n, dtype=torch.long, device=e.dev)}
    return rt


def _island_start(e, idx, o, lanes, abl):
    """as rl_course's: one of the island's pairs at random, UP_SHARE of them going up, the start a little moved and
    turned (in training); with its route kept for steering. In a test the first pair, going up, the goal where it stands"""
    import torch
    st = e.mem["goal"]
    T_ = e.terrain
    R, Np, cnt, M = _routes(e)
    rt = _route_state(e, M)
    k = idx.numel()
    col = T_.col[idx]
    if e.train:
        j = (torch.rand(k, device=e.dev, generator=e.g) * cnt[col].float()).long().clamp(max=R.shape[1] - 1)
        swap = torch.rand(k, device=e.dev, generator=e.g) >= C.UP_SHARE
    else:
        j = torch.zeros(k, dtype=torch.long, device=e.dev)
        swap = torch.zeros(k, dtype=torch.bool, device=e.dev)
    st["down"][idx] = swap
    pts, npt = R[col, j], Np[col, j]                       # (k, M, 2), (k,)
    ar = torch.arange(M, device=e.dev)[None, :].expand(k, M)
    order = torch.where(swap[:, None], (npt[:, None] - 1 - ar).clamp(min=0), ar)
    pts = torch.gather(pts, 1, order[:, :, None].expand(k, M, 2))
    w = pts + o[:, None, 0:2]                              # (in the world)
    rows = torch.arange(k, device=e.dev)
    a, b, first = w[:, 0], w[rows, npt - 1], w[:, 1]
    jit = e.U(k, -0.25, 0.25, 2) if e.train else torch.zeros(k, 2, device=e.dev)
    ax, ay = a[:, 0] + jit[:, 0], a[:, 1] + jit[:, 1]
    e.start_q[idx, 0] = ax
    e.start_q[idx, 1] = ay
    e.start_q[idx, 2] = e.q0[2] + T_.height_at(ax, ay)
    face = torch.atan2(first[:, 1] - ay, first[:, 0] - ax) + (e.U(k, -0.8, 0.8) if e.train else 0.0)
    z = torch.zeros_like(face)
    e.start_q[idx, 3:7] = torch.stack([torch.cos(face / 2), z, z, torch.sin(face / 2)], -1)
    st["xy"][idx] = b if e.train else torch.stack([ax, ay], -1)
    rt["pts"][idx] = w
    rt["cnt"][idx] = npt if e.train else torch.zeros_like(npt)     # (no route in a test: the goal is where it stands)
    rt["k"][idx] = 1


C._island_start = _island_start


def _active(e):
    rt = e.mem.get("route")
    return rt is not None and e.mem.get("goal") is not None and bool((rt["cnt"] > 2).any())


def _target(e):
    """the point each robot is steered to now (n, 2): the next point of its route (passed within PASS_M), else its goal"""
    import torch
    rt, st = e.mem["route"], e.mem["goal"]
    M = rt["pts"].shape[1]
    rows = torch.arange(e.n, device=e.dev)
    pos = e.base_pos()[:, 0:2]
    for _ in range(M):
        kk = rt["k"].clamp(max=M - 1)
        adv = (rt["k"] < rt["cnt"] - 1) & ((rt["pts"][rows, kk] - pos).norm(dim=-1) < PASS_M)
        if not bool(adv.any()):
            break
        rt["k"] = rt["k"] + adv.long()
    tgt = rt["pts"][rows, rt["k"].clamp(max=M - 1)]
    return torch.where((rt["cnt"] > 2)[:, None], tgt, st["xy"])


def _remaining(e, tgt):
    """how far each robot still has to go along its route (m): to the point it is steered to, then the rest"""
    import torch
    rt = e.mem["route"]
    M = rt["pts"].shape[1]
    d = (tgt - e.base_pos()[:, 0:2]).norm(dim=-1)
    seg = (rt["pts"][:, 1:] - rt["pts"][:, :-1]).norm(dim=-1)                # (n, M-1)
    i = torch.arange(M - 1, device=e.dev)[None, :]
    keep = (i >= rt["k"][:, None]) & (i < (rt["cnt"] - 1)[:, None])
    return d + (seg * keep).sum(-1)


_steer0 = E.steer


def _steer(self):
    """robots sent toward their goal: steered to the next point of their route (the command law is rl_loco's)"""
    if not _active(self):
        return _steer0(self)
    st = self.mem["goal"]
    keep = st["xy"]
    st["xy"] = _target(self)
    try:
        _steer0(self)
    finally:
        st["xy"] = keep


E.steer = _steer
_tick0 = C.goal_tick


def _goal_tick(e):
    """the goal's distance measured along the route (so the share of the way and the rows are fair to an island that
    turns); a policy steered by its goal is steered to the next point of its route"""
    import torch
    st = C.goal_state(e)
    if st["tick"] == e.tick or not _active(e):
        return _tick0(e)
    rt = e.mem["route"]
    has = rt["cnt"] > 2
    prev, before = st["d"].clone(), st["reached"].clone()
    tgt = _target(e)
    keep = st["xy"]
    st["xy"] = tgt
    try:
        _tick0(e)
    finally:
        st["xy"] = keep
    d = torch.where(has, _remaining(e, tgt), st["d"])
    first = e.steps <= 1
    st["last"] = torch.where(has, torch.where(first, d, prev), st["last"])
    st["d0"] = torch.where(has & first, d.clamp(min=0.1), st["d0"])
    st["d"] = d
    st["reached"] = torch.where(has, before | (d < st["radius"]), st["reached"])
    return st


C.goal_tick = _goal_tick
