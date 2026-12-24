"""Robot Lab · islands: following any command stays worth practising, and the robots go where the work is (2026-12-05,
after run 1493). Loaded by rl_fixes2 after rl_loco.

1. What went wrong: go2-islands-cmd (continuing from go2-walk) unlearned walking back and sideways: asked to, it stood
   still (0% followed, on both physics). The robots on random commands start at an island's foot, where stepping back or
   aside on uneven ground risks a fall (-100), while standing still keeps most of the tracking reward (exp(-err^2/std^2)
   with std 0.5: 78% for a 0.25 m/s sideways command, 53% for 0.4 m/s back). And island_levels never moved those robots
   to an easier row unless they fell, so standing still cost them nothing.
   Now a robot on random commands that followed them less than follow_down (0.5) of its counted time (at least
   FOLLOW_MIN_S of it), and did not fall, also moves to an easier row: the robots that will not step back or aside on a
   row practise it lower down, where it is safe, as Isaac Lab's terrain levels move down robots that did not do what
   they were asked. Robots sent toward their goal are judged as before.

2. Where the robots train: in run 1493 the ramps and the flat island reached their hardest rows in an hour while the
   stair islands stayed at rows 2.7 to 4.6 of 10, with the same number of robots on each. Now at each reset a share
   (rebalance, 0.3) of the robots ending an attempt are moved to another island, drawn with a weight that grows with how
   far that island's robots are from its hardest row ((rows - mean row)^3, so an island already climbed is drawn
   rarely), on that island's mean row (not below it: run 1523's first try put them a row below, which held every island
   near row 1). The islands that lag get more of the training.

3. Robots on random commands also move UP a row when they followed their commands at least follow_up (0.8) of their
   counted time without falling, so they climb with the others instead of only ever moving down.
"""
import rl_loco as L
import rl_terms as T

FOLLOW_MIN_S = 2.0       # seconds of counted following an attempt needs before its share is judged

_spec = T.CATALOG["curriculum"]["island_levels"]
_spec["params"] = dict(_spec["params"], follow_down=(0.5, "", "robots on random commands that followed less than this share of the time: an easier row"),
                       rebalance=(0.3, "", "the share of robots ending an attempt that are moved to the islands that lag (0: none)"),
                       follow_up=(0.8, "", "robots on random commands that followed at least this share of the time without falling: a harder row"))
_spec["doc"] = _spec["doc"] + " Robots on random commands that do not follow them move down too; a share of the robots are moved to the islands that lag."

_on0 = L.IslandLevels.on_reset


def _p(self, k, d):
    try:
        return float(self.p.get(k, d)) if isinstance(self.p, dict) else d
    except (TypeError, ValueError):
        return d


def _on_reset(self, idx):
    import torch
    e = self.e
    poor, good, sel = None, None, None
    try:
        if e.train and idx.numel() and e.mem.get("goal") is not None and getattr(e, "follow_n", None) is not None:
            sel = idx[e.steps[idx] > 0]
            if sel.numel():
                tw = getattr(e, "toward", None)
                rnd = ~tw[sel] if tw is not None else torch.zeros(sel.numel(), dtype=torch.bool, device=e.dev)
                fell = e.failed_now[sel]
                n_ = e.follow_n[sel]
                share = e.follow_ok[sel] / n_.clamp(min=1.0)
                judged = rnd & ~fell & (n_ * e.ctrl_dt >= FOLLOW_MIN_S)
                poor = judged & (share < _p(self, "follow_down", 0.5))
                good = judged & (share >= _p(self, "follow_up", 0.8))
    except Exception:      # noqa: BLE001   (the rows as before)
        poor = None
    _on0(self, idx)
    T_ = e.terrain
    if poor is not None and bool(poor.any()):
        ids = sel[poor]
        T_.row[ids] = (T_.row[ids] - 1).clamp(min=0)
        if not getattr(self, "_follow_said", False):
            self._follow_said = True
            e.log("Islands: robots on random commands that follow them less than half the time move to an easier row.")
    if good is not None and bool(good.any()):            # (and up, when they follow on this row without falling)
        ids = sel[good]
        T_.row[ids] = (T_.row[ids] + 1).clamp(max=int(T_.L["rows"]) - 1)
    try:
        if sel is None and e.train and idx.numel():
            sel = idx[e.steps[idx] > 0]
        _rebalance(self, sel)
    except Exception as ex:      # noqa: BLE001   (the islands as they were)
        if not getattr(self, "_reb_warned", False):
            self._reb_warned = True
            e.log("Islands: moving robots to the islands that lag failed (%s); they stay where they are." % ex)


def _rebalance(self, sel):
    import torch
    e = self.e
    share = _p(self, "rebalance", 0.3)
    if sel is None or sel.numel() == 0 or share <= 0 or not e.train:
        return
    T_ = e.terrain
    lanes = T_.L.get("course_lane") or []
    nc, rows = len(lanes), int(T_.L["rows"])
    if nc < 2:
        return
    pick = sel[torch.rand(sel.numel(), device=e.dev, generator=e.g) < share]
    if pick.numel() == 0:
        return
    cc = T_.col.long()
    cnt = torch.zeros(nc, device=e.dev).index_add_(0, cc, torch.ones_like(T_.row, dtype=torch.float32)).clamp(min=1)
    mean = torch.zeros(nc, device=e.dev).index_add_(0, cc, T_.row.float()) / cnt
    w = (rows - mean).clamp(min=0.25) ** 3
    col = torch.multinomial(w / w.sum(), pick.numel(), replacement=True, generator=e.g)
    T_.col[pick] = col.to(T_.col.dtype)
    T_.row[pick] = mean[col].round().long().clamp(min=0, max=rows - 1).to(T_.row.dtype)      # (at that island's level)
    if not getattr(self, "_reb_said", False):
        self._reb_said = True
        e.log("Islands: %.0f%% of the robots ending an attempt go to the islands that lag (the further an island's robots are from its "
              "hardest row, the more of them it gets)." % (100 * share))


L.IslandLevels.on_reset = _on_reset
