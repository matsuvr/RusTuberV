// Camera trajectories can change on a display tick. A live suffix is
// replaceable, a profile ease or an outstanding worker is not.
module arm_cadence {
  var elapsed: int
  var fresh: bool
  var tracking: bool
  var due: bool
  var slot: str
  var redirected: bool
  var sameTick: bool
  // Age of the displayed joint sample in render ticks. A preview cannot
  // restart coasting or turn one missing image into two velocity updates.
  var seen: bool
  var gap: int
  var ageTicks: int
  var correcting: bool
  action init = all {
    seen' = false, gap' = 0, ageTicks' = 0, correcting' = false,
    elapsed' = 0, fresh' = false, tracking' = false, due' = false,
    slot' = "busy", redirected' = false, sameTick' = false,
  }
  action tick(newFrame: bool, wrist: bool, window: str, observed: bool): bool = {
    val ticks = if (ageTicks < 4) ageTicks + 1 else 4
    val advance = gap < 3 and (newFrame or gap == 0 or ticks >= 2)
    val age = if (due) 1 else elapsed + 1
    val launch = newFrame or wrist or age >= 2
    val replace = window == "live" and newFrame and wrist
    all {
      seen' = observed,
      correcting' = (wrist and observed and (gap > 0 or (correcting and not(newFrame)))),
      gap' = if (not(wrist) or observed) 0 else if (advance) gap + 1 else gap,
      ageTicks' = if (not(wrist) or (observed and (newFrame or gap > 0)) or (not(observed) and (advance or newFrame))) 0 else ticks,
      elapsed' = age, fresh' = newFrame, tracking' = wrist,
      due' = launch, slot' = window, redirected' = replace,
      sameTick' = (launch and wrist and (window == "ready" or replace)),
    }
  }
  action step = {
    nondet arrived = Bool.oneOf()
    nondet wrist = Bool.oneOf()
    nondet window = Set("busy", "spent", "late", "live", "ready").oneOf()
    nondet observed = Bool.oneOf()
    tick(arrived, wrist, window, observed)
  }
  val safety = and {
    gap >= 0 and gap <= 3,
    correcting implies (tracking and seen and gap == 0),
    (gap > 0) == (tracking and not(seen)),
    fresh implies due,
    tracking implies due,
    (not(fresh) and not(tracking) and elapsed < 2) implies not(due),
    elapsed >= 2 implies due,
    elapsed <= 2,
    redirected implies (slot == "live" and fresh and tracking and sameTick),
    sameTick implies (due and tracking and (slot == "ready" or redirected)),
    (due and tracking and slot == "ready") implies sameTick,
  }
  run jitterTest = init.then(tick(true, true, "late", true)).expect(not(sameTick))
    .then(tick(false, true, "busy", true)).then(tick(false, true, "ready", true)).expect(sameTick)
  run heldTest = init.then(tick(false, false, "busy", true)).expect(not(due))
    .then(tick(false, false, "ready", true)).expect(due and not(sameTick))
  run segmentTest = init.then(tick(false, true, "live", true)).expect(not(redirected))
    .then(tick(true, true, "live", true)).expect(redirected and sameTick)
    .then(tick(true, true, "busy", true)).expect(not(redirected) and not(sameTick))
  run coastTest = init.then(tick(true, true, "live", true))
    .then(tick(true, true, "live", false)).expect(gap == 1)
    .then(tick(false, true, "live", false)).expect(gap == 1)
    .then(tick(false, true, "live", false)).expect(gap == 2)
    .then(tick(true, true, "live", false)).expect(gap == 3)
    .then(tick(false, true, "live", false)).expect(ageTicks == 1)
    .then(tick(true, true, "live", false)).expect(ageTicks == 0 and gap == 3)
    .then(tick(true, true, "live", true)).expect(gap == 0 and correcting)
    .then(tick(false, true, "live", true)).expect(correcting)
    .then(tick(true, true, "live", true)).expect(not(correcting))
  run completionTest = init.then(tick(true, true, "live", false))
    .then(tick(false, true, "live", true)).expect(correcting)
    .then(tick(false, true, "live", true)).expect(correcting)
    .then(tick(true, true, "live", true)).expect(not(correcting))
}
