// One shared deadline. Only timely poses update visibility.
module pose_hand {
  var visible: bool
  var event: str
  var hand: str
  var waited: bool
  var previewed: bool
  var attached: bool
  var published: bool
  action init = all {
    visible' = false, event' = "empty", hand' = "busy",
    waited' = false, previewed' = false, attached' = false, published' = true,
  }
  action frame(p: str, h: str): bool = {
    val valid = p == "person" or p == "empty"
    val pair = visible and p == "person" and h != "disabled" and h != "busy"
    all {
      event' = p, hand' = h,
      visible' = if (valid) p == "person" else visible,
      waited' = pair,
      previewed' = pair,
      published' = valid,
      attached' = (pair and h == "ready"),
    }
  }
  action step = {
    nondet p = Set("person", "empty", "error", "late").oneOf()
    nondet h = Set("ready", "busy", "error", "late", "disabled").oneOf()
    frame(p, h)
  }
  val safety = and {
    previewed == waited,
    previewed implies (visible and published),
    (hand == "disabled" or hand == "busy") implies (not(waited) and not(attached)),
    attached implies (waited and published and visible and hand == "ready"),
    event == "person" implies (published and visible),
    event == "empty" implies (published and not(visible) and not(waited)),
    (event == "late" or event == "error") implies (not(published) and not(waited)),
  }
  run partialTest = init.then(frame("person", "busy")).expect(published and not(waited))
    .then(frame("person", "disabled")).expect(published and visible and not(waited) and not(attached))
    .then(frame("person", "busy")).expect(published and not(waited))
    .then(frame("person", "late")).expect(previewed and published and not(attached))
    .then(frame("person", "error")).expect(published and not(attached))
    .then(frame("late", "ready")).expect(not(published) and visible)
    .then(frame("person", "ready")).expect(attached)
    .then(frame("empty", "ready")).expect(published and not(attached))
}
