// Two independently occluded digits of an otherwise visible hand.
// One render tick is 50 ms; the default loss hold is three ticks.
module finger_observation {
  type Digit = { visible: bool, age: int }
  var index: Digit
  var thumb: Digit
  var fresh: bool
  var indexTarget: str
  var thumbTarget: str
  pure val seen = { visible: true, age: 0 }
  action init = all {
    index' = seen, thumb' = seen, fresh' = true,
    indexTarget' = "observe", thumbTarget' = "observe",
  }
  pure def advance(old: Digit, visible: bool, publish: bool): Digit =
    if (publish and visible) seen
    else { visible: visible, age: if (old.age < 4) old.age + 1 else 4 }
  pure def target(d: Digit): str =
    if (d.visible) "observe" else if (d.age <= 3) "hold" else "relax"
  action tick(publish: bool, i: bool, t: bool): bool = {
    val nextIndex = advance(index, i, publish)
    val nextThumb = advance(thumb, t, publish)
    all {
      not(publish) implies (i == index.visible and t == thumb.visible),
      index' = nextIndex, thumb' = nextThumb, fresh' = publish,
      indexTarget' = target(nextIndex), thumbTarget' = target(nextThumb),
    }
  }
  action step = any {
    tick(false, index.visible, thumb.visible),
    { nondet i = Bool.oneOf()
      nondet t = Bool.oneOf()
      tick(true, i, t) }
  }
  val safety = and {
    (fresh and index.visible) implies index.age == 0,
    (fresh and thumb.visible) implies thumb.age == 0,
    (indexTarget == "observe") == index.visible,
    (thumbTarget == "observe") == thumb.visible,
    (indexTarget == "hold") == (not(index.visible) and index.age <= 3),
    (thumbTarget == "hold") == (not(thumb.visible) and thumb.age <= 3),
    (not(index.visible) and index.age > 3) implies indexTarget == "relax",
    (not(thumb.visible) and thumb.age > 3) implies thumbTarget == "relax",
  }
  run independentLossTest = init.then(tick(true, false, true))
    .then(tick(false, false, true)).then(tick(false, false, true))
    .expect(indexTarget == "hold" and thumbTarget == "observe")
    .then(tick(false, false, true)).expect(indexTarget == "relax")
    .then(tick(true, true, false)).expect(indexTarget == "observe" and thumbTarget == "relax")
  run staggeredLossTest = init.then(tick(true, false, true)).then(tick(true, false, false))
    .then(tick(false, false, false)).then(tick(false, false, false))
    .expect(indexTarget == "relax" and thumbTarget == "hold")
    .then(tick(true, false, true)).expect(thumbTarget == "observe")
}
