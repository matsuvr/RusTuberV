module camera_pointer {
  var event: str
  var held: bool
  var moved: bool

  action init = all { event' = "init", held' = false, moved' = false }

  action take(op: str): bool = all {
    event' = op,
    held' = if (op == "press") true else if (op == "release") false else held,
    moved' = (held and op == "cursor"),
  }

  action step = {
    nondet op = Set("press", "release", "cursor", "device", "secondary", "reenter").oneOf()
    take(op)
  }

  val safety = moved == (held and event == "cursor")

  run dragTest = init
    .then(take("cursor")).expect(not(moved))
    .then(take("press")).expect(not(moved))
    .then(take("device")).expect(not(moved))
    .then(take("secondary")).expect(not(moved))
    .then(take("reenter")).expect(not(moved))
    .then(take("cursor")).expect(moved)
    .then(take("release")).expect(not(held))
    .then(take("cursor")).expect(not(moved))
}
