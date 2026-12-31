// Position can be observed without finger landmarks. Held render ticks do
// not supply another camera observation to the hysteresis counters.
module arm_observation {
  var source: str
  var upperOnly: bool
  var fresh: bool
  var held: int
  var adopted: bool
  var returned: bool
  var good: int
  var bad: int
  action init = all {
    upperOnly' = false, source' = "overlap", fresh' = false, held' = 2, adopted' = false,
    returned' = false, good' = 0, bad' = 0,
  }
  action observe(s: str): bool = {
    // A fold in the image alone is not an impossible 3D elbow.
    val supported = s == "visibleAgain" or s == "partialElbow" or s == "hand" or s == "separate" or s == "foreshortened" or s == "preview"
    val needed = if (returned) 2 else 4
    val band = s == "visibleAgain" and not(returned)
    val hits = if (band) good else if (not(supported)) 0 else if (good < needed) good + 1 else needed
    val misses = if (band) bad else if (supported) 0 else if (bad < 6) bad + 1 else 6
    all {
      // In these fixtures the upper arm is visible and only the wrist
      // is unusable. It may steer a previously calibrated arm.
      upperOnly' = (s == "overlap" or s == "outside" or s == "folded"),
      source' = s, fresh' = true, held' = 0,
      good' = hits, bad' = misses,
      adopted' = (hits == needed or (adopted and misses < 6)),
      returned' = (returned or (adopted and misses == 6)),
    }
  }
  action hold = all {
    upperOnly' = (upperOnly and held == 0),
    source' = source, fresh' = false, held' = if (held < 2) held + 1 else 2,
    good' = good, bad' = bad,
    adopted' = adopted, returned' = returned,
  }
  // On a visible arm, the hand result completes the same observation.
  action complete = all {
    upperOnly' = false, source == "preview", source' = "hand", fresh' = false, held' = if (held < 2) held + 1 else 2,
    good' = good, bad' = bad, adopted' = adopted, returned' = returned,
  }
  action step = any {
    complete, observe("preview"),
    hold, observe("hand"), observe("partialElbow"), observe("separate"), observe("foreshortened"), observe("overlap"),
    observe("outside"), observe("hiddenElbow"), observe("folded"), observe("visibleAgain"),
  }
  val safety = and {
    held >= 0 and held <= 2,
    fresh implies held == 0,
    upperOnly implies (held < 2 and good == 0),
    good == 0 or bad == 0,
    (bad == 6) implies not(adopted),
    (good == 4 or (returned and good == 2)) implies adopted,
    (good > 0) implies (source == "visibleAgain" or source == "partialElbow" or source == "hand" or source == "separate" or source == "foreshortened" or source == "preview"),
  }
  run previewTest = init.then(observe("preview")).then(hold).then(complete)
    .expect(held == 2 and good == 1 and not(adopted)).then(hold).expect(good == 1)
  run positionTest = init.then(observe("separate")).then(observe("hand"))
    .then(hold).then(observe("separate")).expect(not(adopted))
    .then(observe("separate")).expect(adopted)
    .then(observe("separate")).then(observe("separate")).then(observe("separate"))
    .then(observe("foreshortened")).expect(adopted and bad == 0)
    .then(observe("outside")).then(observe("hiddenElbow")).then(observe("overlap"))
    .then(hold).then(observe("overlap")).then(observe("overlap")).expect(adopted)
    .then(observe("overlap")).expect(not(adopted) and upperOnly)
    .then(hold).expect(upperOnly).then(hold).expect(not(upperOnly))
    .then(observe("separate")).then(hold).expect(not(adopted))
    .then(observe("separate")).expect(adopted)
  run reentryTest = init.then(observe("visibleAgain")).expect(good == 0)
    .then(observe("hand")).then(observe("hand")).then(observe("hand")).then(observe("hand"))
    .then(observe("overlap")).then(observe("overlap")).then(observe("overlap"))
    .then(observe("overlap")).then(observe("overlap")).then(observe("overlap"))
    .then(observe("visibleAgain")).then(hold).expect(not(adopted) and good == 1)
    .then(observe("visibleAgain")).expect(adopted)
  run partialTest = init.then(observe("partialElbow")).expect(good == 1)
    .then(observe("hiddenElbow")).expect(good == 0 and bad == 1)
  run foldedTest = init.then(observe("separate")).then(observe("folded"))
    .then(hold).expect(good == 0 and bad == 1 and not(adopted))
}
