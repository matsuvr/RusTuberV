// A forecast concerns a camera image, not a render tick or a late hand result.
module arm_identity {
  var evidence: str
  var event: str
  var wristSwap: bool
  var elbowSwap: bool
  var pending: bool

  action init = all {
    evidence' = "same", event' = "init", pending' = false,
    wristSwap' = false, elbowSwap' = false,
  }
  action camera(kind: str): bool = all {
    evidence' = kind, event' = "camera", pending' = true,
    wristSwap' = (kind == "elbowsAndWrists" or kind == "forearms"),
    elbowSwap' = (kind == "elbowsAndWrists"),
  }
  action tick(hand: bool): bool = all {
    event != "init", hand implies pending,
    evidence' = evidence, event' = if (hand) "complete" else "hold",
    pending' = (pending and not(hand)),
    wristSwap' = wristSwap, elbowSwap' = elbowSwap,
  }
  action step = any {
    camera("same"), camera("overlap"), camera("elbowsAndWrists"),
    camera("forearms"), camera("noForecast"), tick(true), tick(false),
  }
  val safety = and {
    elbowSwap implies wristSwap,
    (evidence == "overlap" or evidence == "noForecast" or evidence == "same") implies not(wristSwap),
    (evidence == "elbowsAndWrists") implies elbowSwap,
    (evidence == "forearms") implies (wristSwap and not(elbowSwap)),
    (event == "complete") implies not(pending),
  }
  run returnTest = init.then(camera("overlap")).then(camera("elbowsAndWrists"))
    .then(tick(false)).then(tick(true)).expect(wristSwap and elbowSwap)
    .then(camera("same")).expect(not(wristSwap))
  run distalTest = init.then(camera("forearms")).then(tick(true))
    .expect(wristSwap and not(elbowSwap)).then(camera("noForecast")).expect(not(wristSwap))
}
