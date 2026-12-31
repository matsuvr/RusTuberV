// One bounded wait for a pose already in flight. A notification never
// starts a second wait, even when the hand result is still outstanding.
module pose_handoff {
  var event: str
  var cost: int
  var age: int
  var budget: int

  action init = all {
    event' = "init", cost' = 0, age' = 0, budget' = 0,
  }
  action sample(input: str, estimate: int, elapsed: int): bool = {
    val near = estimate <= elapsed + 2000 and elapsed <= estimate + 2000
    val window = if (elapsed < 14666) 2000 else 16666 - elapsed
    all {
      event' = input, cost' = estimate, age' = elapsed,
      budget' = if (input == "flight" and near and elapsed < 16666) window else 0,
    }
  }
  action step = {
    nondet input = Set("ready", "flight", "same", "absent").oneOf()
    nondet estimate = Set(12000, 16000, 22000).oneOf()
    nondet elapsed = Set(5000, 12000, 14000, 16000, 20000).oneOf()
    sample(input, estimate, elapsed)
  }
  val safety = and {
    budget >= 0, budget <= 2000,
    budget > 0 implies (event == "flight" and budget + age <= 16666),
    (age >= 16666 or event != "flight") implies budget == 0,
  }
  run deadlineTest = init.then(sample("flight", 12000, 12000)).expect(budget == 2000)
    .then(sample("flight", 16000, 16000)).expect(budget == 666)
    .then(sample("ready", 16000, 16000)).expect(budget == 0)
    .then(sample("flight", 22000, 20000)).expect(budget == 0)
}
