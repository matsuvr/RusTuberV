// A +Y strand predicts +X. An X-axis hinge projects it before collision,
// and projects each push-out before the next collider sees the tail.
module spring_bone_limit {
  var limitJoint: str
  var colliders: int
  var direction: str
  var published: str
  var nextHead: str

  action init = all {
    limitJoint' = "none", colliders' = 0, direction' = "free", published' = "free", nextHead' = "free",
  }

  action frame(joint: str, count: int): bool = {
    val predicted = if (joint == "head") "rest" else "free"
    val afterFirst = if (count >= 1 and predicted == "rest") "first" else predicted
    val afterSecond = if (count == 2 and afterFirst == "first") "second" else afterFirst
    all {
      limitJoint' = joint, colliders' = count, direction' = afterSecond,
      published' = afterSecond, nextHead' = afterSecond,
    }
  }

  action step = {
    nondet joint = Set("none", "head", "tail").oneOf()
    nondet count = 0.to(2).oneOf()
    frame(joint, count)
  }

  val safety = and {
    published == direction, nextHead == published,
    limitJoint != "head" implies direction == "free",
    limitJoint == "head" implies direction != "free",
    direction == "second" implies colliders == 2,
  }

  run projectionTest = init.then(frame("tail", 2)).expect(direction == "free")
    .then(frame("head", 0)).expect(direction == "rest")
    .then(frame("head", 1)).expect(direction == "first")
    .then(frame("head", 2)).expect(direction == "second" and published == "second")
    .then(frame("none", 2)).expect(direction == "free")
}
