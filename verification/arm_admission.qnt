// Clearance is relative to the collision buffer. Joint is the signed margin
// to the anatomical ROM itself: any negative value is outside the domain.
module arm_admission {
  var clearance: int
  var joint: int
  var candidate: int
  var displayed: int
  var admitted: bool
  var retained: bool
  action init = all {
    clearance' = -1, joint' = -1, candidate' = 0, displayed' = 0, admitted' = false, retained' = true,
  }
  action sample(c: int, j: int, pose: int): bool = {
    // Candidate 3 combines maximum flexion and deviation on the same wrist.
    // Candidate 4 exceeds shoulder-relative twist with legal globe angles.
    val ok = c >= 0 and j >= 0 and pose <= 2
    val output = if (ok) pose else displayed
    all {
      clearance' = c, joint' = j, candidate' = pose, admitted' = ok, displayed' = output,
      retained' = (not(ok) implies output == displayed),
    }
  }
  action step = {
    nondet c = (-1).to(1).oneOf()
    nondet j = (-1).to(1).oneOf()
    nondet pose = Set(1, 2, 3, 4).oneOf()
    sample(c, j, pose)
  }
  val safety = retained and displayed <= 2 and (admitted implies (displayed == candidate and clearance >= 0 and joint >= 0))
  run boundaryTest = init.then(sample(0, 0, 1)).expect(admitted)
    .then(sample(1, 1, 3)).expect(not(admitted) and displayed == 1)
    .then(sample(1, 1, 4)).expect(not(admitted) and displayed == 1)
    .then(sample(-1, 1, 2)).expect(not(admitted) and displayed == 1)
    .then(sample(1, -1, 2)).expect(not(admitted) and displayed == 1)
}
