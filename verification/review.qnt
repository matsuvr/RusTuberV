// Interactive VRM import. Callback IDs represent the current request or any
// superseded one, including an earlier review of the very same path.
module review {
  var phase: str
  var file: int
  // A can be edited in place (contents 1 or 2). B has distinct contents 3.
  var contentsA: int
  var reviewed: int
  var imported: int
  var checked: bool
  var event: str
  var authorized: bool
  action init = all {
    contentsA' = 1, reviewed' = 0, imported' = 0,
    phase' = "Idle", file' = 0, checked' = false, event' = "init", authorized' = true,
  }
  action take(op: str): bool = {
    val choose = op == "chooseA" or op == "chooseB"
    val confirm = op == "confirm" and phase == "Review" and checked
    val cancel = op == "cancel" or op == "unload"
    val contents = if (file == 1) contentsA else 3
    val readReview = op == "complete" and phase == "Reading"
    val readImport = op == "readImport" and phase == "Importing"
    val after =
      if (choose) "Reading"
      else if (cancel) "Idle"
      else if (readReview) "Review"
      else if (op == "error" and phase == "Reading") "Failed"
      else if (readImport) (if (contents == reviewed) "Loaded" else "Failed")
      else if (confirm) "Importing"
      else phase
    val nextFile = if (choose) { if (op == "chooseA") 1 else 2 } else if (cancel) 0 else file
    val nextContentsA = if (op == "editA") 3 - contentsA else contentsA
    val nextReviewed = if (readReview) contents else if (cancel or choose) 0 else reviewed
    val nextImported = if (readImport and contents == reviewed) contents else if (cancel or choose) 0 else imported
    val nextChecked = after == "Review" and (op == "check" or (checked and op != "uncheck"))
    all {
      contentsA' = nextContentsA, reviewed' = nextReviewed, imported' = nextImported,
      phase' = after, event' = op,
      file' = nextFile, checked' = nextChecked,
      authorized' = and {
        (after == "Importing" and phase != after) implies (phase == "Review" and checked and op == "confirm"),
        // A superseded callback cannot change the current review or its consent.
        op == "stale" implies (after == phase and nextChecked == checked and nextFile == file
          and nextContentsA == contentsA and nextReviewed == reviewed and nextImported == imported),
        (choose or cancel) implies (nextReviewed == 0 and nextImported == 0 and not(nextChecked)),
        readImport implies (if (contents == reviewed) (after == "Loaded" and nextImported == reviewed)
          else (after == "Failed" and nextImported == 0)),
        cancel implies after == "Idle",
      },
    }
  }
  action step = {
    nondet op = Set("chooseA", "chooseB", "cancel", "unload", "complete", "error",
                    "readImport", "editA", "stale", "check", "uncheck", "confirm").oneOf()
    take(op)
  }
  val safety = (phase == "Loaded" implies (reviewed != 0 and imported == reviewed))
    and (phase != "Loaded" implies imported == 0) and authorized and (checked implies phase == "Review") and ((file == 0) == (phase == "Idle"))
  run editedSourceTest = init.then(take("chooseA")).then(take("complete")).then(take("check"))
    .then(take("confirm")).then(take("editA")).then(take("readImport")).expect(phase == "Failed" and imported == 0)
    .then(take("chooseA")).then(take("complete")).then(take("check")).then(take("confirm"))
    .then(take("readImport")).expect(phase == "Loaded" and imported == 2)
  run replacedReviewTest = init.then(take("chooseA")).then(take("complete")).then(take("check"))
    .then(take("chooseB")).then(take("stale")).then(take("confirm")).expect(phase == "Reading")
    .then(take("complete")).then(take("confirm")).expect(phase == "Review")
    .then(take("check")).then(take("confirm")).expect(phase == "Importing" and file == 2)
  run cancelledReviewTest = init.then(take("chooseA")).then(take("cancel")).then(take("stale"))
    .expect(phase == "Idle").then(take("chooseA")).then(take("stale")).expect(phase == "Reading")
  run staleConsentTest = init.then(take("chooseA")).then(take("chooseB")).then(take("complete"))
    .then(take("stale")).expect(phase == "Review" and reviewed == 3 and not(checked))
    .then(take("confirm")).expect(phase == "Review")
    .then(take("check")).then(take("stale")).expect(checked and reviewed == 3)
    .then(take("confirm")).then(take("readImport")).expect(phase == "Loaded" and imported == 3)
}
