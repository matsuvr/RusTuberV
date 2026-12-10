// Shortcut admission and avatar monitor gestures after widget focus and popup handling.
module ui_input {
  var event: str
  var window: bool
  var focus: bool
  var popup: bool
  var modified: bool
  var ready: bool
  var emitted: str
  var controls: bool
  action init = all { event'="init", window'=true, focus'=false, popup'=false, modified'=false, ready'=true, emitted'="", controls'=true }
  action take(op: str): bool = {
    val admitted = window and ready and not(focus or popup or modified)
    all {
      event'=op,
      window'=if(op=="blur") false else if(op=="window") true else window,
      focus'=if(op=="widget") true else if(op=="background" or (op=="f1" and window)) false else focus,
      popup'=if(op=="popup") true else if((op=="escape" or op=="f1") and window) false else popup,
      modified'=if(not(window) or op=="blur") false else if(op=="shiftDown") true else if(op=="shiftUp") false else modified,
      ready'=if(op=="unload") false else if(op=="ready") true else ready,
      emitted'=if(admitted and op=="key") "1" else if(admitted and op=="escape") "clear" else "",
      controls'=if(op=="f1" and window) not(controls) else if(op=="avatarClick" and ready and not(popup)) false else controls,
    }
  }
  action step = {
    nondet op=Set("blur","window","widget","background","popup","escape","shiftDown","shiftUp","unload","ready","key","repeat","f1","avatarClick","avatarDrag").oneOf()
    take(op)
  }
  run blurModifierTest = init.then(take("blur")).then(take("shiftDown")).then(take("window")).then(take("key")).expect(emitted=="1")
  val safety = (emitted!="" implies (window and ready and not(focus or popup or modified) and event!="repeat"))
    and (event=="avatarClick" and ready and not(popup) implies not(controls))
  run avatarMonitorTest = init.then(take("avatarDrag")).expect(controls).then(take("avatarClick")).expect(not(controls)).then(take("f1")).expect(controls)
  run popupTest = init.then(take("popup")).then(take("escape")).expect(emitted=="").then(take("escape")).expect(emitted=="clear")
  run modifierTest = init.then(take("shiftDown")).then(take("key")).expect(emitted=="").then(take("shiftUp")).then(take("key")).expect(emitted=="1").then(take("repeat")).expect(emitted=="")
}
