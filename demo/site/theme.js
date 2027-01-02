/*
 * Which theme, decided before the first paint.
 *
 * This is a separate file, loaded without defer in <head>, for one reason: the page's content
 * policy forbids inline script, and nothing here is worth loosening it for. It runs before the
 * body is parsed, so the visitor never sees a white page turn dark.
 *
 * Not a module: a module is deferred by definition, which would put it after the first paint.
 */
(function theme() {
  var KEY = "zerodemo-theme";
  var root = document.documentElement;

  function systemWants() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function remembered() {
    // Private browsing and blocked storage both throw on read. The page works either way; it
    // simply follows the system setting instead of a choice it cannot look up.
    try {
      var saved = window.localStorage.getItem(KEY);
      return saved === "dark" || saved === "light" ? saved : null;
    } catch (blocked) {
      return null;
    }
  }

  function paint(which) {
    root.dataset.theme = which;
    var bar = document.querySelector('meta[name="theme-color"]');
    if (bar) bar.setAttribute("content", which === "dark" ? "#0f0f12" : "#fafafa");
  }

  var chosen = remembered();
  paint(chosen ?? systemWants());

  // What the rest of the page uses: app.mjs owns the button, this file owns the decision.
  window.zerotheme = {
    current: function current() {
      return root.dataset.theme === "dark" ? "dark" : "light";
    },
    set: function set(which) {
      paint(which);
      try {
        window.localStorage.setItem(KEY, which);
      } catch (blocked) {
        // Nothing to do: the choice holds for this page, and the system setting decides next time.
      }
      return which;
    },
    // Only while the visitor has made no choice of their own does the system setting still lead.
    follows: function follows() {
      return remembered() === null;
    },
  };

  if (window.matchMedia) {
    var watch = window.matchMedia("(prefers-color-scheme: dark)");
    var onChange = function onChange(event) {
      if (window.zerotheme.follows()) paint(event.matches ? "dark" : "light");
    };
    if (watch.addEventListener) watch.addEventListener("change", onChange);
  }
})();
