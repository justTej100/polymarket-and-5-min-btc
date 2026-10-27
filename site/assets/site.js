/*
  Page behaviour: heading anchors, the slide-out contents with the current
  section highlighted, and the results tables built from data/results.json
  (written by `uv run python -m rl.publish`).
*/
(function () {
  "use strict";

  // ---- heading anchors + contents drawer -----------------------------------

  var headings = Array.prototype.slice.call(document.querySelectorAll("main h1[id], main h2[id], main h3[id]"));
  var drawerList = document.getElementById("drawer-links");
  var links = [];

  headings.forEach(function (h) {
    var anchor = document.createElement("a");
    anchor.className = "anchor";
    anchor.href = "#" + h.id;
    anchor.textContent = "\u00b6";
    anchor.setAttribute("aria-label", "Link to this section");
    h.appendChild(anchor);

    var link = document.createElement("a");
    link.href = "#" + h.id;
    link.className = "lvl-" + h.tagName.charAt(1);
    link.textContent = h.getAttribute("data-toc") || h.firstChild.textContent.trim();
    drawerList.appendChild(link);
    links.push(link);
  });

  var toggle = document.getElementById("menu-toggle");
  toggle.addEventListener("click", function () {
    var open = document.body.classList.toggle("drawer-open");
    toggle.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
      document.body.classList.remove("drawer-open");
      toggle.setAttribute("aria-expanded", "false");
    }
  });
  drawerList.addEventListener("click", function (event) {
    if (event.target.tagName === "A" && window.innerWidth < 1100) {
      document.body.classList.remove("drawer-open");
      toggle.setAttribute("aria-expanded", "false");
    }
  });

  function highlightCurrent() {
    var current = 0;
    for (var i = 0; i < headings.length; i++) {
      if (headings[i].getBoundingClientRect().top <= 90) current = i;
    }
    links.forEach(function (link, i) {
      link.classList.toggle("active", i === current);
    });
  }
  window.addEventListener("scroll", highlightCurrent, { passive: true });
  highlightCurrent();

  // MathJax typesets after the browser has jumped to #section, which pushes
  // content down; jump again once the equations are drawn.
  function rejumpToHash() {
    var target = window.location.hash && document.getElementById(window.location.hash.slice(1));
    if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
  }
  window.addEventListener("load", function () {
    var mj = window.MathJax;
    if (mj && mj.startup && mj.startup.promise) {
      mj.startup.promise.then(rejumpToHash);
    } else {
      rejumpToHash();
    }
  });

  // ---- results --------------------------------------------------------------

  function fmt(value, digits) {
    if (value === null || value === undefined || !isFinite(value)) return "\u2014";
    var s = Number(value).toFixed(digits === undefined ? 4 : digits);
    return value > 0 ? "+" + s : s;
  }

  function cell(row, text, className) {
    var td = document.createElement("td");
    if (className) td.className = className;
    td.textContent = text;
    row.appendChild(td);
    return td;
  }

  function sparkline(values) {
    var ns = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "curve");
    svg.setAttribute("viewBox", "0 0 160 36");
    svg.setAttribute("preserveAspectRatio", "none");
    if (!values || values.length < 2) return svg;
    var lo = Math.min.apply(null, values);
    var hi = Math.max.apply(null, values);
    var span = hi - lo || 1;
    var d = values
      .map(function (v, i) {
        var x = (i / (values.length - 1)) * 160;
        var y = 34 - ((v - lo) / span) * 32;
        return (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
      })
      .join(" ");
    var path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    svg.appendChild(path);
    return svg;
  }

  function renderResults(results) {
    var market = results.filter(function (r) {
      return r.env === "market" && r.evaluation && r.evaluation.agent;
    });
    var container = document.getElementById("results-body");
    if (!market.length) return; // keep the "no results yet" note

    container.textContent = "";
    var table = document.createElement("table");
    var head = table.createTHead().insertRow();
    ["Chapter", "Method", "Split", "Windows", "P&L / window", "95% CI", "vs best baseline", "Beats market", "Learning curve"].forEach(
      function (title) {
        var th = document.createElement("th");
        th.textContent = title;
        head.appendChild(th);
      }
    );
    var body = table.createTBody();
    market
      .sort(function (a, b) {
        return a.chapter < b.chapter ? -1 : a.chapter > b.chapter ? 1 : a.method < b.method ? -1 : 1;
      })
      .forEach(function (r) {
        var ev = r.evaluation;
        var row = body.insertRow();
        cell(row, r.chapter);
        cell(row, r.method);
        cell(row, ev.split);
        cell(row, String(ev.windows), "num");
        cell(row, fmt(ev.agent.mean), "num " + (ev.agent.mean > 0 ? "up" : "down"));
        cell(row, "[" + fmt(ev.agent.low) + ", " + fmt(ev.agent.high) + "]", "num");
        cell(row, fmt(ev.vs_best_baseline.mean) + " (" + ev.best_baseline + ")", "num");
        cell(row, ev.beats_market ? "yes" : "no", ev.beats_market ? "up" : "muted");
        cell(row, "").appendChild(sparkline(r.learning_curve));
      });
    container.appendChild(table);
  }

  fetch("data/results.json", { cache: "no-cache" })
    .then(function (response) {
      return response.ok ? response.json() : [];
    })
    .then(renderResults)
    .catch(function () {
      // Opened from disk (file://) or no data yet: leave the placeholder.
    });
})();
