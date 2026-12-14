(function () {
  "use strict";

  function $(sel) {
    return document.querySelector(sel);
  }

  var copyBtn = $("#copy-bib");
  var bibtex = $("#bibtex");

  if (copyBtn && bibtex && navigator.clipboard) {
    copyBtn.addEventListener("click", function () {
      navigator.clipboard.writeText(bibtex.textContent).then(
        function () {
          copyBtn.textContent = "Copied";
          setTimeout(function () {
            copyBtn.textContent = "Copy";
          }, 1600);
        },
        function () {
          copyBtn.textContent = "Select manually";
        }
      );
    });
  }

  // Interactive AsyncVoiceBench showcase (tabs + animated sequential playback)
  var showcase = $("[data-avb-showcase]");
  if (showcase) {
    var tabs = showcase.querySelectorAll("[data-avb-tab]");
    var panels = showcase.querySelectorAll("[data-avb-panel]");
    var audio = new Audio();
    var rafId = null;
    var timerId = null;
    var isSequencePlaying = false;
    var activePanel = showcase.querySelector(".avb-panel.is-active");
    var activeIndex = -1;

    function clearTimers() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (timerId) {
        clearTimeout(timerId);
        timerId = null;
      }
    }

    function resetSequence() {
      clearTimers();
      audio.pause();
      isSequencePlaying = false;
      activeIndex = -1;
      showcase.querySelectorAll("[data-avb-autoplay]").forEach(function (btn) {
        btn.classList.remove("is-playing");
        var txt = btn.querySelector(".avb-auto-text");
        if (txt) txt.textContent = "Play";
      });
      showcase.querySelectorAll(".avb-stream").forEach(function (s) {
        s.classList.remove("is-playing");
      });
      showcase.querySelectorAll(".avb-step-item").forEach(function (item) {
        item.classList.remove("is-active", "is-done");
        var bar = item.querySelector(".avb-bar > span");
        if (bar) bar.style.width = "0%";
      });
    }

    function setAutoBtnState(panel, playing) {
      var btn = panel.querySelector("[data-avb-autoplay]");
      if (!btn) return;
      btn.classList.toggle("is-playing", playing);
      var txt = btn.querySelector(".avb-auto-text");
      if (txt) txt.textContent = playing ? "Pause" : "Play";
    }

    function playStepAt(panel, idx) {
      clearTimers();
      audio.pause();

      var stream = panel.querySelector(".avb-stream");
      var items = Array.prototype.slice.call(panel.querySelectorAll(".avb-step-item"));
      if (idx < 0 || idx >= items.length) {
        resetSequence();
        return;
      }

      isSequencePlaying = true;
      activePanel = panel;
      activeIndex = idx;
      setAutoBtnState(panel, true);
      stream.classList.add("is-playing");

      items.forEach(function (item, i) {
        item.classList.toggle("is-done", i < idx);
        item.classList.toggle("is-active", i === idx);
        var bar = item.querySelector(".avb-bar > span");
        if (bar) bar.style.width = i < idx ? "100%" : "0%";
      });

      var current = items[idx];
      current.scrollIntoView({ behavior: "smooth", block: "nearest" });

      var type = current.getAttribute("data-step-type");
      var bar = current.querySelector(".avb-bar > span");

      if (type === "audio") {
        var src = current.getAttribute("data-audio");
        audio.src = src;
        audio.currentTime = 0;
        audio.play().catch(function () {
          resetSequence();
        });
      } else {
        var dur = parseInt(current.getAttribute("data-duration") || "2000", 10);
        var start = performance.now();
        function tick(now) {
          if (!isSequencePlaying || activePanel !== panel || activeIndex !== idx) return;
          var pct = Math.min(100, ((now - start) / dur) * 100);
          if (bar) bar.style.width = pct + "%";
          if (pct < 100) {
            rafId = requestAnimationFrame(tick);
          }
        }
        rafId = requestAnimationFrame(tick);
        timerId = setTimeout(function () {
          if (isSequencePlaying && activePanel === panel && activeIndex === idx) {
            playStepAt(panel, idx + 1);
          }
        }, dur);
      }
    }

    audio.addEventListener("timeupdate", function () {
      if (!isSequencePlaying || !activePanel || activeIndex < 0 || !audio.duration) return;
      var items = activePanel.querySelectorAll(".avb-step-item");
      var current = items[activeIndex];
      if (!current) return;
      var bar = current.querySelector(".avb-bar > span");
      if (bar) {
        bar.style.width = Math.min(100, (audio.currentTime / audio.duration) * 100) + "%";
      }
    });

    audio.addEventListener("ended", function () {
      if (!isSequencePlaying || !activePanel) return;
      playStepAt(activePanel, activeIndex + 1);
    });

    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        var target = tab.getAttribute("data-avb-tab");
        resetSequence();
        tabs.forEach(function (t) {
          var on = t === tab;
          t.classList.toggle("is-active", on);
          t.setAttribute("aria-selected", on ? "true" : "false");
        });
        panels.forEach(function (p) {
          var on = p.getAttribute("data-avb-panel") === target;
          p.classList.toggle("is-active", on);
          p.hidden = !on;
          if (on) activePanel = p;
        });
      });
    });

    showcase.addEventListener("click", function (e) {
      var autoBtn = e.target.closest("[data-avb-autoplay]");
      if (autoBtn) {
        var panel = autoBtn.closest(".avb-panel");
        if (isSequencePlaying && activePanel === panel) {
          resetSequence();
        } else {
          playStepAt(panel, 0);
        }
        return;
      }

      var stepEl = e.target.closest(".avb-step-item");
      if (stepEl) {
        var panel = stepEl.closest(".avb-panel");
        var items = Array.prototype.slice.call(panel.querySelectorAll(".avb-step-item"));
        var idx = items.indexOf(stepEl);
        if (idx === activeIndex && isSequencePlaying) {
          resetSequence();
        } else if (idx !== -1) {
          playStepAt(panel, idx);
        }
      }
    });
  }

  // Floating glass top-bar indicator + reading progress
  var glassNav = $(".glass-nav");
  var navIndicator = $(".glass-nav-indicator");
  var progressBar = $(".reading-progress");
  if (glassNav && navIndicator) {
    var navLinks = Array.prototype.slice.call(glassNav.querySelectorAll("a[href^='#']"));

    function moveIndicator(link) {
      if (!link) return;
      navLinks.forEach(function (item) {
        if (item === link) {
          item.setAttribute("aria-current", "location");
        } else {
          item.removeAttribute("aria-current");
        }
      });
      navIndicator.style.width = link.offsetWidth + "px";
      navIndicator.style.transform = "translateX(" + link.offsetLeft + "px)";
    }

    var navQueued = false;
    function updateNav() {
      navQueued = false;
      var active = navLinks[0];
      navLinks.forEach(function (link) {
        var id = link.getAttribute("href");
        var target = id ? document.querySelector(id) : null;
        if (target && target.getBoundingClientRect().top <= 160) {
          active = link;
        }
      });
      moveIndicator(active);

      if (progressBar) {
        var maxScroll = document.documentElement.scrollHeight - window.innerHeight;
        var ratio = maxScroll > 0 ? Math.min(1, Math.max(0, window.scrollY / maxScroll)) : 0;
        progressBar.style.transform = "scaleX(" + ratio + ")";
      }
    }

    function scheduleNav() {
      if (!navQueued) {
        navQueued = true;
        requestAnimationFrame(updateNav);
      }
    }

    window.addEventListener("scroll", scheduleNav, { passive: true });
    window.addEventListener("resize", scheduleNav);
    navLinks.forEach(function (link) {
      link.addEventListener("click", function () {
        moveIndicator(link);
      });
    });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(updateNav);
    }
    updateNav();
  }
})();
