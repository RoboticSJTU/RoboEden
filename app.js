document.addEventListener("DOMContentLoaded", () => {
  const SCENES = {
    ws001: {
      name: "Workstation Desk",
      video: "assets/demos/ws001_demo.mp4?take=a1f6e82c",
      timeline: "assets/demos/ws001_timeline.json?take=a1f6e82c",
      prompt:
        "Clear the front of the desk—hang the headphones on the stand, drop the tape rolls and eraser into the mug, tuck the mouse inside the drawer, and straighten the keyboard by the monitor.",
    },
    cd001: {
      name: "Cabinet & Drawers",
      video: "assets/demos/cd001_demo.mp4",
      timeline: "assets/demos/cd001_timeline.json",
      prompt:
        "Tidy up the tabletop—store the wine bottle inside the cabinet, move the spice jar onto the top, hang the smartwatch on the rack, and put the remaining small items away in the drawers.",
    },
    ts001: {
      name: "Cluttered Tabletop",
      video: "assets/demos/ts001_demo.mp4",
      timeline: "assets/demos/ts001_timeline.json",
      prompt:
        "Tidy up the dishes by stacking containers of the same type together and lining the stacks up in a single neat row.",
    },
    dw001: {
      name: "Kitchen Counter",
      video: "assets/demos/dw001_demo.mp4",
      timeline: "assets/demos/dw001_timeline.json",
      prompt:
        "Bake the egg tarts and clear the counter—load both tarts into the air fryer and turn the timer knob, stand the plates upright on the upper dish rack, and tuck all the bowls into the lower tray.",
    },
  };

  const videoEl = document.getElementById("demo-video");
  const placeholderEl = document.getElementById("demo-placeholder");
  const placeholderLabelEl = document.getElementById("featured-placeholder-label");
  const promptEl = document.getElementById("featured-prompt");
  const timelineEl = document.getElementById("demo-timeline");

  let activeSteps = [];
  let playbackRate = 1;

  function highlightStep(timeSec) {
    if (!activeSteps.length) return;
    let activeIdx = 0;
    for (let i = 0; i < activeSteps.length; i++) {
      if (timeSec >= activeSteps[i].start - 0.05) activeIdx = i;
    }
    timelineEl.querySelectorAll(".skill-node").forEach((btn, i) => {
      btn.classList.toggle("active", i === activeIdx);
    });
  }

  async function loadScene(sceneKey) {
    const cfg = SCENES[sceneKey];
    if (!cfg) return;
    promptEl.innerHTML = `&ldquo;${cfg.prompt}&rdquo;`;
    activeSteps = [];
    timelineEl.innerHTML = "";

    if (!cfg.video || !cfg.timeline) {
      videoEl.pause();
      videoEl.classList.add("hidden");
      placeholderEl.classList.remove("hidden");
      placeholderLabelEl.textContent = `${cfg.name} · Video pending confirmation`;
      return;
    }

    placeholderEl.classList.add("hidden");
    videoEl.classList.remove("hidden");
    if (videoEl.getAttribute("src") !== cfg.video) {
      videoEl.setAttribute("src", cfg.video);
      videoEl.load();
    }
    videoEl.playbackRate = playbackRate;

    try {
      const res = await fetch(cfg.timeline);
      const data = await res.json();
      activeSteps = data.steps || [];

      activeSteps.forEach((step, idx) => {
        if (idx > 0) {
          const arr = document.createElement("span");
          arr.className = "skill-arrow";
          arr.setAttribute("aria-hidden", "true");
          arr.textContent = "→";
          timelineEl.appendChild(arr);
        }
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "skill-node" + (idx === 0 ? " active" : "");
        btn.innerHTML = `<span class="step-idx">${String(step.index).padStart(2, "0")}</span>${step.label}`;
        btn.title = `${step.skill} (${step.start.toFixed(1)}s)`;
        btn.addEventListener("click", () => {
          const targetTime = step.start + 0.02;
          const doSeek = () => {
            videoEl.currentTime = targetTime;
            videoEl.playbackRate = playbackRate;
            videoEl.play().catch(() => {});
            highlightStep(step.start);
          };
          if (videoEl.readyState >= 1) {
            doSeek();
          } else {
            videoEl.addEventListener("loadedmetadata", doSeek, { once: true });
            videoEl.load();
          }
        });
        timelineEl.appendChild(btn);
      });
    } catch (err) {
      // ignore
    }
  }

  videoEl.addEventListener("timeupdate", () => highlightStep(videoEl.currentTime));

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      playbackRate = Number(btn.dataset.speed) || 1;
      videoEl.playbackRate = playbackRate;
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  document.querySelectorAll(".scene-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".scene-tab").forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      loadScene(tab.dataset.scene);
    });
  });

  loadScene("ws001");

  // Module 3: Methodology -> Scene Reconstruction 4-scene + 4-beat choreographer
  const reconStage = document.getElementById("recon-stage");
  const obsVideo = document.getElementById("recon-obs-video");
  const obsOverview = document.getElementById("recon-obs-overview");
  const sceneOverview = document.getElementById("recon-scene-overview");
  const leftBoxesSvg = document.getElementById("recon-left-boxes");
  const rightBoxesSvg = document.getElementById("recon-right-boxes");
  const rigidGrid = document.getElementById("recon-rigid-grid");
  const artGroup = document.getElementById("recon-group-art");
  const artWrap = document.getElementById("recon-art-wrap");
  const artLabel = document.getElementById("recon-art-label");
  const stepBtns = document.querySelectorAll(".recon-step-btn");
  const replayBtn = document.getElementById("recon-replay");
  const reconSceneTabs = document.querySelectorAll("[data-recon-scene]");

  let reconTimer = null;
  let reconHasStarted = false;
  let reconManifest = null;

  function getArtVideos() {
    return artWrap ? Array.from(artWrap.querySelectorAll("video")) : [];
  }

  function renderBoxRects(svgEl, boxes) {
    if (!svgEl) return;
    svgEl.innerHTML = (boxes || [])
      .map(
        (b) =>
          `<rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="1.5" class="rbox ${
            b.kind === "art" ? "rbox-art" : "rbox-rigid"
          }" />`
      )
      .join("");
  }

  function applyReconScene(sceneKey, autoPlay = true) {
    if (!reconManifest || !reconManifest[sceneKey]) return;
    const sc = reconManifest[sceneKey];
    if (obsVideo) {
      obsVideo.pause();
      obsVideo.setAttribute("src", `${sc.dir}/obs_video.mp4`);
      obsVideo.load();
    }
    if (obsOverview) obsOverview.src = `${sc.dir}/obs_overview.png`;
    if (sceneOverview) sceneOverview.src = `${sc.dir}/recon_overview.png`;
    renderBoxRects(leftBoxesSvg, sc.boxes);
    renderBoxRects(rightBoxesSvg, sc.boxes);

    if (rigidGrid) {
      const isDense = sc.rigid.length > 12;
      rigidGrid.classList.toggle("dense", isDense);
      rigidGrid.innerHTML = sc.rigid
        .map(
          (name) =>
            `<div class="rigid-item" title="${name.replace(/_/g, " ")}">` +
            `<img class="rigid-col" src="${sc.dir}/rigid_${name}_col.png" alt="" />` +
            `<img class="rigid-vis" src="${sc.dir}/rigid_${name}_vis.png" alt="${name}" />` +
            `</div>`
        )
        .join("");
    }

    if (artGroup && artWrap) {
      const arts = sc.articulated || [];
      if (arts.length === 0) {
        artGroup.classList.add("hidden");
      } else {
        artGroup.classList.remove("hidden");
        if (artLabel) artLabel.textContent = arts.length > 1 ? `${arts.length} articulated units` : "Articulated joint";
        artWrap.innerHTML = arts
          .map((a) => `<video muted playsinline preload="auto" src="${a.video}"></video>`)
          .join("");
      }
    }

    setReconPhase(1, autoPlay);
  }

  function setReconPhase(phase, autoAdvance = false) {
    if (!reconStage) return;
    if (reconTimer) {
      clearTimeout(reconTimer);
      reconTimer = null;
    }
    reconStage.dataset.phase = String(phase);
    stepBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.phase) === phase));
    const artVids = getArtVideos();

    if (phase === 1) {
      artVids.forEach((v) => {
        v.pause();
        v.currentTime = 0;
      });
      if (obsVideo) {
        obsVideo.onended = null;
        obsVideo.currentTime = 0;
        obsVideo.playbackRate = 2.0;
        if (autoAdvance) {
          obsVideo.onended = () => {
            obsVideo.onended = null;
            setReconPhase(2, true);
          };
        }
        obsVideo.play().catch(() => {});
      }
    } else if (phase === 2) {
      if (obsVideo) obsVideo.pause();
      artVids.forEach((v) => {
        v.pause();
        v.currentTime = 0;
      });
      if (autoAdvance) {
        reconTimer = setTimeout(() => setReconPhase(3, true), 1800);
      }
    } else if (phase === 3) {
      if (obsVideo) obsVideo.pause();
      artVids.forEach((v) => {
        v.currentTime = 0;
        v.play().catch(() => {});
      });
      if (autoAdvance) {
        reconTimer = setTimeout(() => setReconPhase(4, true), 2600);
      }
    } else if (phase === 4) {
      if (obsVideo) obsVideo.pause();
      artVids.forEach((v) => {
        if (v.readyState >= 1) {
          v.pause();
          v.currentTime = v.duration || 1.2;
        }
      });
    }
  }

  stepBtns.forEach((btn) => {
    btn.addEventListener("click", () => setReconPhase(Number(btn.dataset.phase), false));
  });

  if (replayBtn) {
    replayBtn.addEventListener("click", () => setReconPhase(1, true));
  }

  fetch("assets/method/recon_scenes.json")
    .then((r) => r.json())
    .then((data) => {
      reconManifest = data;
      reconSceneTabs.forEach((tab) => {
        tab.addEventListener("click", () => {
          reconSceneTabs.forEach((t) => {
            const active = t === tab;
            t.classList.toggle("active", active);
            t.setAttribute("aria-selected", String(active));
          });
          applyReconScene(tab.dataset.reconScene, true);
        });
      });
    })
    .catch(() => {});

  if (reconStage && "IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting && !reconHasStarted) {
            reconHasStarted = true;
            setReconPhase(1, true);
          }
        });
      },
      { threshold: 0.35 }
    );
    io.observe(reconStage);
  }

  // Methodology 02: Task Proposer & Scheduler (Real ws001 4-phase morph + parallel dev)
  const tpsStage = document.getElementById("tps-stage");
  const tpsSvgMain = document.getElementById("tps-svg-main");
  const tpsSvgLive = document.getElementById("tps-svg-live");
  const tpsStatus = document.getElementById("tps-status");
  const tpsMainCap = document.getElementById("tps-main-cap");
  const tpsLiveCap = document.getElementById("tps-live-cap");
  const tpsBtns = document.querySelectorAll("[data-tps-phase]");
  const tpsReplay = document.getElementById("tps-replay");

  const SVG_NS = "http://www.w3.org/2000/svg";
  const TASK_COLORS = [
    "#0f766e", "#2563eb", "#6d5b97", "#0284c7", "#0d9488",
    "#4f46e5", "#7c3aed", "#059669", "#0369a1", "#475569",
  ];

  let tpsData = null;
  let tpsAnimRaf = null;
  let tpsPhaseTimer = null;
  let tpsLiveTimer = null;
  let tpsStarted = false;
  let tpsLiveIdx = 0;
  let tpsSpeed = 1;

  // Store DOM handles for smooth morphing across phases 1 -> 2 -> 3
  let morphItems = []; // { seqNodeEl, seqEdgeEl, srcNodeId, dstNodeId, seqPos, fullPos, minPos, inMin }
  let seqLabelGroup = null;
  let implEdgeEls = [];
  let liveEdgeEls = new Map(); // "u-v" -> lineEl
  let liveNodeEls = new Map(); // nid -> circleEl

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  }

  function buildTpsGraphs(data) {
    if (!tpsSvgMain || !tpsSvgLive) return;
    tpsSvgMain.innerHTML = "";
    tpsSvgLive.innerHTML = "";

    const fullNodeMap = new Map(data.full_nodes.map((n) => [n.id, n]));
    const minEdgeSet = new Set(
      data.full_edges.filter((e) => e.in_min).map((e) => `${e.source}-${e.target}`)
    );

    const gImpl = svgEl("g", { opacity: "0" });
    const gEdges = svgEl("g");
    const gNodes = svgEl("g");
    seqLabelGroup = svgEl("g");
    tpsSvgMain.append(gImpl, gEdges, gNodes, seqLabelGroup);

    // Implication edges (visible in Phase 2 full graph)
    implEdgeEls = data.implication_edges.map((ie) => {
      const a = fullNodeMap.get(ie.source);
      const b = fullNodeMap.get(ie.target);
      const line = svgEl("line", {
        x1: a.x, y1: a.y, x2: b.x, y2: b.y,
        stroke: "#cbd5e1", "stroke-width": "1.4", "stroke-dasharray": "4 3",
      });
      gImpl.appendChild(line);
      return line;
    });
    tpsSvgMain._gImpl = gImpl;

    // Build every sequence's nodes & edges so they can physically glide & merge into full_pos -> min_pos!
    morphItems = [];
    data.sequences.forEach((seq, sIdx) => {
      const color = TASK_COLORS[sIdx % TASK_COLORS.length];

      // Featured task instructions placed larger directly ABOVE their left-aligned sequence
      if (seq.featured) {
        const shortIns = seq.short_instruction
          ? `“${seq.short_instruction}”`
          : seq.task_id === 4
          ? "“Set up the desk for computer work.”"
          : "“Clear the writing area at the front of the desk.”";
        const t = svgEl("text", {
          x: 52, y: seq.y - 16,
          fill: "#111111", "font-size": "15.5", "font-weight": "500",
          "font-family": "Newsreader, Georgia, serif",
        });
        t.textContent = shortIns;
        seqLabelGroup.appendChild(t);
      } else if (sIdx === 2) {
        const restCount = Math.max(0, data.sequences.length - 2);
        const t = svgEl("text", {
          x: 52, y: seq.y - 14,
          fill: "#8a8a8a", "font-size": "12",
          "font-family": "Inter, sans-serif",
        });
        t.textContent = `Other ${restCount} proposed tasks`;
        seqLabelGroup.appendChild(t);
      }

      const seqNodePts = seq.nodes;
      for (let i = 0; i < seq.edges.length; i++) {
        const ed = seq.edges[i];
        const p0 = seqNodePts[i];
        const p1 = seqNodePts[i + 1];
        const f0 = fullNodeMap.get(ed.source);
        const f1 = fullNodeMap.get(ed.target);
        const inMin = minEdgeSet.has(`${ed.source}-${ed.target}`);

        const line = svgEl("line", {
          x1: p0.x, y1: p0.y, x2: p1.x, y2: p1.y,
          stroke: color, "stroke-width": seq.featured ? "2.2" : "1.5",
          "stroke-linecap": "round", opacity: seq.featured ? "0.95" : "0.7",
        });
        gEdges.appendChild(line);

        if (ed.label) {
          const shortLbl = ed.label.replace(/\.$/, "").slice(0, 18);
          const lt = svgEl("text", {
            x: (p0.x + p1.x) / 2, y: p0.y - 10,
            "text-anchor": "middle", fill: "#525252",
            "font-size": "9.5", "font-family": "Inter, sans-serif",
          });
          lt.textContent = shortLbl;
          seqLabelGroup.appendChild(lt);
        }

        morphItems.push({
          kind: "edge", el: line, inMin, color, featured: seq.featured,
          p1: [p0.x, p0.y, p1.x, p1.y],
          p2: [f0.x, f0.y, f1.x, f1.y],
          p3: [f0.mx, f0.my, f1.mx, f1.my],
        });
      }

      seqNodePts.forEach((pt, idx) => {
        const fn = fullNodeMap.get(pt.node_id);
        const c = svgEl("circle", {
          cx: pt.x, cy: pt.y,
          r: idx === 0 ? "4.5" : seq.featured ? "3.8" : "2.8",
          fill: idx === 0 ? "#111111" : color,
        });
        gNodes.appendChild(c);
        morphItems.push({
          kind: "node", el: c, inMin: fn.in_min, isRoot: pt.node_id === 0,
          p1: [pt.x, pt.y],
          p2: [fn.x, fn.y],
          p3: [fn.mx, fn.my],
        });
      });
    });

    // Build Live Parallel Development SVG (Right pane in Phase 4, clean minimized tree + glow halo layer!)
    liveEdgeEls.clear();
    liveNodeEls.clear();
    const lgHalo = svgEl("g");
    const lgEdges = svgEl("g");
    const lgNodes = svgEl("g");
    tpsSvgLive.append(lgHalo, lgEdges, lgNodes);

    data.full_edges
      .filter((e) => e.in_min)
      .forEach((e) => {
        const a = fullNodeMap.get(e.source);
        const b = fullNodeMap.get(e.target);
        const halo = svgEl("line", {
          x1: a.mx, y1: a.my, x2: b.mx, y2: b.my,
          stroke: "#c4b5fd", "stroke-width": "12", "stroke-linecap": "round", opacity: "0",
        });
        const line = svgEl("line", {
          x1: a.mx, y1: a.my, x2: b.mx, y2: b.my,
          stroke: "#d4d4d8", "stroke-width": "2.2", "stroke-linecap": "round",
        });
        lgHalo.appendChild(halo);
        lgEdges.appendChild(line);
        liveEdgeEls.set(`${e.source}-${e.target}`, { line, halo });
      });

    data.full_nodes
      .filter((n) => n.in_min)
      .forEach((n) => {
        const c = svgEl("circle", {
          cx: n.mx, cy: n.my,
          r: n.id === 0 ? "6" : "4.2",
          fill: n.id === 0 ? "#111111" : "#cbd5e1",
        });
        lgNodes.appendChild(c);
        liveNodeEls.set(n.id, c);
      });
  }

  let currentMorphPhase = 1;

  function renderMorphState(fromPhase, toPhase, t) {
    const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    const key = (p) => (p === 1 ? "p1" : p === 2 ? "p2" : "p3");
    const kA = key(fromPhase);
    const kB = key(toPhase);

    morphItems.forEach((it) => {
      if (it.kind === "edge") {
        const [ax1, ay1, ax2, ay2] = it[kA];
        const [bx1, by1, bx2, by2] = it[kB];
        it.el.setAttribute("x1", (ax1 + (bx1 - ax1) * ease).toFixed(1));
        it.el.setAttribute("y1", (ay1 + (by1 - ay1) * ease).toFixed(1));
        it.el.setAttribute("x2", (ax2 + (bx2 - ax2) * ease).toFixed(1));
        it.el.setAttribute("y2", (ay2 + (by2 - ay2) * ease).toFixed(1));

        const opA = fromPhase >= 3 && !it.inMin ? 0 : fromPhase === 1 ? (it.featured ? 0.95 : 0.7) : 0.85;
        const opB = toPhase >= 3 && !it.inMin ? 0 : toPhase === 1 ? (it.featured ? 0.95 : 0.7) : 0.85;
        it.el.setAttribute("opacity", (opA + (opB - opA) * ease).toFixed(2));
      } else {
        const [ax, ay] = it[kA];
        const [bx, by] = it[kB];
        it.el.setAttribute("cx", (ax + (bx - ax) * ease).toFixed(1));
        it.el.setAttribute("cy", (ay + (by - ay) * ease).toFixed(1));
        const opA = fromPhase >= 3 && !it.inMin ? 0 : 1;
        const opB = toPhase >= 3 && !it.inMin ? 0 : 1;
        it.el.setAttribute("opacity", (opA + (opB - opA) * ease).toFixed(2));
      }
    });

    if (seqLabelGroup) {
      const lA = fromPhase === 1 ? 1 : 0;
      const lB = toPhase === 1 ? 1 : 0;
      seqLabelGroup.setAttribute("opacity", (lA + (lB - lA) * ease).toFixed(2));
    }
    if (tpsSvgMain && tpsSvgMain._gImpl) {
      const iA = fromPhase === 2 ? 1 : 0;
      const iB = toPhase === 2 ? 1 : 0;
      tpsSvgMain._gImpl.setAttribute("opacity", (iA + (iB - iA) * ease).toFixed(2));
    }
  }

  function animateMorphTo(targetPhase) {
    if (tpsAnimRaf) cancelAnimationFrame(tpsAnimRaf);
    const fromP = currentMorphPhase;
    const toP = Math.min(targetPhase, 3);
    if (fromP === toP) {
      renderMorphState(toP, toP, 1);
      return;
    }
    const startTs = performance.now();
    const dur = 880;
    function tick(now) {
      const t = Math.min(1, (now - startTs) / dur);
      renderMorphState(fromP, toP, t);
      if (t < 1) {
        tpsAnimRaf = requestAnimationFrame(tick);
      } else {
        currentMorphPhase = toP;
        tpsAnimRaf = null;
      }
    }
    tpsAnimRaf = requestAnimationFrame(tick);
  }

  function applyLiveSnapshot(snap) {
    if (!snap) return;
    const doneSet = new Set(snap.completed_edges.map(([u, v]) => `${u}-${v}`));
    const actSet = new Set(snap.active_edges.map(([u, v]) => `${u}-${v}`));
    const l5Set = new Set(snap.l5_edges.map(([u, v]) => `${u}-${v}`));
    const doneNodes = new Set([0]);
    const actNodes = new Set();
    const l5Nodes = new Set();

    liveEdgeEls.forEach(({ line, halo }, key) => {
      const [u, v] = key.split("-").map(Number);
      if (l5Set.has(key)) {
        halo.setAttribute("stroke", "#c4b5fd");
        halo.setAttribute("opacity", "0.55");
        line.setAttribute("stroke", "#7c3aed");
        line.setAttribute("stroke-width", "5.4");
        l5Nodes.add(u); l5Nodes.add(v);
      } else if (actSet.has(key)) {
        halo.setAttribute("stroke", "#fde68a");
        halo.setAttribute("opacity", "0.6");
        line.setAttribute("stroke", "#d97706");
        line.setAttribute("stroke-width", "4.4");
        actNodes.add(u); actNodes.add(v);
      } else if (doneSet.has(key)) {
        halo.setAttribute("opacity", "0");
        line.setAttribute("stroke", "#0f766e");
        line.setAttribute("stroke-width", "2.6");
        doneNodes.add(u); doneNodes.add(v);
      } else {
        halo.setAttribute("opacity", "0");
        line.setAttribute("stroke", "#e2e8f0");
        line.setAttribute("stroke-width", "1.8");
      }
    });

    liveNodeEls.forEach((c, nid) => {
      if (nid === 0) return;
      if (l5Nodes.has(nid)) {
        c.setAttribute("fill", "#7c3aed");
        c.setAttribute("r", "5.6");
      } else if (actNodes.has(nid)) {
        c.setAttribute("fill", "#d97706");
        c.setAttribute("r", "5.2");
      } else if (doneNodes.has(nid)) {
        c.setAttribute("fill", "#0f766e");
        c.setAttribute("r", "4.2");
      } else {
        c.setAttribute("fill", "#cbd5e1");
        c.setAttribute("r", "3.8");
      }
    });

    const parts = [];
    if (snap.active_tasks.length) parts.push(`Developing: ${snap.active_tasks.map((s) => s.replace(/_/g, " ")).join(" · ")}`);
    if (snap.l5_tasks.length) parts.push(`Full-task verification: ${snap.l5_tasks.map((s) => s.replace(/_/g, " ")).join(", ")}`);
    if (!parts.length) parts.push(`All ${snap.accepted_count} scheduled tasks verified`);
    if (tpsStatus) tpsStatus.textContent = parts.join("   |   ");
  }

  function scheduleLiveTick() {
    if (!tpsData) return;
    const snap = tpsData.timeline[tpsLiveIdx];
    applyLiveSnapshot(snap);
    if (tpsLiveIdx >= tpsData.timeline.length - 1) return; // Stop cleanly at final verified state (no loop until Replay)
    const baseDelay = snap && snap.l5_tasks && snap.l5_tasks.length ? 420 : 200;
    const delay = Math.max(80, Math.round(baseDelay / tpsSpeed));
    tpsLiveTimer = setTimeout(() => {
      tpsLiveIdx += 1;
      scheduleLiveTick();
    }, delay);
  }

  function setTpsPhase(phase, autoAdvance = false) {
    if (!tpsStage || !tpsData) return;
    if (tpsPhaseTimer) { clearTimeout(tpsPhaseTimer); tpsPhaseTimer = null; }
    if (tpsLiveTimer) { clearTimeout(tpsLiveTimer); tpsLiveTimer = null; }

    tpsStage.dataset.phase = String(phase);
    tpsBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.tpsPhase) === phase));
    animateMorphTo(phase);

    const st = tpsData.stats;
    if (phase === 1) {
      if (tpsStatus) tpsStatus.textContent = `${st.tasks} proposed tasks · ${st.raw_edges} action edges`;
      if (tpsMainCap) tpsMainCap.textContent = "Proposed task sequences";
      if (autoAdvance) tpsPhaseTimer = setTimeout(() => setTpsPhase(2, true), 2200);
    } else if (phase === 2) {
      if (tpsStatus) tpsStatus.textContent = `Merged full graph · ${st.full_nodes} states, ${st.full_edges} merged edges + ${st.implication_edges} implication edges`;
      if (tpsMainCap) tpsMainCap.textContent = "Full multi-task graph";
      if (autoAdvance) tpsPhaseTimer = setTimeout(() => setTpsPhase(3, true), 2300);
    } else if (phase === 3) {
      if (tpsStatus) tpsStatus.textContent = `Minimized development graph · ${st.min_nodes} states, ${st.min_edges} edges (${st.scheduled_tasks} scheduled tasks)`;
      if (tpsMainCap) tpsMainCap.textContent = "Initial minimized graph";
      if (autoAdvance) tpsPhaseTimer = setTimeout(() => setTpsPhase(4, true), 2100);
    } else if (phase === 4) {
      if (tpsMainCap) tpsMainCap.textContent = "Initial minimized graph";
      if (tpsLiveCap) tpsLiveCap.textContent = "Parallel development & full-task verification";
      tpsLiveIdx = 0;
      scheduleLiveTick();
    }
  }

  tpsBtns.forEach((b) => {
    b.addEventListener("click", () => setTpsPhase(Number(b.dataset.tpsPhase), false));
  });
  document.querySelectorAll("[data-tps-speed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      tpsSpeed = Number(btn.dataset.tpsSpeed) || 1;
      document.querySelectorAll("[data-tps-speed]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });
  if (tpsReplay) {
    tpsReplay.addEventListener("click", () => setTpsPhase(1, true));
  }

  const tpsSceneTabs = document.querySelectorAll("[data-tps-scene]");

  function loadTpsScene(sceneKey, autoPlay = false) {
    if (tpsPhaseTimer) { clearTimeout(tpsPhaseTimer); tpsPhaseTimer = null; }
    if (tpsLiveTimer) { clearTimeout(tpsLiveTimer); tpsLiveTimer = null; }
    if (tpsAnimRaf) { cancelAnimationFrame(tpsAnimRaf); tpsAnimRaf = null; }
    fetch(`assets/method/${sceneKey}_task_graph.json`)
      .then((r) => r.json())
      .then((data) => {
        tpsData = data;
        currentMorphPhase = 1;
        buildTpsGraphs(data);
        renderMorphState(1, 1, 1);
        if (autoPlay) {
          setTpsPhase(1, true);
        } else {
          setTpsPhase(1, false);
        }
      })
      .catch(() => {});
  }

  tpsSceneTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tpsSceneTabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      loadTpsScene(tab.dataset.tpsScene, true);
    });
  });

  loadTpsScene("ws001", false);
  if (tpsStage && "IntersectionObserver" in window) {
    const io2 = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting && !tpsStarted && tpsData) {
            tpsStarted = true;
            setTpsPhase(1, true);
          }
        });
      },
      { threshold: 0.35 }
    );
    io2.observe(tpsStage);
  }

  // Methodology 03: Skill Policy (7-beat unified single-canvas choreographer + dynamic arrows)
  const spStage = document.getElementById("sp-stage");
  const spArrowsSvg = document.getElementById("sp-arrows-svg");
  const spLines = Array.from(document.querySelectorAll("#sp-code-body .cl"));
  const spBtns = document.querySelectorAll("[data-sp-phase]");
  const spReplay = document.getElementById("sp-replay");
  const spExecVideo = document.getElementById("sp-exec-video");
  const spTrajSvg = document.getElementById("sp-traj-svg");
  const spTrajPaths = [
    document.querySelector(".traj-p1"),
    document.querySelector(".traj-p2"),
    document.querySelector(".traj-p3"),
  ];
  const spTrajCasings = [
    document.querySelector(".traj-c1"),
    document.querySelector(".traj-c2"),
    document.querySelector(".traj-c3"),
  ];
  const spTrajDotGroups = [
    document.querySelectorAll(".traj-dot-1"),
    document.querySelectorAll(".traj-dot-2"),
    document.querySelectorAll(".traj-dot-3"),
  ];
  const spTrajPills = document.querySelectorAll("[data-traj-step]");

  let spTimers = [];
  let spStarted = false;

  const SP_ARROW_GROUPS = {
    4: {
      color: "#6d5b97",
      side: "left",
      tokens: ["fit_panel_normal", "isolate_handle", "sample_grasp_poses", "predict_geometry"],
    },
    5: {
      color: "#4a6b8a",
      side: "right",
      tokens: ["select_view", "contact_to_eef_pose", "rank_grasp_candidates", "contact_to_eef_motion"],
    },
    6: {
      color: "#475569",
      side: "right",
      tokens: ["mp.collision_test", "mp.solve_ik", "mp.solve_unconstrained", "mp.solve_constrained"],
    },
  };

  function drawSpArrows(phase) {
    if (!spArrowsSvg || !spStage) return;
    spArrowsSvg.innerHTML = "";
    const grp = SP_ARROW_GROUPS[phase];
    if (!grp) return;

    const stageRect = spStage.getBoundingClientRect();
    const defs = svgEl("defs");
    const marker = svgEl("marker", {
      id: `sp-ah-${phase}`,
      markerWidth: "7",
      markerHeight: "7",
      refX: "6",
      refY: "3.5",
      orient: "auto",
    });
    marker.appendChild(svgEl("path", { d: "M 0 0.5 L 6.5 3.5 L 0 6.5 Z", fill: grp.color }));
    defs.appendChild(marker);
    spArrowsSvg.appendChild(defs);

    grp.tokens.forEach((tok) => {
      const srcEl = spStage.querySelector(`[data-token="${tok}"]`);
      const dstEl = spStage.querySelector(`[data-tile="${tok}"]`);
      if (!srcEl || !dstEl) return;
      const sr = srcEl.getBoundingClientRect();
      const dr = dstEl.getBoundingClientRect();
      const x1 = (grp.side === "left" ? sr.left : sr.right) - stageRect.left;
      const y1 = sr.top + sr.height / 2 - stageRect.top;
      const x2 = (grp.side === "left" ? dr.right : dr.left) - stageRect.left;
      const y2 = dr.top + dr.height / 2 - stageRect.top;
      const dx = (x2 - x1) * 0.45;
      const path = svgEl("path", {
        d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`,
        fill: "none",
        stroke: grp.color,
        "stroke-width": "1.35",
        "stroke-dasharray": "3.5 2.5",
        opacity: "0.78",
        "marker-end": `url(#sp-ah-${phase})`,
      });
      spArrowsSvg.appendChild(path);
    });
  }

  function clearSpTimers() {
    spTimers.forEach((t) => clearTimeout(t));
    spTimers = [];
  }

  function showCodeLines(upToCount) {
    spLines.forEach((el, idx) => el.classList.toggle("typed", idx < upToCount));
  }

  function resetTrajOverlay() {
    spTrajPaths.forEach((p) => p && p.classList.remove("drawn"));
    spTrajCasings.forEach((c) => c && c.classList.remove("drawn"));
    spTrajDotGroups.forEach((g) => g.forEach((d) => d.classList.remove("drawn")));
    spTrajPills.forEach((p) => p.classList.remove("active"));
  }

  function setSpPhase(phase, autoAdvance = false) {
    if (!spStage) return;
    clearSpTimers();
    spStage.dataset.phase = String(phase);
    spBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.spPhase) === phase));

    if (phase < 7 && spExecVideo) {
      spExecVideo.pause();
      spExecVideo.currentTime = 0;
    }

    if (phase <= 2) {
      showCodeLines(0);
      drawSpArrows(0);
      if (autoAdvance) {
        spTimers.push(setTimeout(() => setSpPhase(phase + 1, true), phase === 1 ? 1300 : 1400));
      }
    } else if (phase === 3) {
      drawSpArrows(0);
      showCodeLines(0);
      const startDelay = 420;
      spLines.forEach((_, idx) => {
        spTimers.push(setTimeout(() => showCodeLines(idx + 1), startDelay + idx * 65));
      });
      if (autoAdvance) {
        spTimers.push(setTimeout(() => setSpPhase(4, true), startDelay + spLines.length * 65 + 600));
      }
    } else if (phase === 4 || phase === 5 || phase === 6) {
      showCodeLines(spLines.length);
      spTimers.push(setTimeout(() => drawSpArrows(phase), 120));
      if (autoAdvance) {
        spTimers.push(setTimeout(() => setSpPhase(phase + 1, true), 2000));
      }
    } else if (phase === 7) {
      showCodeLines(spLines.length);
      drawSpArrows(0);
      resetTrajOverlay();
      if (spExecVideo) {
        spExecVideo.pause();
        spExecVideo.currentTime = 0;
      }
      // Draw real EEF trajectory phases (Approach -> Pull -> Retract) in Planned Trajectory, then play Execution
      const stepMs = 520;
      spTrajPaths.forEach((p, idx) => {
        spTimers.push(
          setTimeout(() => {
            if (spTrajCasings[idx]) spTrajCasings[idx].classList.add("drawn");
            if (p) p.classList.add("drawn");
            spTrajDotGroups[idx].forEach((d) => d.classList.add("drawn"));
            spTrajPills.forEach((pl) =>
              pl.classList.toggle("active", Number(pl.dataset.trajStep) <= idx + 1)
            );
          }, 220 + idx * stepMs)
        );
      });
      spTimers.push(
        setTimeout(() => {
          if (spExecVideo) {
            spExecVideo.playbackRate = 1.5;
            spExecVideo.play().catch(() => {});
          }
        }, 220 + 3 * stepMs + 280)
      );
    }
  }

  window.addEventListener("resize", () => {
    if (spStage) drawSpArrows(Number(spStage.dataset.phase));
  });

  spBtns.forEach((btn) => {
    btn.addEventListener("click", () => setSpPhase(Number(btn.dataset.spPhase), false));
  });
  if (spReplay) {
    spReplay.addEventListener("click", () => setSpPhase(1, true));
  }

  if (spStage && "IntersectionObserver" in window) {
    const io3 = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting && !spStarted) {
            spStarted = true;
            setSpPhase(1, true);
          }
        });
      },
      { threshold: 0.3 }
    );
    io3.observe(spStage);
  }

  // Methodology 04: Skill & Experience Library (Scene-Switchable Explorer)
  const LIB_DATA = {
    ws001: {
      skills: [
        {
          id: "open_sliding_drawer",
          file: "open_sliding_drawer.py",
          ready: true,
          codeHtml: `<span class="kw">def</span> open_sliding_drawer(handle, front, top):
  view   = <span class="hl-logic">select_view</span>(handle, front)
  panel  = <span class="hl-geo">fit_panel_normal</span>(front)
  knob   = <span class="hl-geo">isolate_handle</span>(handle, panel)
  travel = <span class="hl-geo">estimate_travel</span>(top)
  <span class="hl-api">mp.collision_test</span>(start_q)
  grasps = <span class="hl-geo">sample_grasp_poses</span>(knob, panel)
  arms   = <span class="hl-api">mp.solve_ik</span>(<span class="hl-logic">contact_to_eef_pose</span>(grasps))
  opened = <span class="hl-geo">predict_geometry</span>(travel)
  <span class="kw">for</span> arm <span class="kw">in</span> <span class="hl-logic">rank_grasp_candidates</span>(arms):
    app  = <span class="hl-api">mp.solve_unconstrained</span>(start_q, arm)
    pull = <span class="hl-api">mp.solve_constrained</span>(<span class="hl-logic">contact_to_eef_motion</span>(travel))
    traj = compile_primitives(app, pull, retract)
    <span class="kw">return</span> robot.execute(traj)`,
          trajImg: "assets/method/skill_policy/open_drawer_cam1_f0.png",
          trajPaths: [
            { d: "M 96 49.5 C 96 46, 94 43.5, 91 42.2", color: "#4a6b8a", label: "Approach", dot: [96, 49.5] },
            { d: "M 91 42.2 L 78 50.6", color: "#0f766e", label: "Pull", dot: [91, 42.2] },
            { d: "M 78 50.6 C 89 41, 82 22, 52 8.0", color: "#6d5b97", label: "Retract", dot: [78, 50.6], endDot: [52, 8.0] },
          ],
          execVideo: "assets/method/skill_policy/open_drawer_exec_cam1.mp4",
          execCap: "Reconstructed workstation · Approach, pull & automatic return",
        },
        { id: "close_sliding_drawer", ready: false },
        { id: "grasp_with_vertical_lift", ready: false },
        { id: "place_on_horizontal_surface", ready: false },
        { id: "place_in_open_container", ready: false },
        { id: "hang_held_arch_on_rail", ready: false },
        { id: "push_to_align", ready: false },
        { id: "view_localized_target", ready: false },
      ],
      experiences: [
        {
          id: "hang_headphones",
          title: "Hanging Headphones on Rail",
          ready: true,
          slots: [
            { k: "01 Context", v: "Hanging a held open arch (e.g., headphones) onto a horizontal stand rail." },
            { k: "02 Perception & Hints", v: "Use <code>thin_band=True</code> at the crown center while boxing the full arch; box the straight, robot-nearest rail segment." },
            { k: "03 Strategy & Recovery", v: "If the gripper occludes the rail segment, invoke <code>view_localized_target</code> to shift viewpoint while maintaining the grasp." },
            { k: "04 Verification", v: "Inspect the entire arch and rail after release; capture a fresh view if contact is occluded before declaring success." },
          ],
        },
        { id: "drawer_shallow", title: "Drawer Access & Shallow Items", ready: false },
        { id: "keyboard_align", title: "Keyboard-to-Monitor Alignment", ready: false },
        { id: "mouse_place", title: "Mouse Isolation & Desk Placement", ready: false },
      ],
    },
    cd001: { skills: [], experiences: [] },
    ts001: { skills: [], experiences: [] },
    dw001: { skills: [], experiences: [] },
  };

  const libSceneTabs = document.querySelectorAll("[data-lib-scene]");
  const libSkillCount = document.getElementById("lib-skill-count");
  const libSkillPills = document.getElementById("lib-skill-pills");
  const libSkillContent = document.getElementById("lib-skill-content");
  const libSkillStub = document.getElementById("lib-skill-stub");
  const libSkillFile = document.getElementById("lib-skill-file");
  const libSkillCode = document.getElementById("lib-skill-code");
  const libTrajImg = document.getElementById("lib-traj-img");
  const libTrajSvg = document.getElementById("lib-traj-svg");
  const libTrajLegend = document.getElementById("lib-traj-legend");
  const libExecVideo = document.getElementById("lib-exec-video");
  const libExecCap = document.getElementById("lib-exec-cap");

  const libExpCount = document.getElementById("lib-exp-count");
  const libExpPills = document.getElementById("lib-exp-pills");
  const libExpContent = document.getElementById("lib-exp-content");
  const libExpStub = document.getElementById("lib-exp-stub");

  let curLibScene = "ws001";
  let selectedLibSkill = null;
  let libraryPlaybackRequested = location.hash === "#library";

  function renderLibSkill(skill, play = false) {
    selectedLibSkill = skill ? skill.id : null;
    if (!skill || !skill.ready) {
      libSkillContent.classList.add("hidden");
      libSkillStub.classList.remove("hidden");
      libSkillStub.textContent = skill
        ? `Simplified policy code, planned trajectory, and execution clip for "${skill.id}" will be populated after layout confirmation.`
        : "Scene skill library will be populated after Workstation Desk layout confirmation.";
      if (libExecVideo) libExecVideo.pause();
      return;
    }
    libSkillStub.classList.add("hidden");
    libSkillContent.classList.remove("hidden");
    libSkillFile.textContent = skill.file;
    libSkillCode.innerHTML = skill.codeHtml;
    libTrajImg.src = skill.trajImg;
    libTrajSvg.innerHTML = "";
    libTrajLegend.innerHTML = "";
    skill.trajPaths.forEach((seg) => {
      libTrajSvg.appendChild(
        svgEl("path", {
          d: seg.d,
          fill: "none",
          stroke: "rgba(255,255,255,0.85)",
          "stroke-width": "3.1",
          "stroke-linecap": "round",
        })
      );
      libTrajSvg.appendChild(
        svgEl("path", {
          d: seg.d,
          fill: "none",
          stroke: seg.color,
          "stroke-width": "1.75",
          "stroke-linecap": "round",
        })
      );
      const item = document.createElement("span");
      item.innerHTML = `<i style="background:${seg.color}"></i>${seg.label}`;
      libTrajLegend.appendChild(item);
    });
    skill.trajPaths.forEach((seg) => {
      if (seg.dot) {
        libTrajSvg.appendChild(
          svgEl("circle", { cx: seg.dot[0], cy: seg.dot[1], r: "1.7", fill: seg.color, stroke: "#fff", "stroke-width": "0.7" })
        );
      }
      if (seg.endDot) {
        libTrajSvg.appendChild(
          svgEl("circle", { cx: seg.endDot[0], cy: seg.endDot[1], r: "1.7", fill: seg.color, stroke: "#fff", "stroke-width": "0.7" })
        );
      }
    });
    if (libExecVideo.getAttribute("src") !== skill.execVideo) {
      libExecVideo.src = skill.execVideo;
      libExecVideo.load();
    }
    if (play) {
      libExecVideo.currentTime = 0;
      libExecVideo.play().catch(() => {}); // A newer selection may interrupt this request.
    }
    libExecCap.textContent = skill.execCap || "";
  }

  function renderLibExp(exp) {
    if (!exp) {
      libExpContent.classList.add("hidden");
      libExpStub.classList.add("hidden");
      return;
    }
    if (!exp.ready) {
      libExpContent.classList.add("hidden");
      libExpStub.classList.remove("hidden");
      libExpStub.textContent = `Structured experience entry for "${exp.title}" will be populated after layout confirmation.`;
      return;
    }
    libExpStub.classList.add("hidden");
    libExpContent.classList.remove("hidden");
    libExpContent.innerHTML = exp.slots
      .map(
        (s) => `
      <div class="lib-exp-slot">
        <div class="lib-exp-slot-k">${s.k}</div>
        <div class="lib-exp-slot-v">${s.v}</div>
      </div>`
      )
      .join("");
  }

  function selectLibScene(sceneId, play = false, preferredSkill = null) {
    curLibScene = sceneId;
    const data = LIB_DATA[sceneId] || { skills: [], experiences: [] };
    libSceneTabs.forEach((t) => {
      const on = t.dataset.libScene === sceneId;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });

    libSkillCount.textContent = data.skills.length ? `${data.skills.length} skills` : "Pending";
    libSkillPills.innerHTML = "";
    const selected = data.skills.find(sk => sk.id === preferredSkill) || data.skills[0];
    data.skills.forEach((sk) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lib-pill" + (sk === selected ? " active" : "") + (sk.ready ? "" : " is-stub");
      btn.textContent = sk.id;
      btn.addEventListener("click", () => {
        libSkillPills.querySelectorAll(".lib-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        libraryPlaybackRequested = true;
        renderLibSkill(sk, true);
      });
      libSkillPills.appendChild(btn);
    });
    renderLibSkill(selected || null, play);

    libExpCount.textContent = data.experiences.length ? `${data.experiences.length} entries · click to expand` : "Pending";
    libExpPills.innerHTML = "";
    let activeExpId = null;
    data.experiences.forEach((ex) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lib-pill" + (ex.ready ? "" : " is-stub");
      btn.innerHTML = `<span>${ex.title}</span><span class="lib-exp-caret" aria-hidden="true">&#9662;</span>`;
      btn.addEventListener("click", () => {
        if (activeExpId === ex.id) {
          activeExpId = null;
          btn.classList.remove("active");
          renderLibExp(null);
        } else {
          activeExpId = ex.id;
          libExpPills.querySelectorAll(".lib-pill").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          renderLibExp(ex);
        }
      });
      libExpPills.appendChild(btn);
    });
    // Initially collapsed — show only entry titles until clicked
    renderLibExp(null);
  }

  libSceneTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      libraryPlaybackRequested = true;
      selectLibScene(tab.dataset.libScene, true);
    });
  });
  document.querySelectorAll('a[href="#library"]').forEach(link => {
    link.addEventListener("click", () => {
      libraryPlaybackRequested = true;
      const skill = LIB_DATA[curLibScene]?.skills.find(sk => sk.id === selectedLibSkill);
      if (skill) renderLibSkill(skill, true);
    });
  });

  // Navbar Demos dropdown quick-switch
  document.querySelectorAll("[data-nav-demo]").forEach((link) => {
    link.addEventListener("click", () => {
      const targetTab = document.querySelector(`.scene-tab[data-scene="${link.dataset.navDemo}"]`);
      if (targetTab) targetTab.click();
    });
  });
  if (libSkillPills) {
    fetch("assets/method/library_data.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((json) => {
        if (json && typeof json === "object") {
          Object.assign(LIB_DATA, json);
        }
      })
      .catch(() => {})
      .finally(() => selectLibScene(curLibScene, libraryPlaybackRequested, selectedLibSkill));
  }

  // Module 4: Comparison with Baselines (Fig. 5 Editorial SVG Bar Charts + Synchronized Rise)
  const blStage = document.getElementById("bl-stage");
  const realWorldVideos = document.querySelectorAll("#real-world video");
  const playRealWorld = () => {
    realWorldVideos.forEach(video => {
      video.currentTime = 0;
      // The source files are already encoded at 5×.
      video.play().catch(() => {});
    });
  };
  document.querySelector('nav a[href="#real-world"]')?.addEventListener("click", event => {
    if (!event.defaultPrevented && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
      playRealWorld();
    }
  });
  if (location.hash === "#real-world") playRealWorld();

  // Keep native scrubbing available without covering the footage when idle.
  const hoverPlayers = [...document.querySelectorAll("#lib-exec-video, #baseline-example video, #real-world video")];
  hoverPlayers.forEach(video => {
    let hovered = video.matches(":hover") && matchMedia("(hover: hover)").matches;
    let tapped = false;
    let keyboard = false;
    const updateControls = () => {
      video.controls = hovered || tapped || keyboard || document.fullscreenElement === video;
    };
    video.tabIndex = 0;
    video.addEventListener("pointerenter", e => {
      if (e.pointerType !== "touch") { hovered = true; updateControls(); }
    });
    video.addEventListener("pointerleave", e => {
      if (e.pointerType !== "touch") { hovered = false; updateControls(); }
    });
    video.addEventListener("focusin", () => { keyboard = video.matches(":focus-visible"); updateControls(); });
    video.addEventListener("keydown", () => { keyboard = true; updateControls(); });
    video.addEventListener("focusout", () => { keyboard = false; updateControls(); });
    document.addEventListener("pointerdown", e => {
      keyboard = false;
      tapped = e.pointerType === "touch" && e.composedPath().includes(video);
      updateControls();
    }, { capture: true, passive: true });
    document.addEventListener("fullscreenchange", updateControls);
    updateControls();
  });
  const example = document.getElementById("baseline-example");
  if (example) {
    const players = Array.from(example.querySelectorAll("video"));
    const control = example.querySelector(".bl-group-play");
    const rates = Array.from(example.querySelectorAll("[data-bl-rate]"));
    const jump = example.querySelector(".bl-flip-jump");
    const uni = example.querySelector("#bl-uni-video");
    let rate = 1;
    let started = false;
    const update = () => {
      const playing = players.some(v => !v.paused && !v.ended);
      control.textContent = !started ? "Play together" : playing ? "Pause all" :
        players.every(v => v.ended) ? "Replay together" : "Resume together";
    };
    example.querySelector(".bl-controls").hidden = false;
    jump.hidden = false;
    rates.forEach(button => button.addEventListener("click", () => {
      rate = Number(button.dataset.blRate);
      players.forEach(v => { v.defaultPlaybackRate = rate; v.playbackRate = rate; });
      rates.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
    }));
    jump.addEventListener("click", () => {
      started = false;
      uni.currentTime = Number(jump.dataset.time);
      uni.playbackRate = rate;
      uni.play().catch(update);
      update();
    });
    control.addEventListener("click", () => {
      if (started && players.some(v => !v.paused && !v.ended)) {
        players.forEach(v => v.pause());
      } else {
        const restart = !started || players.every(v => v.ended);
        started = true;
        players.forEach(v => {
          if (restart) v.currentTime = 0;
          v.playbackRate = rate;
          if (restart || !v.ended) v.play().catch(update);
        });
      }
      update();
    });
    players.forEach(v => ["play", "pause", "ended"].forEach(e => v.addEventListener(e, update)));
  }
  const blTooltip = document.getElementById("bl-tooltip");
  const BL_METHODS = [
    { key: "unirua", label: "uni-robot-agent", fill: "#c5bdd4", err: "#6d5b97" },
    { key: "online", label: "RoboEden-online", fill: "#88abc2", err: "#3d627a" },
    { key: "ours", label: "RoboEden", fill: "#0f766e", err: "#084c47" },
  ];
  const BL_HORIZONS = ["Short", "Medium", "Long"];
  const BL_CHARTS = [
    {
      svgId: "bl-svg-success",
      unit: "%",
      yMax: 112,
      ticks: [0, 25, 50, 75, 100],
      decimals: 1,
      data: [
        // Short, Medium, Long: [UniRUA, RoboEden-online, RoboEden]
        [[52.08, 9.46], [60.42, 9.46], [97.92, 2.08]],
        [[43.75, 9.79], [72.92, 9.46], [97.92, 2.08]],
        [[37.50, 8.97], [68.75, 10.26], [100.0, 0.0]],
      ],
    },
    {
      svgId: "bl-svg-time",
      unit: "s",
      yMax: 980,
      ticks: [0, 300, 600, 900],
      decimals: 0,
      data: [
        [[271.09, 8.05], [173.79, 12.88], [102.28, 9.13]],
        [[503.08, 17.03], [373.63, 26.48], [263.20, 21.86]],
        [[851.07, 16.48], [687.25, 55.02], [489.58, 23.73]],
      ],
    },
    {
      svgId: "bl-svg-tokens",
      unit: "k",
      yMax: 205,
      ticks: [0, 50, 100, 150, 200],
      decimals: 1,
      data: [
        [[38.05, 1.89], [22.47, 1.84], [15.93, 1.51]],
        [[82.86, 4.04], [56.99, 4.41], [45.17, 3.95]],
        [[156.12, 5.16], [123.98, 13.68], [105.29, 8.15]],
      ],
    },
  ];

  function renderBaselineChart(cfg) {
    const svg = document.getElementById(cfg.svgId);
    if (!svg) return;
    svg.innerHTML = "";
    const W = 380, H = 250;
    const padL = 42, padR = 12, padT = 16, padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const baseY = padT + plotH;
    const yOf = (v) => baseY - (v / cfg.yMax) * plotH;

    // Give only our series a tonal highlight; the plot scale and bar geometry stay shared.
    const highlightId = cfg.svgId + "-ours-fill";
    const defs = svgEl("defs", {});
    const highlight = svgEl("linearGradient", { id: highlightId, x1: "0%", y1: "0%", x2: "0%", y2: "100%" });
    highlight.appendChild(svgEl("stop", { offset: "0%", "stop-color": "#20857c" }));
    highlight.appendChild(svgEl("stop", { offset: "100%", "stop-color": "#0d6b64" }));
    defs.appendChild(highlight);
    svg.appendChild(defs);

    // Horizontal hairline gridlines + Y-axis labels
    cfg.ticks.forEach((tk) => {
      const y = yOf(tk);
      svg.appendChild(
        svgEl("line", {
          x1: padL,
          y1: y.toFixed(1),
          x2: W - padR,
          y2: y.toFixed(1),
          stroke: tk === 0 ? "#cbd5e1" : "#eef2f1",
          "stroke-width": tk === 0 ? "1.1" : "1",
        })
      );
      const t = svgEl("text", {
        x: padL - 7,
        y: (y + 3.8).toFixed(1),
        "text-anchor": "end",
        "font-size": "11",
        fill: "#737373",
      });
      t.textContent = String(tk);
      svg.appendChild(t);
    });

    // Left Y-axis spine
    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: baseY,
        stroke: "#cbd5e1",
        "stroke-width": "1.1",
      })
    );

    const groupW = plotW / 3;
    const barW = 25;
    const barGap = 5;
    const clusterW = barW * 3 + barGap * 2;

    cfg.data.forEach((group, gIdx) => {
      const gx = padL + gIdx * groupW + (groupW - clusterW) / 2;
      const centerX = padL + (gIdx + 0.5) * groupW;

      // X-axis horizon label
      const xl = svgEl("text", {
        x: centerX.toFixed(1),
        y: (baseY + 20).toFixed(1),
        "text-anchor": "middle",
        "font-size": "12",
        "font-weight": "500",
        fill: "#404040",
      });
      xl.textContent = BL_HORIZONS[gIdx];
      svg.appendChild(xl);

      group.forEach(([val, se], mIdx) => {
        const meth = BL_METHODS[mIdx];
        const isOurs = meth.key === "ours";
        const bx = gx + mIdx * (barW + barGap);
        const by = yOf(val);
        const bh = Math.max(0.5, baseY - by);

        const rect = svgEl("rect", {
          class: isOurs ? "bl-bar-rect bl-ours-bar" : "bl-bar-rect",
          x: bx.toFixed(1),
          y: by.toFixed(1),
          width: barW,
          height: bh.toFixed(1),
          rx: "3",
          fill: isOurs ? `url(#${highlightId})` : meth.fill,
          style: `transform-origin: ${(bx + barW / 2).toFixed(1)}px ${baseY.toFixed(1)}px`,
        });

        // Hover tooltip
        rect.addEventListener("mouseenter", () => {
          if (!blTooltip || !blStage) return;
          const sr = blStage.getBoundingClientRect();
          const rr = rect.getBoundingClientRect();
          const valStr = cfg.decimals ? val.toFixed(cfg.decimals) : Math.round(val);
          const seStr = cfg.decimals ? se.toFixed(cfg.decimals) : Math.round(se);
          blTooltip.innerHTML = `<strong>${meth.label}</strong> &middot; ${BL_HORIZONS[gIdx]}<br>${valStr} &plusmn; ${seStr}${cfg.unit}`;
          blTooltip.style.left = `${rr.left + rr.width / 2 - sr.left}px`;
          blTooltip.style.top = `${rr.top - sr.top}px`;
          blTooltip.classList.add("visible");
        });
        rect.addEventListener("mouseleave", () => {
          if (blTooltip) blTooltip.classList.remove("visible");
        });
        svg.appendChild(rect);

        // Standard error bar (clamped cleanly at y=0..yMax)
        const loY = yOf(Math.max(0, val - se));
        const hiY = yOf(Math.min(cfg.yMax, val + se));
        const cx = bx + barW / 2;
        const eg = svgEl("g", { class: "bl-err-group" });
        if (se > 0.01) {
          eg.appendChild(
            svgEl("line", { x1: cx.toFixed(1), y1: loY.toFixed(1), x2: cx.toFixed(1), y2: hiY.toFixed(1), stroke: meth.err, "stroke-width": "1.5" })
          );
          eg.appendChild(
            svgEl("line", { x1: (cx - 4).toFixed(1), y1: hiY.toFixed(1), x2: (cx + 4).toFixed(1), y2: hiY.toFixed(1), stroke: meth.err, "stroke-width": "1.5" })
          );
          eg.appendChild(
            svgEl("line", { x1: (cx - 4).toFixed(1), y1: loY.toFixed(1), x2: (cx + 4).toFixed(1), y2: loY.toFixed(1), stroke: meth.err, "stroke-width": "1.5" })
          );
        } else {
          eg.appendChild(
            svgEl("line", { x1: (cx - 4).toFixed(1), y1: by.toFixed(1), x2: (cx + 4).toFixed(1), y2: by.toFixed(1), stroke: meth.err, "stroke-width": "1.5" })
          );
        }
        svg.appendChild(eg);

        // Value label above every bar (bold teal for RoboEden, subtle matching ink for baselines)
        const vl = svgEl("text", {
          class: isOurs ? "bl-val-label bl-ours-value" : "bl-val-label",
          x: cx.toFixed(1),
          y: (hiY - 5).toFixed(1),
          "text-anchor": "middle",
          "font-size": "9.5",
          "font-weight": "500",
          fill: meth.err,
        });
        vl.textContent =
          cfg.unit === "%"
            ? val >= 99.95
              ? "100"
              : val.toFixed(1)
            : cfg.decimals
              ? val.toFixed(cfg.decimals)
              : String(Math.round(val));
        svg.appendChild(vl);
      });
    });
  }

  BL_CHARTS.forEach(renderBaselineChart);

  let blPlayedOnce = false;
  function triggerBaselineAnim() {
    if (!blStage) return;
    blStage.classList.remove("is-animated");
    void blStage.offsetWidth; // force reflow so bars cleanly reset & rise together
    requestAnimationFrame(() => blStage.classList.add("is-animated"));
  }

  const navBaselines = document.getElementById("nav-baselines");
  document.querySelectorAll("#nav-baselines, [data-nav-baselines]").forEach((el) => {
    el.addEventListener("click", () => {
      blPlayedOnce = true;
      setTimeout(triggerBaselineAnim, 260);
    });
  });

  // One-click BibTeX copy button
  const bibCopyBtn = document.getElementById("bib-copy-btn");
  const bibCode = document.getElementById("bib-code");
  if (bibCopyBtn && bibCode) {
    bibCopyBtn.addEventListener("click", () => {
      const text = bibCode.textContent.trim();
      const markCopied = () => {
        bibCopyBtn.textContent = "Copied";
        bibCopyBtn.classList.add("copied");
        setTimeout(() => {
          bibCopyBtn.textContent = "Copy BibTeX";
          bibCopyBtn.classList.remove("copied");
        }, 1800);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(markCopied).catch(() => {});
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        markCopied();
      }
    });
  }

  // Clickable info popover for RoboEden-online ablation
  const blOnlineBtn = document.getElementById("bl-online-info-btn");
  const blOnlinePop = document.getElementById("bl-online-popover");
  if (blOnlineBtn && blOnlinePop) {
    blOnlineBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const open = blOnlinePop.classList.toggle("hidden") === false;
      blOnlineBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
    document.addEventListener("click", (e) => {
      if (!blOnlinePop.classList.contains("hidden") && !blOnlinePop.contains(e.target) && e.target !== blOnlineBtn) {
        blOnlinePop.classList.add("hidden");
        blOnlineBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  if (blStage && "IntersectionObserver" in window) {
    const io4 = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting && !blPlayedOnce) {
            blPlayedOnce = true;
            triggerBaselineAnim();
          }
        });
      },
      { threshold: 0.25 }
    );
    io4.observe(blStage);
  }
});
