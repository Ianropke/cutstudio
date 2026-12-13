(() => {
  const state = {
    projectId: null,
    projects: [],
    versions: [],
    versionA: null,
    versionB: null,
    showingB: false,
    selectedSegId: null,
    feedbackNotes: [],
    activeJobTimer: null,
  };

  const el = (id) => document.getElementById(id);

  function fmtTc(sec, fps = 25) {
    const s = Math.max(0, Number(sec) || 0);
    const totalFrames = Math.round(s * fps);
    const fr = totalFrames % fps;
    const totSec = Math.floor(totalFrames / fps);
    const m = Math.floor(totSec / 60);
    const rem = totSec % 60;
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}.${String(fr).padStart(2, "0")}`;
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function currentVersionObj() {
    if (state.showingB && state.versionB) return state.versionB;
    return state.versionA;
  }

  function activeSegmentAt(ver, tSec) {
    if (!ver || !ver.layout) return null;
    return ver.layout.find((it) => tSec >= it.timeline_start && tSec < it.timeline_end) || ver.layout[ver.layout.length - 1] || null;
  }

  function updateHud() {
    const video = el("video-player");
    const ver = currentVersionObj();
    if (!ver) return;
    const fps = Math.round(ver.timeline?.fps || 25);
    const t = video.currentTime || 0;
    const dur = ver.total_duration_sec || video.duration || 0;
    const item = activeSegmentAt(ver, t);

    el("hud-version").textContent = `${state.showingB ? "B" : "A"} · ${ver.id}`;
    el("hud-tc").textContent = fmtTc(t, fps);
    el("hud-clip").textContent = item ? `${item.id} (${item.scene})` : "—";
    el("meta-active-clip").textContent = item ? `Aktivt klip: ${item.id} · ${item.scene}` : "Aktivt klip: —";
    el("meta-duration").textContent = `${fmtTc(t, fps)} / ${fmtTc(dur, fps)}`;
    el("form-tc").textContent = `Ved ${fmtTc(t, fps)}`;
    el("form-clip").textContent = item ? item.id : "Intet aktivt klip";

    const scrubber = el("scrubber");
    scrubber.max = String(Math.max(1, dur));
    if (document.activeElement !== scrubber) scrubber.value = String(t);

    document.querySelectorAll("#track-v1 .seg-block").forEach((node) => {
      node.classList.toggle("active", Boolean(item && node.dataset.segId === item.id));
    });
  }

  function loadPlayerSource(preserveTime = false) {
    const video = el("video-player");
    const ver = currentVersionObj();
    const keepT = preserveTime ? video.currentTime : 0;
    const wasPlaying = !video.paused;

    if (!ver || !ver.video_url) {
      video.removeAttribute("src");
      video.load();
      el("no-video-overlay").classList.remove("hidden");
      updateHud();
      return;
    }

    el("no-video-overlay").classList.add("hidden");
    const url = `${ver.video_url}?t=${Date.now()}`;
    video.src = url;
    video.addEventListener(
      "loadedmetadata",
      () => {
        if (keepT > 0 && keepT < (video.duration || 1e9)) video.currentTime = keepT;
        if (wasPlaying) video.play().catch(() => {});
        updateHud();
      },
      { once: true }
    );
    updateHud();
  }

  function renderTimelineTracks() {
    const ver = currentVersionObj();
    const v1 = el("track-v1");
    const v2 = el("track-v2");
    const aud = el("track-audio");
    v1.innerHTML = "";
    v2.innerHTML = "";
    aud.innerHTML = "";
    if (!ver) return;

    el("btn-undo").disabled = !(ver.undo_depth > 0);
    el("timeline-summary").textContent =
      `${ver.layout.length} V1-klip · ${ver.total_duration_sec.toFixed(2)}s · ${ver.timeline.aspect_ratio} @ ${ver.timeline.fps} fps`;

    ver.layout.forEach((it) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-block" + (it.id === state.selectedSegId ? " selected" : "");
      btn.dataset.segId = it.id;
      btn.style.width = `${Math.max(112, Math.round(it.timeline_duration * 30))}px`;
      btn.innerHTML = `<span class="seg-title">${it.id}</span><span class="seg-meta">${it.timeline_duration.toFixed(2)}s · ${it.scene}</span>`;
      btn.addEventListener("click", () => {
        state.selectedSegId = it.id;
        el("video-player").currentTime = it.timeline_start;
        renderTimelineTracks();
        populateInspector(it.id);
        switchTab("inspector");
      });
      v1.appendChild(btn);
    });

    (ver.timeline.v2_titles || []).forEach((c) => {
      const chip = document.createElement("span");
      chip.className = "track-chip";
      chip.textContent = `V2: "${c.title}" (${c.start_sec.toFixed(1)}s, ${c.duration_sec.toFixed(1)}s)`;
      v2.appendChild(chip);
    });
    if (!ver.timeline.v2_titles?.length) {
      v2.innerHTML = '<span class="hint">Ingen V2-titelkort</span>';
    }

    const pushAudioChips = (label, arr) => {
      (arr || []).forEach((a) => {
        const chip = document.createElement("span");
        chip.className = "track-chip";
        const kfs = a.volume_keyframes?.length ? ` · ${a.volume_keyframes.length} duck-kfs` : "";
        chip.textContent = `${label}: ${a.id} (${a.gain_db >= 0 ? "+" : ""}${a.gain_db}dB${kfs})`;
        aud.appendChild(chip);
      });
    };
    pushAudioChips("A1 VO", ver.timeline.a1_voiceover);
    pushAudioChips("A2 SFX", ver.timeline.a2_sfx);
    pushAudioChips("A3 Musik", ver.timeline.a3_music);
    if (!aud.children.length) {
      aud.innerHTML = '<span class="hint">Kun original V1/A2 reallyd</span>';
    }
  }

  function populateInspector(segId) {
    const ver = currentVersionObj();
    const seg = ver?.timeline?.v1_segments?.find((s) => s.id === segId);
    if (!seg) {
      el("insp-empty").classList.remove("hidden");
      el("inspector-form").classList.add("hidden");
      return;
    }
    el("insp-empty").classList.add("hidden");
    el("inspector-form").classList.remove("hidden");
    el("insp-id").textContent = seg.id;
    el("insp-clip-id").textContent = seg.clip_id;
    el("insp-scene").value = seg.scene || "";
    el("insp-in").value = String(seg.in_sec);
    el("insp-out").value = String(seg.out_sec);
    el("insp-speed").value = String(seg.speed);
    el("insp-layout").value = seg.layout_mode;
    el("insp-gain").value = String(seg.audio_gain_db);
    el("insp-note").value = seg.note || "";
    el("insp-strip-wrap").classList.add("hidden");
  }

  function renderFeedbackList() {
    const list = el("feedback-list");
    list.innerHTML = "";
    state.feedbackNotes.forEach((n, idx) => {
      const li = document.createElement("li");
      li.className = "feedback-item";
      li.innerHTML = `
        <div class="feedback-item-head">
          <span><strong>${fmtTc(n.time_sec)}</strong> · ${n.category} · ${n.clip_id || "—"}</span>
          <button type="button" class="btn btn-ghost" data-del="${idx}">Slet</button>
        </div>
        <div>${n.text}</div>`;
      li.querySelector("[data-del]").addEventListener("click", async () => {
        state.feedbackNotes.splice(idx, 1);
        await saveFeedback();
        renderFeedbackList();
      });
      list.appendChild(li);
    });
  }

  async function saveFeedback() {
    const ver = currentVersionObj();
    if (!ver) return;
    await api(`/api/feedback/${state.projectId}/${ver.id}`, {
      method: "POST",
      body: JSON.stringify({ notes: state.feedbackNotes }),
    });
    el("save-status").textContent = "Gemt ✓";
    setTimeout(() => { el("save-status").textContent = ""; }, 2000);
  }

  function switchTab(name) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-pane").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${name}`);
    });
  }

  async function loadMediaList(query = "") {
    if (!state.projectId) return;
    const res = await api(`/api/media/${state.projectId}/search?q=${encodeURIComponent(query)}`);
    const box = el("media-list");
    box.innerHTML = "";
    if (!res.clips.length) {
      box.innerHTML = '<p class="hint">Ingen matchende klip fundet.</p>';
      return;
    }
    res.clips.forEach((c) => {
      const div = document.createElement("div");
      div.className = "media-item";
      div.innerHTML = `
        <div class="media-item-head">
          <strong class="mono-pill">${c.clip_id}</strong>
          <button type="button" class="btn btn-secondary">+ Tilføj</button>
        </div>
        <div class="media-item-meta">${c.media_type} · ${c.orientation} · ${c.duration_sec}s @ ${c.fps}fps</div>
        <div class="hint">${c.summary || "(ikke analyseret af Gemini endnu)"}</div>`;
      div.querySelector("button").addEventListener("click", async () => {
        const ver = currentVersionObj();
        if (!ver) return;
        await api(`/api/timeline/${state.projectId}/${ver.id}/segment/add`, {
          method: "POST",
          body: JSON.stringify({ clip_id: c.clip_id }),
        });
        await refreshState(ver.id);
        switchTab("inspector");
      });
      box.appendChild(div);
    });
  }

  async function refreshState(preferredA = null, preserveTime = false) {
    const query = state.projectId ? `?project=${encodeURIComponent(state.projectId)}` : "";
    const data = await api(`/api/state${query}`);

    if (data.empty || !data.projects?.length) {
      el("empty-state").classList.remove("hidden");
      el("workspace").classList.add("hidden");
      return;
    }

    el("empty-state").classList.add("hidden");
    el("workspace").classList.remove("hidden");
    state.projects = data.projects;
    state.projectId = data.project.id;
    state.versions = data.versions || [];

    const projSel = el("select-project");
    projSel.innerHTML = state.projects.map((p) => `<option value="${p.id}">${p.name}</option>`).join("");
    projSel.value = state.projectId;

    el("project-title").textContent = data.project.name;
    el("project-subtitle").textContent = data.project.description || data.root;
    el("stat-raw").textContent = String(data.raw_files_count);
    el("stat-indexed").textContent = String(data.indexed_clips_count);
    el("stat-cache").textContent = `${data.cache?.size_mb ?? 0} MB`;

    const selA = el("select-a");
    const selB = el("select-b");
    selA.innerHTML = state.versions.map((v) => `<option value="${v.id}">${v.id} (${v.total_duration_sec.toFixed(1)}s)</option>`).join("");
    selB.innerHTML = `<option value="">Ingen</option>` + selA.innerHTML;

    const targetA = preferredA || state.versionA?.id || state.versions[0]?.id;
    state.versionA = state.versions.find((v) => v.id === targetA) || state.versions[0] || null;
    if (state.versionA) selA.value = state.versionA.id;
    if (state.versionB) {
      state.versionB = state.versions.find((v) => v.id === state.versionB.id) || null;
      selB.value = state.versionB ? state.versionB.id : "";
    }
    el("btn-ab-toggle").disabled = !state.versionB;

    const active = currentVersionObj();
    state.feedbackNotes = active?.feedback ? [...active.feedback] : [];
    if (!state.selectedSegId && active?.layout?.length) {
      state.selectedSegId = active.layout[0].id;
    }

    loadPlayerSource(preserveTime);
    renderTimelineTracks();
    populateInspector(state.selectedSegId);
    renderFeedbackList();
    loadMediaList(el("media-query").value || "");
  }

  function bindEvents() {
    el("select-project").addEventListener("change", (e) => {
      state.projectId = e.target.value;
      state.versionA = null;
      state.versionB = null;
      state.selectedSegId = null;
      refreshState();
    });

    el("create-project-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = el("new-proj-name").value.trim();
      const ext = el("new-proj-ext").value.trim();
      const res = await api("/api/projects", {
        method: "POST",
        body: JSON.stringify({ name, external_path: ext || null }),
      });
      state.projectId = res.project.id;
      await refreshState();
    });

    el("select-a").addEventListener("change", (e) => {
      state.versionA = state.versions.find((v) => v.id === e.target.value) || null;
      state.showingB = false;
      el("btn-ab-toggle").textContent = "Viser A · Skift til B";
      loadPlayerSource(true);
      renderTimelineTracks();
      populateInspector(state.selectedSegId);
    });

    el("select-b").addEventListener("change", (e) => {
      state.versionB = state.versions.find((v) => v.id === e.target.value) || null;
      el("btn-ab-toggle").disabled = !state.versionB;
      if (!state.versionB) state.showingB = false;
    });

    el("btn-ab-toggle").addEventListener("click", () => {
      if (!state.versionB) return;
      state.showingB = !state.showingB;
      el("btn-ab-toggle").textContent = state.showingB ? "Viser B · Skift til A" : "Viser A · Skift til B";
      loadPlayerSource(true);
      renderTimelineTracks();
    });

    const video = el("video-player");
    video.addEventListener("timeupdate", updateHud);
    el("scrubber").addEventListener("input", (e) => {
      video.currentTime = Number(e.target.value);
      updateHud();
    });
    el("btn-play").addEventListener("click", () => {
      if (video.paused) {
        video.play().catch(() => {});
        el("btn-play").textContent = "Pause";
      } else {
        video.pause();
        el("btn-play").textContent = "Afspil";
      }
    });
    el("btn-prev-frame").addEventListener("click", () => { video.pause(); video.currentTime = Math.max(0, video.currentTime - 0.04); });
    el("btn-next-frame").addEventListener("click", () => { video.pause(); video.currentTime += 0.04; });
    el("btn-back-half").addEventListener("click", () => { video.currentTime = Math.max(0, video.currentTime - 0.5); });
    el("btn-fwd-half").addEventListener("click", () => { video.currentTime += 0.5; });

    el("btn-split").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const t = video.currentTime;
      const item = activeSegmentAt(ver, t);
      if (!item) return;
      try {
        await api(`/api/timeline/${state.projectId}/${ver.id}/segment/split`, {
          method: "POST",
          body: JSON.stringify({ segment_id: item.id, at_timeline_sec: t }),
        });
        await refreshState(ver.id, true);
      } catch (err) {
        alert(err.message);
      }
    });

    el("btn-undo").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      await api(`/api/timeline/${state.projectId}/${ver.id}/undo`, { method: "POST", body: "{}" });
      await refreshState(ver.id, true);
    });

    el("btn-export").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const res = await api(`/api/export/${state.projectId}/${ver.id}`, { method: "POST", body: "{}" });
      alert(`Eksporterede:\n${res.fcpxml}\n${res.otio}`);
      await refreshState(ver.id, true);
    });

    el("btn-render").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const { job_id } = await api(`/api/render/${state.projectId}/${ver.id}`, { method: "POST", body: "{}" });
      el("job-banner").classList.remove("hidden");
      clearInterval(state.activeJobTimer);
      state.activeJobTimer = setInterval(async () => {
        const job = await api(`/api/jobs/${job_id}`);
        const pct = job.total ? Math.round((job.done / job.total) * 100) : 10;
        el("job-label").textContent = job.status === "done" ? "Render færdig" : "Renderer...";
        el("job-msg").textContent = job.message || "";
        el("job-bar").style.width = `${job.status === "done" ? 100 : pct}%`;
        if (job.status === "done" || job.status === "error") {
          clearInterval(state.activeJobTimer);
          await refreshState(ver.id, true);
        }
      }, 600);
    });

    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.tab));
    });

    el("inspector-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const ver = currentVersionObj();
      if (!ver || !state.selectedSegId) return;
      await api(`/api/timeline/${state.projectId}/${ver.id}/segment/trim`, {
        method: "POST",
        body: JSON.stringify({
          segment_id: state.selectedSegId,
          scene: el("insp-scene").value,
          in_sec: Number(el("insp-in").value),
          out_sec: Number(el("insp-out").value),
          speed: Number(el("insp-speed").value),
          layout_mode: el("insp-layout").value,
          audio_gain_db: Number(el("insp-gain").value),
          note: el("insp-note").value,
        }),
      });
      await refreshState(ver.id, true);
    });

    el("btn-insp-strip").addEventListener("click", () => {
      const ver = currentVersionObj();
      const seg = ver?.timeline?.v1_segments?.find((s) => s.id === state.selectedSegId);
      if (!seg) return;
      const center = (seg.in_sec + seg.out_sec) * 0.5;
      el("insp-strip-img").src = `/api/inspect/${state.projectId}/strip?clip_id=${encodeURIComponent(seg.clip_id)}&center=${center.toFixed(2)}`;
      el("insp-strip-wrap").classList.remove("hidden");
    });

    const moveSelected = async (delta) => {
      const ver = currentVersionObj();
      if (!ver || !state.selectedSegId) return;
      const ids = ver.layout.map((x) => x.id);
      const pos = ids.indexOf(state.selectedSegId);
      const nxt = pos + delta;
      if (pos < 0 || nxt < 0 || nxt >= ids.length) return;
      [ids[pos], ids[nxt]] = [ids[nxt], ids[pos]];
      await api(`/api/timeline/${state.projectId}/${ver.id}/segment/reorder`, {
        method: "POST",
        body: JSON.stringify({ order: ids }),
      });
      await refreshState(ver.id, true);
    };
    el("btn-move-left").addEventListener("click", () => moveSelected(-1));
    el("btn-move-right").addEventListener("click", () => moveSelected(1));

    el("btn-delete-seg").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver || !state.selectedSegId) return;
      await api(`/api/timeline/${state.projectId}/${ver.id}/segment/${encodeURIComponent(state.selectedSegId)}`, {
        method: "DELETE",
      });
      state.selectedSegId = null;
      await refreshState(ver.id, true);
    });

    el("btn-media-search").addEventListener("click", () => loadMediaList(el("media-query").value));
    el("media-query").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); loadMediaList(el("media-query").value); }
    });

    el("btn-run-qa").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const rep = await api(`/api/qa/${state.projectId}/${ver.id}`, {
        method: "POST",
        body: JSON.stringify({ sibling_id: state.versionB?.id || null }),
      });
      const box = el("qa-results");
      if (!rep.issues.length) {
        box.innerHTML = `<div class="qa-issue qa-ok"><strong>Alt ok ✓</strong> (0 fejl, 0 advarsler for ${rep.timeline_id})</div>`;
      } else {
        box.innerHTML = rep.issues
          .map((i) => `<div class="qa-issue qa-${i.severity}"><strong>[${i.severity.toUpperCase()}] ${i.code}</strong>: ${i.message}</div>`)
          .join("");
      }
    });

    el("btn-run-diff").addEventListener("click", async () => {
      if (!state.versionA || !state.versionB) {
        el("diff-results").innerHTML = '<p class="hint">Vælg først en Version B i øverste bjælke.</p>';
        return;
      }
      const diff = await api(`/api/timeline/${state.projectId}/${state.versionA.id}/diff?other=${encodeURIComponent(state.versionB.id)}`);
      el("diff-results").innerHTML = `
        <div class="qa-issue qa-ok">
          <strong>Diff ${diff.from_version} → ${diff.to_version}</strong><br/>
          Varighedsændring: ${diff.duration_delta_sec >= 0 ? "+" : ""}${diff.duration_delta_sec}s ·
          Tilføjet: ${diff.added_segments.length} · Fjernet: ${diff.removed_segments.length} · Ændret: ${diff.modified_segments.length}
        </div>`;
    });

    el("feedback-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const ver = currentVersionObj();
      if (!ver) return;
      const t = video.currentTime || 0;
      const item = activeSegmentAt(ver, t);
      state.feedbackNotes.push({
        time_sec: Number(t.toFixed(2)),
        clip_id: item?.id || null,
        category: el("feedback-category").value,
        text: el("feedback-text").value.trim(),
      });
      el("feedback-text").value = "";
      await saveFeedback();
      renderFeedbackList();
    });

    el("btn-copy-prompt").addEventListener("click", async () => {
      const ver = currentVersionObj();
      const lines = [
        `Opdatér CutStudio-tidslinje '${ver?.id}' i projekt '${state.projectId}' ud fra disse noter:`,
        ...state.feedbackNotes.map((n, i) => `${i + 1}. [${fmtTc(n.time_sec)} | ${n.clip_id || "—"} | ${n.category}] ${n.text}`),
      ];
      await navigator.clipboard.writeText(lines.join("\n"));
      el("save-status").textContent = "Prompt kopieret ✓";
    });

    document.addEventListener("keydown", (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (e.code === "Space" || e.key.toLowerCase() === "k") {
        e.preventDefault();
        el("btn-play").click();
      } else if (e.key.toLowerCase() === "j") {
        video.playbackRate = 1.0;
        el("btn-back-half").click();
      } else if (e.key.toLowerCase() === "l") {
        video.playbackRate = 1.5;
        if (video.paused) el("btn-play").click();
      } else if (e.key === ",") {
        el("btn-prev-frame").click();
      } else if (e.key === ".") {
        el("btn-next-frame").click();
      } else if (e.key.toLowerCase() === "b") {
        if (!el("btn-ab-toggle").disabled) el("btn-ab-toggle").click();
      } else if (e.key.toLowerCase() === "s") {
        el("btn-split").click();
      }
    });
  }

  bindEvents();
  refreshState().catch((err) => console.error(err));
})();
