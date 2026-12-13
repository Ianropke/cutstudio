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
    fingerprint: null,
    activeJobTimer: null,
    waveform: null,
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

  function showToast(msg, { isError = false, actionLabel = null, onAction = null } = {}) {
    const stack = el("toast-stack");
    const div = document.createElement("div");
    div.className = "toast" + (isError ? " toast-err" : "");
    const span = document.createElement("span");
    span.textContent = msg;
    div.appendChild(span);
    if (actionLabel && onAction) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-secondary";
      btn.textContent = actionLabel;
      btn.addEventListener("click", () => { onAction(); div.remove(); });
      div.appendChild(btn);
    }
    stack.appendChild(div);
    setTimeout(() => div.remove(), 4800);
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
    if (state.waveform?.has_music) drawWaveform();
  }

  function drawWaveform() {
    const wrap = el("waveform-wrap");
    const canvas = el("audio-waveform-canvas");
    const wf = state.waveform;
    if (!wrap || !canvas || !wf || !wf.has_music || !wf.peaks?.length) {
      if (wrap) wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    const cssW = Math.max(240, canvas.clientWidth || wrap.clientWidth || 600);
    const cssH = 54;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const dur = Math.max(1.0, wf.total_duration_sec || wf.duration_sec || 1.0);
    const peaks = wf.peaks;
    const n = peaks.length;
    const barW = Math.max(1.5, cssW / n);
    const midY = cssH * 0.56;

    // 1. Amplitude bars
    ctx.fillStyle = "#5b7c99";
    for (let i = 0; i < n; i += 1) {
      const h = Math.max(2, peaks[i] * (cssH * 0.72));
      const x = (i / n) * cssW;
      ctx.fillRect(x, midY - h * 0.5, Math.max(1, barW - 0.8), h);
    }

    // 2. Beat ticks
    ctx.strokeStyle = "rgba(244, 198, 92, 0.55)";
    ctx.lineWidth = 1;
    (wf.beats_sec || []).forEach((bSec) => {
      const tPos = (wf.timeline_start_sec || 0) + bSec;
      if (tPos < 0 || tPos > dur) return;
      const x = (tPos / dur) * cssW;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, cssH);
      ctx.stroke();
    });

    // 3. Volume ducking envelope (orange)
    const kfs = wf.volume_keyframes || [];
    if (kfs.length) {
      ctx.strokeStyle = "#e08b4f";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      kfs.forEach((kf, idx) => {
        const x = Math.min(cssW, Math.max(0, (kf.time_sec / dur) * cssW));
        const normDb = Math.max(0, Math.min(1, 1 + (kf.gain_db || 0) / 14));
        const y = 8 + (1 - normDb) * (cssH - 18);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // 4. Live playhead
    const playT = el("video-player").currentTime || 0;
    const px = Math.min(cssW - 1, Math.max(0, (playT / dur) * cssW));
    ctx.strokeStyle = "#f4efe6";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, cssH);
    ctx.stroke();

    const kText = kfs.length ? ` · ${kfs.length} duck-kfs` : "";
    el("wf-meta").textContent = `${wf.music_id} · ~${wf.bpm} BPM${kText}`;
  }

  async function loadWaveform(ver) {
    const wrap = el("waveform-wrap");
    if (!ver || !ver.timeline?.a3_music?.length) {
      state.waveform = null;
      if (wrap) wrap.classList.add("hidden");
      return;
    }
    try {
      const wf = await api(`/api/waveform/${encodeURIComponent(state.projectId)}/${encodeURIComponent(ver.id)}`);
      state.waveform = wf;
      drawWaveform();
    } catch (_) {
      if (wrap) wrap.classList.add("hidden");
    }
  }

  function renderVersionOptions(selectEl, versions, includeNone = false) {
    const order = ["Master", "9:16 Mobil", "Scener"];
    const groups = { Master: [], "9:16 Mobil": [], Scener: [] };
    versions.forEach((v) => {
      const g = v.group && groups[v.group] ? v.group : "Scener";
      groups[g].push(v);
    });
    let html = includeNone ? '<option value="">Ingen</option>' : "";
    order.forEach((g) => {
      if (!groups[g].length) return;
      html += `<optgroup label="${g}">`;
      groups[g].forEach((v) => {
        const mark = v.needs_render ? " ●" : "";
        html += `<option value="${v.id}">${v.id} (${v.total_duration_sec.toFixed(1)}s)${mark}</option>`;
      });
      html += "</optgroup>";
    });
    selectEl.innerHTML = html;
  }

  function loadPlayerSource(preserveTime = false) {
    const video = el("video-player");
    const ver = currentVersionObj();
    const keepT = preserveTime ? video.currentTime : 0;
    const wasPlaying = !video.paused;

    el("dirty-badge").classList.toggle("hidden", !(ver && ver.needs_render));

    if (!ver || !ver.video_url) {
      video.removeAttribute("src");
      video.load();
      el("no-video-overlay").classList.remove("hidden");
      updateHud();
      return;
    }

    el("no-video-overlay").classList.add("hidden");
    const verStamp = ver.updated_at_ms || Date.now();
    video.src = `${ver.video_url}?t=${verStamp}`;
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
      btn.style.width = `${Math.max(116, Math.round(it.timeline_duration * 28))}px`;
      const thumbUrl = `/api/thumb/${encodeURIComponent(state.projectId)}/${encodeURIComponent(it.clip_id)}`;
      btn.innerHTML = `
        <img class="seg-thumb" loading="lazy" src="${thumbUrl}" alt="" />
        <span class="seg-title">${it.id}</span>
        <span class="seg-meta">${it.timeline_duration.toFixed(2)}s · ${it.scene}</span>`;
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
    if (!ver.timeline.v2_titles?.length) v2.innerHTML = '<span class="hint">Ingen V2-titelkort</span>';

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
    if (!aud.children.length) aud.innerHTML = '<span class="hint">Kun original V1/A2 reallyd</span>';

    // Opdatér musikfane-værdier fra aktiv tidslinje
    const m = ver.timeline.a3_music?.[0];
    if (m) {
      el("music-in").value = String(m.in_sec ?? 0);
      el("music-gain").value = String(m.gain_db ?? -7.5);
    }
    loadWaveform(ver);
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
    const bri = Number(seg.brightness ?? 0);
    const gam = Number(seg.gamma ?? 1.0);
    el("insp-brightness").value = String(bri);
    el("insp-brightness-val").textContent = bri.toFixed(2);
    el("insp-gamma").value = String(gam);
    el("insp-gamma-val").textContent = gam.toFixed(2);
    el("insp-stabilize").checked = Boolean(seg.stabilize);
    el("insp-note").value = seg.note || "";
    el("insp-strip-wrap").classList.add("hidden");
    el("insp-anchor-meta").classList.add("hidden");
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

  async function loadAudioFiles() {
    if (!state.projectId) return;
    const res = await api(`/api/audio-files/${state.projectId}`);
    const sel = el("music-source");
    if (!res.files.length) {
      sel.innerHTML = '<option value="">(Ingen lydfiler fundet i raw/)</option>';
      return;
    }
    const cur = currentVersionObj()?.timeline?.a3_music?.[0]?.source_path;
    sel.innerHTML = res.files.map((f) => `<option value="${f}">${f}</option>`).join("");
    if (cur && res.files.includes(cur)) sel.value = cur;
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
        <div class="hint">${c.summary || "(klar til klipning)"}</div>`;
      div.querySelector("button").addEventListener("click", async () => {
        const ver = currentVersionObj();
        if (!ver) return;
        await api(`/api/timeline/${state.projectId}/${ver.id}/segment/add`, {
          method: "POST",
          body: JSON.stringify({ clip_id: c.clip_id }),
        });
        showToast(`Tilføjede ${c.clip_id} til ${ver.id}`);
        await refreshState(ver.id, true);
        switchTab("inspector");
      });
      box.appendChild(div);
    });
  }

  async function pollBackgroundJob(jobId, onDone) {
    el("job-banner").classList.remove("hidden");
    clearInterval(state.activeJobTimer);
    state.activeJobTimer = setInterval(async () => {
      try {
        const job = await api(`/api/jobs/${jobId}`);
        const pct = job.total ? Math.round((job.done / job.total) * 100) : 15;
        el("job-label").textContent = job.status === "done" ? "Færdig" : (job.status === "error" ? "Fejl" : "Arbejder...");
        el("job-msg").textContent = job.message || "";
        el("job-bar").style.width = `${job.status === "done" ? 100 : pct}%`;
        if (job.status === "done" || job.status === "error") {
          clearInterval(state.activeJobTimer);
          if (job.status === "error") showToast(job.message || "Job fejlede", { isError: true });
          else if (onDone) await onDone(job);
        }
      } catch (err) {
        clearInterval(state.activeJobTimer);
        showToast(err.message, { isError: true });
      }
    }, 600);
  }

  async function refreshSystemModal() {
    const sys = await api("/api/system");
    const rows = [
      { ok: true, title: `CutStudio v${sys.version}`, msg: `Workspace: ${sys.workspace}` },
      { ok: sys.has_ffmpeg_full, title: "FFmpeg-full (LUT, vidstab, zscale)", msg: sys.ffmpeg_bin },
      { ok: sys.vision_matte, title: "Apple Vision Forgrundsmaske", msg: sys.vision_matte ? "Kompileret og klar" : "Bruger NumPy fallback (mangler swiftc/binary)" },
      { ok: sys.whisper_available, title: "Lokal Whisper transskription", msg: sys.whisper_available ? "mlx-whisper installeret og klar" : "Ikke installeret (valgfri til interviews: uv pip install mlx-whisper)" },
      { ok: sys.mcp_registered, title: "CutStudio MCP (31 værktøjer)", msg: sys.mcp_registered ? `${sys.mcp_command} -> ${sys.mcp_workspace}` : "Ikke registreret endnu" },
      { ok: sys.celstudio_mcp_registered, title: "CelStudio MCP (2D-animation & Freeze-Sketch)", msg: sys.celstudio_mcp_registered ? "Registreret i mcp_config.json" : "Ikke registreret endnu" },
    ];
    el("system-status-list").innerHTML = rows
      .map((r) => `<div class="qa-issue ${r.ok ? "qa-ok" : "qa-warning"}"><strong>${r.ok ? "✓" : "!"} ${r.title}</strong><br/><span class="hint">${r.msg}</span></div>`)
      .join("");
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
    state.fingerprint = data.fingerprint || null;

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
    renderVersionOptions(selA, state.versions, false);
    renderVersionOptions(selB, state.versions, true);

    const targetA = preferredA || state.versionA?.id || state.versions[0]?.id;
    state.versionA = state.versions.find((v) => v.id === targetA) || state.versions[0] || null;
    if (state.versionA) selA.value = state.versionA.id;

    // Auto-vælg forrige version i B første gang så A/B er klar med ét klik
    if (!state.versionB && state.versionA && state.versions.length > 1) {
      const sameGroupSib = state.versions.find((v) => v.id !== state.versionA.id && v.group === state.versionA.group);
      state.versionB = sameGroupSib || state.versions[1];
    } else if (state.versionB) {
      state.versionB = state.versions.find((v) => v.id === state.versionB.id) || null;
    }
    selB.value = state.versionB ? state.versionB.id : "";
    el("btn-ab-toggle").disabled = !state.versionB;

    const active = currentVersionObj();
    state.feedbackNotes = active?.feedback ? [...active.feedback] : [];
    if (!state.selectedSegId || !active?.layout?.some((x) => x.id === state.selectedSegId)) {
      state.selectedSegId = active?.layout?.[0]?.id || null;
    }

    loadPlayerSource(preserveTime);
    renderTimelineTracks();
    populateInspector(state.selectedSegId);
    renderFeedbackList();
    loadAudioFiles();
    loadMediaList(el("media-query").value || "");
  }

  async function trimByPlayhead(edge) {
    const ver = currentVersionObj();
    const video = el("video-player");
    if (!ver) return;
    const t = video.currentTime || 0;
    const item = activeSegmentAt(ver, t);
    const seg = ver.timeline?.v1_segments?.find((s) => s.id === item?.id);
    if (!item || !seg) return;
    const srcTime = Number((seg.in_sec + (t - item.timeline_start) * seg.speed).toFixed(2));
    const payload = { segment_id: seg.id };
    if (edge === "in") {
      if (srcTime >= seg.out_sec - 0.08) return showToast("Ind-punkt kan ikke overstige ud-punkt", { isError: true });
      payload.in_sec = srcTime;
    } else {
      if (srcTime <= seg.in_sec + 0.08) return showToast("Ud-punkt kan ikke ligge før ind-punkt", { isError: true });
      payload.out_sec = srcTime;
    }
    await api(`/api/timeline/${state.projectId}/${ver.id}/segment/trim`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    showToast(`${edge === "in" ? "Ind" : "Ud"}-punkt sat på ${seg.id} (${srcTime.toFixed(2)}s)`);
    await refreshState(ver.id, true);
  }

  function bindEvents() {
    el("select-project").addEventListener("change", (e) => {
      state.projectId = e.target.value;
      state.versionA = null;
      state.versionB = null;
      state.selectedSegId = null;
      refreshState();
    });

    const handleProjectCreate = async (name, ext, desc = "") => {
      const res = await api("/api/projects", {
        method: "POST",
        body: JSON.stringify({ name, external_path: ext || null, description: desc }),
      });
      state.projectId = res.project.id;
      state.versionA = null;
      state.versionB = null;
      el("modal-project").classList.add("hidden");
      showToast(`Projekt '${res.project.name}' åbnet`);
      await refreshState();
    };

    el("empty-project-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      await handleProjectCreate(el("empty-proj-name").value.trim(), el("empty-proj-ext").value.trim());
    });

    el("modal-project-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      await handleProjectCreate(el("mp-name").value.trim(), el("mp-ext").value.trim(), el("mp-desc").value.trim());
    });

    el("btn-open-project-modal").addEventListener("click", () => el("modal-project").classList.remove("hidden"));
    el("btn-open-system-modal").addEventListener("click", async () => {
      el("modal-system").classList.remove("hidden");
      await refreshSystemModal();
    });
    document.querySelectorAll(".modal-close").forEach((b) => {
      b.addEventListener("click", () => el(b.dataset.close).classList.add("hidden"));
    });

    el("btn-register-mcp").addEventListener("click", async () => {
      const res = await api("/api/system/register-mcp", { method: "POST", body: "{}" });
      showToast(`MCP registreret i ${res.mcp_config_path}`);
      await refreshSystemModal();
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

    el("btn-clone-version").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const res = await api(`/api/timeline/${state.projectId}/create`, {
        method: "POST",
        body: JSON.stringify({ clone_from: ver.id }),
      });
      showToast(`Klonede ${ver.id} → ${res.timeline_id}`);
      await refreshState(res.timeline_id, true);
    });

    el("btn-ab-toggle").addEventListener("click", () => {
      if (!state.versionB) return;
      state.showingB = !state.showingB;
      el("btn-ab-toggle").textContent = state.showingB ? "Viser B · Skift til A" : "Viser A · Skift til B";
      loadPlayerSource(true);
      renderTimelineTracks();
    });

    const video = el("video-player");
    video.addEventListener("timeupdate", () => {
      updateHud();
      if (document.activeElement !== el("title-start")) el("title-start").value = (video.currentTime || 0).toFixed(2);
    });
    el("scrubber").addEventListener("input", (e) => {
      video.currentTime = Number(e.target.value);
      updateHud();
    });
    el("audio-waveform-canvas").addEventListener("click", (e) => {
      if (!state.waveform?.has_music) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const dur = state.waveform.total_duration_sec || video.duration || 0;
      if (dur > 0) {
        video.currentTime = ratio * dur;
        updateHud();
      }
    });
    window.addEventListener("resize", () => { if (state.waveform?.has_music) drawWaveform(); });
    el("btn-play").addEventListener("click", () => {
      if (video.paused) { video.play().catch(() => {}); el("btn-play").textContent = "Pause"; }
      else { video.pause(); el("btn-play").textContent = "Afspil"; }
    });
    el("btn-prev-frame").addEventListener("click", () => { video.pause(); video.currentTime = Math.max(0, video.currentTime - 0.04); });
    el("btn-next-frame").addEventListener("click", () => { video.pause(); video.currentTime += 0.04; });
    el("btn-back-half").addEventListener("click", () => { video.currentTime = Math.max(0, video.currentTime - 0.5); });
    el("btn-fwd-half").addEventListener("click", () => { video.currentTime += 0.5; });
    el("btn-mark-in").addEventListener("click", () => trimByPlayhead("in").catch((err) => showToast(err.message, { isError: true })));
    el("btn-mark-out").addEventListener("click", () => trimByPlayhead("out").catch((err) => showToast(err.message, { isError: true })));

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
        showToast(`Splittede ${item.id} ved ${fmtTc(t)}`);
        await refreshState(ver.id, true);
      } catch (err) {
        showToast(err.message, { isError: true });
      }
    });

    el("btn-undo").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      await api(`/api/timeline/${state.projectId}/${ver.id}/undo`, { method: "POST", body: "{}" });
      showToast(`Fortrød seneste ændring på ${ver.id}`);
      await refreshState(ver.id, true);
    });

    el("btn-export").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const res = await api(`/api/export/${state.projectId}/${ver.id}`, { method: "POST", body: "{}" });
      showToast(`Eksporterede ${ver.id}.fcpxml, .otio & .srt`, {
        actionLabel: "Åbn i Finder",
        onAction: () => api("/api/reveal", { method: "POST", body: JSON.stringify({ project: state.projectId, rel_path: res.fcpxml_rel }) }),
      });
      await refreshState(ver.id, true);
    });

    el("btn-reveal-exports").addEventListener("click", () => {
      api("/api/reveal", { method: "POST", body: JSON.stringify({ project: state.projectId, rel_path: "exports" }) })
        .catch((err) => showToast(err.message, { isError: true }));
    });

    el("btn-render").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const targetLufs = el("render-loudnorm")?.checked ? -14.0 : null;
      const { job_id } = await api(`/api/render/${state.projectId}/${ver.id}`, {
        method: "POST",
        body: JSON.stringify({ target_lufs: targetLufs }),
      });
      pollBackgroundJob(job_id, async (job) => {
        showToast(job.message || "Render færdig");
        await refreshState(ver.id, true);
      });
    });

    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.tab));
    });

    el("insp-brightness").addEventListener("input", (e) => {
      el("insp-brightness-val").textContent = Number(e.target.value).toFixed(2);
    });
    el("insp-gamma").addEventListener("input", (e) => {
      el("insp-gamma-val").textContent = Number(e.target.value).toFixed(2);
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
          brightness: Number(el("insp-brightness").value),
          gamma: Number(el("insp-gamma").value),
          stabilize: el("insp-stabilize").checked,
          note: el("insp-note").value,
        }),
      });
      showToast(`Gemte ændringer på ${state.selectedSegId}`);
      await refreshState(ver.id, true);
    });

    const applyPreset = async (onlySelected) => {
      const ver = currentVersionObj();
      if (!ver) return;
      const preset = el("insp-preset").value;
      const segIds = onlySelected && state.selectedSegId ? [state.selectedSegId] : null;
      const res = await api(`/api/timeline/${state.projectId}/${ver.id}/preset`, {
        method: "POST",
        body: JSON.stringify({ preset, segment_ids: segIds }),
      });
      showToast(`Preset '${preset}' anvendt på ${res.updated_ids.length} klip`);
      await refreshState(ver.id, true);
    };
    el("btn-apply-preset-seg").addEventListener("click", () => applyPreset(true).catch((err) => showToast(err.message, { isError: true })));
    el("btn-apply-preset-all").addEventListener("click", () => applyPreset(false).catch((err) => showToast(err.message, { isError: true })));

    el("btn-insp-strip").addEventListener("click", () => {
      const ver = currentVersionObj();
      const seg = ver?.timeline?.v1_segments?.find((s) => s.id === state.selectedSegId);
      if (!seg) return;
      const center = (seg.in_sec + seg.out_sec) * 0.5;
      el("insp-strip-img").src = `/api/inspect/${state.projectId}/strip?clip_id=${encodeURIComponent(seg.clip_id)}&center=${center.toFixed(2)}`;
      el("insp-anchor-meta").classList.add("hidden");
      el("insp-strip-wrap").classList.remove("hidden");
    });

    el("btn-insp-anchor").addEventListener("click", async () => {
      const ver = currentVersionObj();
      const seg = ver?.timeline?.v1_segments?.find((s) => s.id === state.selectedSegId);
      if (!seg) return;
      const item = ver.layout?.find((x) => x.id === seg.id);
      const tPlay = video.currentTime || 0;
      const tSrc = item && tPlay >= item.timeline_start && tPlay <= item.timeline_end
        ? seg.in_sec + (tPlay - item.timeline_start) * seg.speed
        : (seg.in_sec + seg.out_sec) * 0.5;
      const res = await api(`/api/inspect/${state.projectId}/anchor`, {
        method: "POST",
        body: JSON.stringify({ clip_id: seg.clip_id, time_sec: Number(tSrc.toFixed(2)) }),
      });
      el("insp-strip-img").src = `${res.url}?t=${Date.now()}`;
      const swatches = (res.lighting?.paletteHex || [])
        .map((hx) => `<span class="swatch-chip"><span class="swatch-dot" style="background:${hx}"></span>${hx}</span>`)
        .join("");
      const meta = el("insp-anchor-meta");
      meta.innerHTML = `${swatches}<span>Lys: ${res.lighting?.brightness ?? "?"}</span>`;
      meta.classList.remove("hidden");
      el("insp-strip-wrap").classList.remove("hidden");
      showToast(`Anker gemt: ${res.rel_path}`, {
        actionLabel: "Finder",
        onAction: () => api("/api/reveal", { method: "POST", body: JSON.stringify({ project: state.projectId, rel_path: res.rel_path }) }),
      });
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
      await api(`/api/timeline/${state.projectId}/${ver.id}/segment/${encodeURIComponent(state.selectedSegId)}`, { method: "DELETE" });
      showToast(`Slettede ${state.selectedSegId}`);
      state.selectedSegId = null;
      await refreshState(ver.id, true);
    });

    // Lyd & Tekst fane
    el("btn-analyze-music").addEventListener("click", async () => {
      const src = el("music-source").value;
      if (!src) return showToast("Vælg en musikfil i raw/ først", { isError: true });
      el("music-analysis-box").textContent = "Analyserer beats & indledende stilhed...";
      const prof = await api(`/api/beats/${state.projectId}`, {
        method: "POST",
        body: JSON.stringify({ audio_path: src }),
      });
      el("music-in").value = String(prof.recommended_in_sec);
      el("music-analysis-box").textContent =
        `Målt: ~${prof.bpm} BPM · Stilhed til ${prof.first_audible_sec}s → anbefalet start ${prof.recommended_in_sec}s`;
    });

    el("music-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const ver = currentVersionObj();
      const src = el("music-source").value;
      if (!ver || !src) return;
      const res = await api(`/api/timeline/${state.projectId}/${ver.id}/music`, {
        method: "POST",
        body: JSON.stringify({
          source_path: src,
          in_sec: Number(el("music-in").value),
          gain_db: Number(el("music-gain").value),
          auto_duck: el("music-autoduck").checked,
        }),
      });
      showToast(`Musik gemt (${res.keyframes} ducking-keyframes)`);
      await refreshState(ver.id, true);
    });

    el("title-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const ver = currentVersionObj();
      if (!ver) return;
      await api(`/api/timeline/${state.projectId}/${ver.id}/title`, {
        method: "POST",
        body: JSON.stringify({
          title: el("title-text").value,
          subtitle: el("title-sub").value || null,
          start_sec: Number(el("title-start").value),
          duration_sec: Number(el("title-dur").value),
        }),
      });
      el("title-text").value = "";
      el("title-sub").value = "";
      showToast("Titelkort tilføjet til V2");
      await refreshState(ver.id, true);
    });

    // Mediefane: Ingest & Finder
    el("btn-ingest-raw").addEventListener("click", async () => {
      const { job_id } = await api(`/api/ingest/${state.projectId}`, { method: "POST", body: "{}" });
      pollBackgroundJob(job_id, async (job) => {
        showToast(job.message || "Ingest fuldført");
        await refreshState(currentVersionObj()?.id, true);
      });
    });
    el("btn-open-raw").addEventListener("click", () => {
      api("/api/reveal", { method: "POST", body: JSON.stringify({ project: state.projectId, rel_path: "raw" }) })
        .catch((err) => showToast(err.message, { isError: true }));
    });
    el("btn-media-search").addEventListener("click", () => loadMediaList(el("media-query").value));
    el("media-query").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); loadMediaList(el("media-query").value); }
    });

    // QA & Diff
    el("btn-run-qa").addEventListener("click", async () => {
      const ver = currentVersionObj();
      if (!ver) return;
      const rep = await api(`/api/qa/${state.projectId}/${ver.id}`, {
        method: "POST",
        body: JSON.stringify({ sibling_id: state.versionB?.id || null }),
      });
      const box = el("qa-results");
      box.innerHTML = !rep.issues.length
        ? `<div class="qa-issue qa-ok"><strong>Alt ok ✓</strong> (0 fejl, 0 advarsler for ${rep.timeline_id})</div>`
        : rep.issues.map((i) => `<div class="qa-issue qa-${i.severity}"><strong>[${i.severity.toUpperCase()}] ${i.code}</strong>: ${i.message}</div>`).join("");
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

    // Feedback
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
      showToast("Agent-prompt kopieret til udklipsholder");
    });

    document.addEventListener("keydown", (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      const k = e.key.toLowerCase();
      if (e.code === "Space" || k === "k") { e.preventDefault(); el("btn-play").click(); }
      else if (k === "j") { video.playbackRate = 1.0; el("btn-back-half").click(); }
      else if (k === "l") { video.playbackRate = 1.5; if (video.paused) el("btn-play").click(); }
      else if (e.key === ",") el("btn-prev-frame").click();
      else if (e.key === ".") el("btn-next-frame").click();
      else if (k === "b" && !el("btn-ab-toggle").disabled) el("btn-ab-toggle").click();
      else if (k === "s") el("btn-split").click();
      else if (k === "i") el("btn-mark-in").click();
      else if (k === "o") el("btn-mark-out").click();
    });

    // Live auto-sync når MCP eller ekstern proces ændrer tidslinjer/eksporter
    setInterval(async () => {
      if (!state.projectId || document.visibilityState !== "visible") return;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      try {
        const fp = await api(`/api/fingerprint?project=${encodeURIComponent(state.projectId)}`);
        if (state.fingerprint && fp.fingerprint && fp.fingerprint !== state.fingerprint) {
          await refreshState(currentVersionObj()?.id, true);
          showToast("Opdateret automatisk (ekstern/MCP-ændring)");
        }
      } catch (_) {}
    }, 2500);
  }

  bindEvents();
  refreshState().catch((err) => showToast(err.message, { isError: true }));
})();
