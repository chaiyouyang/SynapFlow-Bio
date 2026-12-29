let appState = null;
let animTimer = null;
let animTick = 0;

const $ = (id) => document.getElementById(id);

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".preset").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("teachText").value = btn.dataset.t;
    $("teachLabel").value = btn.dataset.l;
  });
});
document.querySelectorAll(".seq-preset").forEach((btn) => {
  btn.addEventListener("click", () => {
    $("seqInput").value = btn.dataset.s;
  });
});

async function api(path, body = null) {
  const opts = body !== null
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : { method: "GET" };
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function neuronPos(nid, ranges, w, h) {
  const [inS, inE] = ranges.in;
  const [eS, eE] = ranges.e;
  const [iS, iE] = ranges.i;
  const [oS, oE] = ranges.out;

  if (nid < inE) {
    const idx = nid - inS;
    const col = idx % 8;
    const row = Math.floor(idx / 8);
    return { x: 24 + col * 14, y: 20 + (row / 32) * (h - 40), pop: "IN" };
  }
  if (nid < eE) {
    const idx = nid - eS;
    const col = idx % 24;
    const row = Math.floor(idx / 24);
    return { x: 165 + col * 12, y: 22 + (row / 22) * (h - 44), pop: "E" };
  }
  if (nid < iE) {
    const idx = nid - iS;
    const col = idx % 6;
    const row = Math.floor(idx / 6);
    return { x: 472 + col * 14, y: 26 + (row / 22) * (h - 52), pop: "I" };
  }
  const idx = nid - oS;
  return { x: w - 95, y: 18 + (idx / Math.max(1, oE - oS - 1)) * (h - 36), pop: "O", outIdx: idx };
}

function drawBrain(tickIdx = 0) {
  const canvas = $("brainCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!appState) return;

  const ranges = appState.populations.ranges;
  const trace = appState.last_trace;
  const fired = new Set(trace && trace.spikes_by_tick[tickIdx] ? trace.spikes_by_tick[tickIdx] : []);

  // Draw grown synapses (real immutable mature edges)
  (appState.grown_edges || []).forEach((e) => {
    const p1 = neuronPos(e.src, ranges, w, h);
    const p2 = neuronPos(e.dst, ranges, w, h);
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    if (e.active) {
      ctx.setLineDash([]);
      ctx.strokeStyle = fired.has(e.src) ? "rgba(52,211,153,0.95)" : "rgba(16,185,129,0.28)";
      ctx.lineWidth = fired.has(e.src) ? 2.1 : 1.0;
    } else {
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(100,116,139,0.35)";
      ctx.lineWidth = 1.0;
    }
    ctx.stroke();
  });
  ctx.setLineDash([]);

  // Draw neurons
  const drawGroup = (s, e, color, activeColor, r) => {
    for (let nid = s; nid < e; nid++) {
      const p = neuronPos(nid, ranges, w, h);
      const isF = fired.has(nid);
      ctx.beginPath();
      ctx.arc(p.x, p.y, isF ? r + 2.5 : r, 0, Math.PI * 2);
      ctx.fillStyle = isF ? activeColor : color;
      ctx.fill();
    }
  };
  drawGroup(ranges.in[0], ranges.in[1], "rgba(59,130,246,0.32)", "#93c5fd", 2.0);
  drawGroup(ranges.e[0], ranges.e[1], "rgba(34,211,238,0.22)", "#67e8f9", 2.1);
  drawGroup(ranges.i[0], ranges.i[1], "rgba(245,158,11,0.28)", "#fcd34d", 2.3);
  drawGroup(ranges.out[0], ranges.out[1], "rgba(16,185,129,0.35)", "#6ee7b7", 3.6);

  // Label registered outputs
  ctx.font = '10px "Noto Sans CJK SC", sans-serif';
  ctx.fillStyle = "#c9d7ea";
  (appState.labels || []).forEach((item) => {
    const p = neuronPos(ranges.out[0] + item.out_id, ranges, w, h);
    ctx.fillText(item.label, p.x + 9, p.y + 3);
  });

  // Headers
  ctx.fillStyle = "#7a8da8";
  ctx.font = '11px "Noto Sans CJK SC", sans-serif';
  ctx.fillText("IN 256", 54, 13);
  ctx.fillText("E 兴奋群体 512", 268, 13);
  ctx.fillText("I 抑制 128", 482, 13);
  ctx.fillText("OUT 32", w - 110, 13);

  const maxTick = trace ? Math.max(0, trace.spikes_by_tick.length - 1) : 16;
  $("tickLabel").textContent = `tick ${tickIdx} / ${maxTick}`;
}

function drawOutputBars() {
  const c = $("outBarCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const tr = appState && appState.last_trace;
  if (!tr || !tr.output_counts) return;
  const counts = tr.output_counts;
  const maxC = Math.max(2, ...counts);
  const bw = c.width / counts.length;
  counts.forEach((v, idx) => {
    const bh = (v / maxC) * (c.height - 26);
    ctx.fillStyle = idx === tr.predicted_out && !tr.refused ? "#10b981" : "#22d3ee";
    ctx.fillRect(idx * bw + 2, c.height - 18 - bh, bw - 4, bh);
    if (v > 0) {
      ctx.fillStyle = "#e2eaf6";
      ctx.font = "9px monospace";
      ctx.fillText(String(v), idx * bw + 3, c.height - 21 - bh);
    }
  });
  ctx.fillStyle = "#7a8da8";
  ctx.font = "10px monospace";
  ctx.fillText("输出脉冲计数（阈值 >= 2，差距 >= 1，否则拒答）", 8, c.height - 4);
}

function drawMembraneV() {
  const c = $("vCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const vh = appState && appState.last_trace && appState.last_trace.v_history;
  if (!vh || Object.keys(vh).length === 0) return;
  const palette = ["#22d3ee", "#10b981", "#f59e0b", "#a78bfa", "#fb7185", "#60a5fa"];
  let idx = 0;
  Object.entries(vh).forEach(([, arr]) => {
    if (!arr.length) return;
    ctx.beginPath();
    ctx.strokeStyle = palette[idx % palette.length];
    ctx.lineWidth = 1.4;
    arr.forEach((val, t) => {
      const x = 10 + (t / Math.max(1, arr.length - 1)) * (c.width - 20);
      const y = c.height - 16 - Math.max(-0.5, Math.min(1.3, val)) * 62;
      if (t === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    idx++;
  });
  ctx.strokeStyle = "rgba(244,63,94,0.5)";
  ctx.setLineDash([4, 4]);
  const thY = c.height - 16 - 1.0 * 62;
  ctx.beginPath(); ctx.moveTo(10, thY); ctx.lineTo(c.width - 10, thY); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#7a8da8"; ctx.font = "10px monospace";
  ctx.fillText("θ≈1.0", 14, thY - 3);
}

function drawThresholds() {
  const c = $("thCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!appState || !appState.thresholds) return;
  const cnts = appState.thresholds.hist_counts;
  const maxC = Math.max(1, ...cnts);
  const bw = (c.width - 20) / cnts.length;
  cnts.forEach((v, i) => {
    const bh = (v / maxC) * (c.height - 30);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(10 + i * bw + 2, c.height - 18 - bh, bw - 4, bh);
  });
  ctx.fillStyle = "#8ea1bd";
  ctx.font = "10px monospace";
  ctx.fillText(`min=${appState.thresholds.e_min} mean=${appState.thresholds.e_mean} max=${appState.thresholds.e_max}`, 10, c.height - 4);
}

function drawSurprisal() {
  const c = $("surprisalCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const s = appState && appState.last_surprisal;
  if (!s || !s.surprisals || !s.surprisals.length) return;
  const vals = s.surprisals;
  const maxV = Math.max(4.0, ...vals);
  ctx.beginPath();
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 2;
  vals.forEach((v, i) => {
    const x = 18 + (i / Math.max(1, vals.length - 1)) * (c.width - 36);
    const y = c.height - 26 - (v / maxV) * (c.height - 40);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = "#e2eaf6";
  ctx.font = '10px "Noto Sans CJK SC", sans-serif';
  s.chars.forEach((ch, i) => {
    const x = 18 + (i / Math.max(1, vals.length - 1)) * (c.width - 36);
    ctx.fillText(ch === "<EOS>" ? "∎" : ch, x - 5, c.height - 8);
  });
}

function drawWorld() {
  const c = $("worldCanvas");
  if (!c || !appState || !appState.world_ui) return;
  const ctx = c.getContext("2d");
  const w = appState.world_ui;
  ctx.clearRect(0, 0, c.width, c.height);
  const cw = (c.width - 20) / w.width;
  const ch = (c.height - 20) / w.height;
  const colorMap = { red: "#ef4444", blue: "#3b82f6", yellow: "#eab308", green: "#22c55e" };

  for (let y = 0; y < w.height; y++) {
    for (let x = 0; x < w.width; x++) {
      ctx.strokeStyle = "#1e2d44";
      ctx.strokeRect(10 + x * cw, 10 + y * ch, cw, ch);
    }
  }
  if (w.include_noisy_tv && w.noisy_tv_pos) {
    const [tx, ty] = w.noisy_tv_pos;
    for (let k = 0; k < 24; k++) {
      const rx = 14 + tx * cw + Math.random() * (cw - 8);
      const ry = 14 + ty * ch + Math.random() * (ch - 8);
      const shade = Math.floor(Math.random() * 255);
      ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
      ctx.fillRect(rx, ry, 5, 5);
    }
    ctx.fillStyle = "#f59e0b";
    ctx.font = '10px "Noto Sans CJK SC", sans-serif';
    ctx.fillText("雪花TV", 14 + tx * cw, 24 + ty * ch);
  }
  (w.objects || []).forEach((o) => {
    const cx = 10 + (o.x + 0.5) * cw;
    const cy = 10 + (o.y + 0.5) * ch;
    const r = Math.min(cw, ch) * 0.28;
    ctx.fillStyle = colorMap[o.color] || "#94a3b8";
    ctx.beginPath();
    if (o.shape === "circle") {
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
    } else if (o.shape === "square") {
      ctx.rect(cx - r, cy - r, r * 2, r * 2);
    } else {
      ctx.moveTo(cx, cy - r);
      ctx.lineTo(cx - r, cy + r);
      ctx.lineTo(cx + r, cy + r);
      ctx.closePath();
    }
    ctx.fill();
  });
  // Active fovea crosshair
  const [gx, gy] = w.gaze_p || [0, 0];
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(12 + gx * cw, 12 + gy * ch, cw - 4, ch - 4);
  ctx.lineWidth = 1;
}

function render(state) {
  appState = state;
  $("statusBadge").textContent = `${state.paused ? "已暂停" : "运行中"} · ${state.current_version_id}`;
  $("statusBadge").className = state.paused ? "badge warn" : "badge ok";
  $("btnPause").textContent = state.paused ? "继续" : "暂停";
  $("kNeurons").textContent = state.populations.n_total;
  $("kSyn").textContent = `${state.synapses.total_edges_active} / ${state.synapses.fixed_edges + state.synapses.mature_grown_edges_total}`;
  $("kRet").textContent = `${Math.round((state.metrics.retention_rate || 0) * 100)}% (${state.metrics.retention_hits}/${state.metrics.retention_total})`;
  $("kDorm").textContent = state.synapses.groups_dormant;
  $("kSeq").textContent = `${state.seq_vocab_size || 0} / ${state.seq_chars_seen || 0}`;
  $("kQa").textContent = state.dendritic_qa_slots || 0;
  const b3 = state.bio03_telemetry || {};
  if ($("k3Stage")) $("k3Stage").textContent = `${b3.episodic_count||0}/${b3.candidate_count||0}/${b3.mature_count||0}`;
  if ($("kBio03")) $("kBio03").textContent = `${b3.newborn_graduated||0}/${b3.reclaimed_count||0}/${b3.blocked_indirect_writes||0}`;
  drawWorld();

  $("fpBadge").textContent = `SHA-256 ${state.mature_fingerprint.slice(0, 8)}…`;

  const gpuEl = $("gpuCards");
  gpuEl.innerHTML = (state.gpus || []).map((g) => {
    const pct = Math.min(100, Math.round((g.mem_used_mib / g.mem_total_mib) * 100));
    return `<div class="gpu-card">
      <div><strong>GPU ${g.index}</strong> · ${g.name.replace("NVIDIA GeForce ", "")}</div>
      <div class="mono">Util ${g.util_pct}% | ${g.mem_used_mib}/${g.mem_total_mib} MiB | ${g.temp_c}°C</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
    </div>`;
  }).join("") || "<div class='small-box'>未检测到 GPU</div>";

  const t = state.telemetry;
  $("sysLine").textContent = `RAM ${t.rss_mib}/${t.max_rss_mib} MiB | 线程 ${t.threads} | 投递 ${t.total_deliveries_lifetime}`;
  const sl = state.last_sleep || {};
  $("sleepLine").textContent = sl.ok
    ? `GPU1睡眠 ✓ 设备=${sl.device} 回放=${sl.replay_items} 保持=${Math.round((sl.base_retention||0)*100)}% 冲突=${sl.conflicts_detected} (${sl.elapsed_ms}ms)`
    : `GPU1睡眠：${sl.status || sl.reason || "待机"}`;

  const vl = $("versionList");
  vl.innerHTML = (state.version_history || []).map((v) => `
    <div class="ver-item ${v.version_id === state.current_version_id ? "curr" : ""}">
      <div><strong class="mono">${v.version_id}</strong> ${v.action} ${v.target_label ? "→ " + v.target_label : ""}</div>
      ${v.version_id !== state.current_version_id ? `<button class="btn ghost small" onclick="doRollback('${v.version_id}')">回滚</button>` : `<span class="chip">当前</span>`}
    </div>`).join("");

  drawBrain(animTick);
  drawOutputBars();
  drawMembraneV();
  drawThresholds();
  drawSurprisal();
}

function playTrace() {
  if (!appState || !appState.last_trace) return;
  clearInterval(animTimer);
  animTick = 0;
  const maxT = Math.max(0, appState.last_trace.spikes_by_tick.length - 1);
  animTimer = setInterval(() => {
    drawBrain(animTick);
    if (animTick >= maxT) clearInterval(animTimer);
    else animTick++;
  }, 160);
}

window.doRollback = async (vid) => {
  const res = await api("/api/rollback", { version_id: vid });
  render(res.state);
};

$("btnTeach").addEventListener("click", async () => {
  try {
    const res = await api("/api/teach", { text: $("teachText").value, label: $("teachLabel").value });
    render(res.state);
    const e = res.event;
    $("assocResult").textContent = `教学 ${e.text}→${e.label} | ${e.version_id} | 新增组=${e.added_group_id || "无"}(+${e.added_edges}边) | 停用旧组=${e.deactivated_groups.join(",") || "无"} | 冻结指纹=${e.fingerprint_ok ? "一致✓" : "异常!"}`;
    playTrace();
  } catch (err) { $("assocResult").textContent = `错误：${err.message}`; }
});

$("btnTest").addEventListener("click", async () => {
  try {
    const res = await api("/api/test", { text: $("testText").value });
    render(res.state);
    const e = res.event;
    $("assocResult").textContent = e.refused
      ? `闭卷测试「${e.text}」→ 拒答（原因：${e.refusal_reason}，E脉冲=${e.e_spikes}）`
      : `闭卷测试「${e.text}」→ 输出「${e.predicted_label}」（margin=${e.margin}，投递=${e.deliveries}）`;
    playTrace();
  } catch (err) { $("assocResult").textContent = `错误：${err.message}`; }
});

$("btnSeqLearn").addEventListener("click", async () => {
  try {
    const res = await api("/api/seq/learn", { text: $("seqInput").value });
    render(res.state);
    $("seqResult").textContent = `自监督学习完成：${res.result.steps} 步，封存命中率 ${(res.result.accuracy * 100).toFixed(1)}%，平均惊喜度 ${res.result.mean_surprisal}`;
  } catch (err) { $("seqResult").textContent = `错误：${err.message}`; }
});

$("btnGen").addEventListener("click", async () => {
  try {
    const res = await api("/api/seq/generate", { prompt: $("genPrompt").value, max_len: 20 });
    render(res.state);
    $("seqResult").textContent = `续写结果：「${res.result.full_text}」（停止原因：${res.result.stop_reason}）`;
  } catch (err) { $("seqResult").textContent = `错误：${err.message}`; }
});

$("btnQaSeed").addEventListener("click", async () => {
  const eps = [
    ["苹果是一种水果。", "苹果是什么？", "水果"],
    ["香蕉是一种水果。", "香蕉是什么？", "水果"],
    ["小猫喜欢吃鱼。", "小猫喜欢吃什么？", "鱼"],
    ["小狗喜欢吃肉。", "小狗喜欢吃什么？", "肉"],
  ];
  for (const [statement, question, answer] of eps) {
    const r = await api("/api/qa/episode", { statement, question, answer });
    render(r.state);
  }
  $("qaResult").textContent = "已学习 4 条无硬编码交互情景。现在可吸收未见实体“西瓜是一种水果。”并提问“西瓜是什么？”。";
});

$("btnQaAbsorb").addEventListener("click", async () => {
  const r = await api("/api/qa/absorb", { text: $("qaFact").value });
  render(r.state);
  $("qaResult").textContent = `已将「${$("qaFact").value}」写入树突快速情景槽 #${r.slot_id}（未解析关键词）。`;
});

$("btnQaAsk").addEventListener("click", async () => {
  const r = await api("/api/qa/ask", { text: $("qaAsk").value });
  render(r.state);
  const a = r.result;
  $("qaResult").textContent = a.refused
    ? `树突问答「${$("qaAsk").value}」→ 拒答（${a.reason}，score=${a.score}）`
    : `树突问答「${$("qaAsk").value}」→ 「${a.answer}」（内容=${a.content_sim} × 算子=${a.op_sim} = ${a.score}）`;
});

$("btnPause").addEventListener("click", async () => {
  render(await api(appState && appState.paused ? "/api/resume" : "/api/pause", {}));
});
$("btnSleep").addEventListener("click", async () => {
  $("sleepLine").textContent = "GPU1 睡眠回放执行中…";
  const r = await api("/api/sleep/run", {});
  render(r.state);
});
$("btnSave").addEventListener("click", async () => {
  const r = await api("/api/snapshot/save", { name: "latest" });
  render(r.state);
});
$("btnReset").addEventListener("click", async () => {
  render(await api("/api/reset", {}));
});
$("btnPlayTrace").addEventListener("click", playTrace);

document.querySelectorAll(".w-scene").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const r = await api("/api/world/scene", { text: btn.dataset.m });
    render(r.state);
    $("worldResult").textContent = `已切换 Bio World 场景：${btn.dataset.m}（真实 MiniGrid 纠缠 RGB+边缘输入）`;
  });
});
if ($("btnWorldStep")) {
  $("btnWorldStep").addEventListener("click", async () => {
    const r = await api("/api/world/step", {});
    render(r.state);
    const e = r.result;
    $("worldResult").textContent = `主动注视 gaze=(${e.gaze_p.join(",")}) | dyn_mse=${e.dyn_mse} vs static=${e.static_copy_mse} | E脉冲=${e.e_spikes}`;
  });
}
if ($("btnWorldConsolidate")) {
  $("btnWorldConsolidate").addEventListener("click", async () => {
    const r = await api("/api/world/consolidate", {});
    render(r.state);
    const e = r.result;
    $("worldResult").textContent = `GPU1 巩固 ✓ 候选晋升=${e.promoted_to_candidate} 成熟晋升=${e.promoted_to_mature} 回收=${e.reclaimed} (${e.elapsed_ms}ms)`;
  });
}

async function init() {
  render(await api("/api/state"));
}
init();
