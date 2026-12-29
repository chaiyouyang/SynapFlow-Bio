async function api(path, body = null) {
  const opts = body !== null
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : { method: "GET" };
  const res = await fetch(path, opts);
  return res.json();
}

function fillInput(text, mode) {
  document.getElementById("chat-input").value = text;
  document.getElementById("mode-select").value = mode;
}

async function sendChat() {
  const inp = document.getElementById("chat-input");
  const mode = document.getElementById("mode-select").value;
  const text = inp.value.trim();
  if (!text) return;
  const data = await api("/api/chat", { text, mode });
  if (data.ok) {
    inp.value = "";
    render(data.state);
  }
}

async function runDaxDemo() {
  const seq = [
    ["A dax is a fruit.", "assertion"],
    ["A dax is blue.", "assertion"],
    ["A dax grows in valleys.", "assertion"],
    ["What is a dax?", "question"],
    ["What color is it?", "question"],
    ["Where does it grow?", "question"],
    ["How much does it weigh?", "question"],
    ["Actually, it is green.", "assertion"],
    ["What color is it now?", "question"],
    ["What is a dax?", "question"],
  ];
  for (const [text, mode] of seq) {
    await api("/api/chat", { text, mode });
  }
  const st = await api("/api/state");
  render(st);
}

async function triggerSleep(injectConflict) {
  const data = await api("/api/sleep", { inject_conflict: injectConflict });
  const r = data.sleep_result;
  const box = document.getElementById("sleep-status");
  if (r.applied) {
    box.textContent = `✅ GPU 1 影子巩固已应用 (${r.device}, ${r.ms} ms, 成熟权重未改=${r.mature_unchanged})`;
  } else {
    box.textContent = `🛡️ 已安全拦截: ${r.status || r.reason}`;
  }
  render(data.state);
}

async function resetWM() {
  const data = await api("/api/wm/reset", {});
  render(data.state);
}

async function saveSnapshot() {
  const data = await api("/api/snapshot/save", {});
  render(data.state);
}

async function rollbackSnap(id) {
  const data = await api("/api/snapshot/rollback", { snapshot_id: id });
  render(data.state);
}

function render(s) {
  const st = s.stats;
  document.getElementById("fp-pill").textContent = `成熟指纹: ${st.mature_fp16}`;
  document.getElementById("ver-pill").textContent = `版本: v${st.version_id} · 巩固: ${st.consolidation_cycles}`;
  document.getElementById("k-neurons").textContent = `${st.n_neurons} / ${st.n_neurons_max}`;
  document.getElementById("k-synapses").textContent = `${st.n_synapses_active} / ${st.n_synapses_total}`;
  document.getElementById("k-ep").textContent = `${st.ep_active_slots} / ${st.ep_max_slots}`;
  document.getElementById("k-corr").textContent = `${st.ep_corrections}`;
  document.getElementById("k-nb").textContent = `${st.newborn_recruited} / ${st.newborn_evicted}`;
  document.getElementById("k-dup").textContent = `${st.wm_dup_blocked}`;

  const wmEl = document.getElementById("wm-slots");
  wmEl.innerHTML = s.wm_slots.map((w) => `
    <div class="wm-item">
      <div style="display:flex;justify-content:space-between">
        <span>槽 #${w.slot} (${w.mode})</span>
        <span>z=${w.z.toFixed(4)} · ${w.write_perm}</span>
      </div>
      <div class="bar-bg"><div class="bar-fill ${w.z > 0.5 ? 'green' : ''}" style="width:${Math.round(w.z * 100)}%"></div></div>
    </div>
  `).join("");

  const popEl = document.getElementById("pop-rates");
  popEl.innerHTML = Object.entries(s.pop_rates).map(([name, val]) => `
    <div class="pop-row">
      <span>${name}</span>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, Math.round(val * 400))}%"></div></div>
      <span>${val.toFixed(3)}</span>
    </div>
  `).join("");

  const gpuEl = document.getElementById("gpu-list");
  gpuEl.innerHTML = (s.gpu_stats || []).map((g) => {
    const pct = Math.round((g.mem_used_mib / g.mem_total_mib) * 100);
    return `
      <div class="gpu-item">
        <div style="display:flex;justify-content:space-between">
          <strong>GPU ${g.index}: ${g.name}</strong>
          <span>${g.temp_c}°C · ${g.util_pct}%</span>
        </div>
        <div>显存: ${g.mem_used_mib} / ${g.mem_total_mib} MiB (预算 ${g.budget_mib} MiB)</div>
        <div class="bar-bg"><div class="bar-fill ${pct > 75 ? 'amber' : 'green'}" style="width:${pct}%"></div></div>
      </div>
    `;
  }).join("");

  const dl = document.getElementById("dialogue-log");
  if (!s.dialogue || s.dialogue.length === 0) {
    dl.innerHTML = `<div class="msg"><div class="msg-meta">系统已用已见英文实体完成自组织预热，点击上方「一键运行 dax 教学演示」或自行输入英文句子测试未见实体。</div></div>`;
  } else {
    dl.innerHTML = s.dialogue.map((m) => {
      const cls = m.mode === "question" ? "q" : (m.mode === "hypothesis" || m.mode === "quote" ? "h" : "");
      const meta = m.mode === "question"
        ? `stop=${m.stop_reason} · 自主停止=${m.autonomous_stop} · engram=#${m.engram_id} · score=${m.score} · op_sim=${m.op_sim} · src_rel=${m.src_rel}`
        : `perm=${m.write_perm} · stored=${m.stored} · engram=#${m.engram_id} · wm_slot=${m.wm_slot} · dedup=${m.was_dedup} · corr=${m.is_correction}`;
      return `<div class="msg ${cls}"><div><strong>User:</strong> ${m.user}</div><div><strong>Bio:</strong> ${m.bio}</div><div class="msg-meta">[${m.ts}] ${meta}</div></div>`;
    }).join("");
    dl.scrollTop = dl.scrollHeight;
  }

  const snapEl = document.getElementById("snap-list");
  snapEl.innerHTML = (s.snapshots || []).slice().reverse().map((sn) => `
    <div class="snap-item">
      <span><strong>${sn.label}</strong> (v${sn.version_id}, EP=${sn.ep_active_count}, ${sn.mature_fp16})</span>
      <button onclick="rollbackSnap('${sn.id}')">回滚</button>
    </div>
  `).join("");

  const b = s.benchmarks || {};
  const lines = [];
  if (b.u0) {
    lines.push(["S 级延迟 / 峰值显存", `${b.u0.ms_per_tick} ms/tick / ${b.u0.peak_vram_mib} MiB`]);
    lines.push(["0.2-B 8/16字间隔", `${(b.u0.gap_mean.gap_8_bio_acc*100).toFixed(0)}% / ${(b.u0.gap_mean.gap_16_bio_acc*100).toFixed(0)}%`]);
    lines.push(["P0-5 100x假双源", `${b.u0.p05_fake_dual}`]);
    lines.push(["100轮 Bio0.4 R100", `${(b.u0.bio04_r100.new_success_rate*100).toFixed(0)}% / ${(b.u0.bio04_r100.anchor_retention_rate*100).toFixed(0)}%`]);
  }
  if (b.u1_u2) {
    lines.push(["U1 精确 / <EOS> 停", `${(b.u1_u2.u1_exact_match*100).toFixed(1)}% / ${(b.u1_u2.u1_eos_stop*100).toFixed(1)}%`]);
    lines.push(["U2 未见多属性 / 拒答", `${(b.u1_u2.u2_unseen_known_exact*100).toFixed(1)}% / ${(b.u1_u2.u2_unknown_refusal*100).toFixed(1)}%`]);
    lines.push(["已见实体准确率", `${(b.u1_u2.seen_entity_acc*100).toFixed(1)}%`]);
  }
  if (b.u3_u4) {
    lines.push(["U3 更正后 / 保持 / 切换", `${(b.u3_u4.u3_post_corr*100).toFixed(1)}% / ${(b.u3_u4.u3_retention*100).toFixed(1)}% / ${(b.u3_u4.u3_distractor_switch*100).toFixed(1)}%`]);
    lines.push(["U4 共同点 / 多共享 / 同异", `${(b.u3_u4.u4_comp_common*100).toFixed(1)}% / ${(b.u3_u4.u4_comp_multi_shared*100).toFixed(1)}% / ${(b.u3_u4.u4_comp_same_diff*100).toFixed(1)}%`]);
    lines.push(["U4 Which / 硬截断", `${(b.u3_u4.u4_comp_which*100).toFixed(1)}% / ${(b.u3_u4.u4_hard_cutoff*100).toFixed(1)}%`]);
  }
  if (b.sleep_soak) {
    lines.push(["双 GPU 睡眠巩固/拦截", `${b.sleep_soak.applied} / ${b.sleep_soak.rejected} (NaN=${b.sleep_soak.nan_hits})`]);
  }
  document.getElementById("bench-box").innerHTML = lines.map(([k, v]) => `<div><span>${k}</span><strong>${v}</strong></div>`).join("") || "暂无汇总";
}

async function refresh() {
  const st = await api("/api/state");
  render(st);
}

document.getElementById("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendChat();
});
refresh();
setInterval(refresh, 5000);
