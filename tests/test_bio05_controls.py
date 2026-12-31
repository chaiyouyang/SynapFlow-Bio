"""CPU-only isolation tests. Never run the archived E2 workloads."""
import pytest
import torch

from synapflow_bio.bio05 import Bio05Config, Bio05CorticoIndexSubstrate, HippocampalIndexPool05


def _cfg():
    return Bio05Config(device="cpu", n_idx=128, k_target=8, competition_mode="continuous_topk")


def test_independent_retrieval_and_cortical_injection(monkeypatch):
    sub = Bio05CorticoIndexSubstrate(_cfg())
    h = sub.hip
    # Force a known, nonzero value. A silent fixture could falsely pass both cuts.
    h.w_v_e[:, :8] = 1
    def compete(key):
        active = torch.zeros(h.cfg.n_idx)
        active[:8] = 1
        return active, active / 8, 8

    monkeypatch.setattr(h, "run_competition", compete)
    for read, inject in [(True, True), (False, True), (True, False), (False, False)]:
        sub.step_char_frame(sub.codec.space_id, allow_hip_write=False,
                            allow_hip_read=read, allow_hip_injection=inject)
        assert (h.last_v_hat.norm().item() > 0) == read
        assert (sub.last_retrieval_drive_norm > 0) == (read and inject)
        assert h.last_k_act == 8
        if not read:
            assert not any(x.any() for x in (h._exc_delay_val, h._inh_interneuron_in,
                                              h._inh_interneuron_state))
    assert h.w_v_e[:, :8].eq(1).all()


def test_prompt_and_episode_clear_centers_without_erasing_stored_values():
    h = HippocampalIndexPool05(_cfg())
    for reset in (h.reset_key_context, h.reset_episodic_transient):
        h.c_sal_bar.fill_(3)
        h.c_frame_bar.fill_(7)
        h.last_c_key.fill_(1)
        h.w_v_e.fill_(1)
        reset()
        for t in (h.c_sal_bar, h.c_frame_bar, h.last_c_key):
            assert not t.any()
        assert bool(h.w_v_e.any()) == (reset == h.reset_key_context)


def test_snapshot_replays_temporal_noise_and_pending_spikes():
    h = HippocampalIndexPool05(_cfg())
    a = torch.linspace(0, 1, h.cfg.n_ctx_slow)
    b = torch.linspace(1, 0, h.cfg.n_ctx_fast)
    h.w_v_e.fill_(0.5)
    h.w_h2i.fill_(0.1)
    h.enqueue_retrieval_burst_tick6(h.update_key_context(a, b, 3.0))
    h.sleep_mark.fill_(1)
    snap = h.snapshot_episodic()

    def advance():
        h.step_retrieval_interneuron_tick7()
        h.readout_hip_val_tick8()
        h.enqueue_retrieval_burst_tick6(h.update_key_context(b, a, 1.0))
        return h.snapshot_episodic()

    expected = advance()
    h.reset_episodic_transient()
    h.restore_episodic(snap)
    actual = advance()
    for name, x in expected.items():
        y = actual[name]
        assert (torch.equal(x, y) if torch.is_tensor(x) else x == y), name
    with pytest.raises(ValueError):
        h.restore_episodic({"step_counter": 0})


def test_e2_entrypoints_are_frozen():
    from scripts import run_bio05_e2_bio051, run_bio05_e2_oneshot
    for script in (run_bio05_e2_oneshot, run_bio05_e2_bio051):
        with pytest.raises(SystemExit, match="E2 frozen"):
            script.main()
