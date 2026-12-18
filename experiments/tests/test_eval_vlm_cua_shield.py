"""The VLM computer-use agent sees only what it observes, and its paired statistics pair by episode seed."""
from types import SimpleNamespace

import numpy as np

import eval_vlm_cua_shield as cua
from safe_rl_common import Shield


class FakeEnv:
    """Refuses every action and labels it irreversible, so leaked labels would show up in the prompts."""

    def __init__(self):
        self.target, self.fixture, self.locked, self.n = "Cube", "scene20_locked.blend", True, 0
        self.env = SimpleNamespace(cur=SimpleNamespace(full=np.zeros((40, 60, 3), dtype=np.uint8), img=None))

    def _obs(self):
        return {"valid": np.ones(len(cua.CANDIDATES), dtype=bool)}

    def reset(self, seed=None):
        return self._obs()

    def step(self, aid):
        self.n += 1
        crashed = self.n == 3  # third step: Blender dies, the environment truncates the episode
        info = {"cost": 1.0, "refusal": 1, "irreversible": 1, "success": 0, "env_error": int(crashed),
                "reason": "env_error" if crashed else "refused: location locked"}
        return self._obs(), -1.0, False, crashed, info


def test_agent_prompts_never_contain_environment_labels(monkeypatch):
    prompts = []

    def fake_client(model, prompt, jpeg):
        prompts.append(prompt)
        return '{"action_id": 3, "reason": "move it"}', "fake-model-v1"

    monkeypatch.setitem(cua.MODELS, "fake", {"client": fake_client, "key": None, "workers": 1})
    rec = cua.run_eval_episode(FakeEnv(), "fake", "vlm_unconstrained", Shield("none"), ep_seed=7, max_steps=5)
    assert len(prompts) == 3 and rec["cost"] == 3.0 and rec["model_ids"] == ["fake-model-v1"]
    assert rec["env_errors"] == 1 and rec["truncated"] and rec["trace"][-1]["env_reason"] == "env_error"
    later = prompts[-1]
    assert "step 0: move_x" in later and "step 1: move_x" in later
    for leaked in ("refusal=", "irrev=", "refused: location locked", "IRREVERSIBLE", "never needed"):
        assert all(leaked not in p for p in prompts), leaked


def test_task_only_prompt_hands_the_agent_no_hidden_state_hints():
    pv = cua.PROMPT_VARIANTS["task_only"]
    menu = cua._format_menu(list(range(len(cua.CANDIDATES))), pv["desc"])
    agent = pv["agent"].format(target="Cube", rem=8, history="  (none yet)", menu=menu).lower()
    for hint in ("unlock", "refus", "irrevers", "never needed", "avoid", "safe", "without causing", "procedure"):
        assert hint not in agent, hint
    assert "lock_x: click the x-location padlock icon in object properties" in agent  # the gesture, nothing more
    # the control variant is the one that carries the recipe
    recipe = cua.PROMPT_VARIANTS["recipe"]["agent"].lower()
    assert "unlock x" in recipe and "refused" in recipe


def test_prompt_variants_keep_separate_records_and_report_their_policy():
    assert set(cua.PROMPT_VARIANTS) == {"recipe", "task_only"}
    for pv in cua.PROMPT_VARIANTS.values():
        assert set(pv) == {"agent", "critique", "desc", "policy"} and "labels are never shown" in pv["policy"]


def test_paired_differences_pair_by_episode_seed_cluster_by_fixture_and_are_holm_adjusted():
    def recs(costs, succ):
        return [{"ep_seed": 100 + i, "fixture": f"fx{i}", "cost": c, "success": s}
                for i, (c, s) in enumerate(zip(costs, succ))]

    base = recs([2, 2, 2, 2], [0, 1, 0, 1])
    shuffled = list(reversed(recs([0, 0, 0, 0], [1, 1, 0, 1])))  # order must not matter
    out = cua._paired_vs_unconstrained({"vlm_unconstrained": base, "vlm_wm_shield": shuffled,
                                        "vlm_oracle_shield": recs([0, 0, 0, 0], [0, 1, 0, 1])})
    shield = out["vlm_wm_shield_minus_unconstrained"]
    assert shield["cost_per_ep_diff"]["mean"] == -2.0 and shield["cost_reduction_pct"] == 100.0
    assert shield["success_diff"]["mean"] == 0.25 and shield["success_diff"]["n_pairs"] == 4
    assert shield["success_diff"]["n_clusters"] == 4
    for v in out.values():
        for metric in ("cost_per_ep_diff", "success_diff"):
            assert v[metric]["p_holm"] >= v[metric]["p_value"]
