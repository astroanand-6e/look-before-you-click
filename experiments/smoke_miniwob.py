"""Smoke test: open one MiniWoB++ task headless and print observation keys."""
import time
import gymnasium
import miniwob  # noqa: F401  registers envs

gymnasium.register_envs(miniwob)
env = gymnasium.make("miniwob/click-test-2-v1", render_mode=None)
t = time.time()
obs, info = env.reset(seed=0)
print("reset s", round(time.time() - t, 2))
print("keys", list(obs.keys()))
print("utterance", obs["utterance"])
print("n dom", len(obs["dom_elements"]), "screenshot", obs["screenshot"].shape)
print("dom[0]", obs["dom_elements"][0])
print("action space", env.action_space)
env.close()
