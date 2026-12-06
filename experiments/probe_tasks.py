"""Probe DOM structure and step speed across representative MiniWoB++ tasks."""
import time
import gymnasium
import miniwob
from miniwob.action import ActionTypes

gymnasium.register_envs(miniwob)

TASKS = [
    "miniwob/click-checkboxes-v1",
    "miniwob/click-dialog-2-v1",
    "miniwob/click-tab-v1",
    "miniwob/click-collapsible-nodelay-v1",
    "miniwob/click-color-v1",
    "miniwob/click-shape-v1",
    "miniwob/use-slider-v1",
    "miniwob/click-menu-v1",
]

for task in TASKS:
    env = gymnasium.make(task, render_mode=None)
    t0 = time.time()
    obs, info = env.reset(seed=0)
    dt_reset = time.time() - t0
    elems = obs["dom_elements"]
    tags = {}
    for e in elems:
        tags[e["tag"]] = tags.get(e["tag"], 0) + 1
    # Test 5 random clicks via CLICK_ELEMENT
    t1 = time.time()
    n_steps = 0
    for _ in range(5):
        clickable = [e for e in obs["dom_elements"] if e["width"][0] > 0 and e["height"][0] > 0 and e["tag"] not in ("body", "html")]
        if not clickable:
            break
        target = clickable[n_steps % len(clickable)]
        action = env.unwrapped.create_action(ActionTypes.CLICK_ELEMENT, ref=target["ref"])
        obs, r, term, trunc, info = env.step(action)
        n_steps += 1
        if term or trunc:
            obs, info = env.reset(seed=n_steps)
    dt_step = (time.time() - t1) / max(n_steps, 1)
    print(f"{task:40s} reset={dt_reset:.2f}s step={dt_step*1000:.1f}ms n_dom={len(elems):2d} tags={tags}")
    env.close()
