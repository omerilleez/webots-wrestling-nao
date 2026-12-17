"""Turkish match commentary written by the robot's language model (see tiny_gpt2.py).

The robot gives the model the start of a sentence about a match event and prints the completion. This runs
in a background thread and never influences the fight; any error disables it. The decisions of the same
model are in strategist.py.
"""

import os
import queue
import threading

import numpy as np

PROMPTS = {
    'start': 'Maç başladı ve {me} robot hemen',
    'push': '{me} robot rakibini var gücüyle itti ve',
    'fall': '{me} robot yere düştü ama',
    'getup': '{me} robot ayağa kalktı ve',
    'opp_down': '{other} robot yere düştü ve {me} robot',
}


class Commentator:
    """Comments on match events in a background thread; say() never blocks the control loop."""
    MIN_GAP = 3.0  # s of simulated time between two comments

    def __init__(self, my_color, write, tok, model):
        names = {'red': 'Kırmızı', 'blue': 'Mavi'}
        self.me = names[my_color]
        self.other = names['blue' if my_color == 'red' else 'red']
        self.write = write
        self.jobs = queue.Queue(maxsize=1)
        self.last = -10.0
        self.ready = False
        self.tok, self.model = tok, model
        self.enabled = os.environ.get('COMMENTARY', '1') != '0' and model is not None
        if self.enabled:
            threading.Thread(target=self._run, daemon=True).start()

    def say(self, event, t):
        if not self.enabled or t - self.last < self.MIN_GAP:
            return
        try:
            self.jobs.put_nowait((event, t))
            self.last = t
        except queue.Full:
            pass  # still busy with the previous comment

    def _run(self):
        try:
            tok, model = self.tok, self.model
            rng = np.random.default_rng(7)
            # tokens with transcript markup of the training data (*CHI:, tabs, line breaks, digits)
            banned = np.array([any(ch in tok.decode([i]) for ch in '*:\t\n0123456789"()[]_<>') or any(ch.isupper() for ch in tok.decode([i]))
                               for i in range(model.wte.shape[0])])
            self.ready = True
            while True:
                event, t = self.jobs.get()
                prompt = PROMPTS[event].format(me=self.me, other=self.other)
                ids = tok.encode(prompt)

                def stop(out):
                    return len(out) >= 4 and any(c in tok.decode(out[-1:]) for c in '.!?')

                text = tok.decode(model.generate(ids, max_new=24, rng=rng, stop=stop, banned=banned))
                self.write(f'[yorum {t:5.1f}s] {prompt}{text}')
        except Exception as e:  # never let the commentator disturb the robot
            self.enabled = False
            self.write(f'[yorum] kapatıldı: {e!r}')
