"""Strategy decisions taken by the language model.

Every DECISION_PERIOD seconds (and right after getting up) the sensor state is written as a short Turkish
text, e.g.  "Rakip ayakta, yakın, önde. Kenar uzak. Bir kez düştüm. Yeni kalktım. Karar:"
The fine-tuned model continues it with one of the strategy words; the probabilities of these words are
compared and the most likely one is played. Walking, balance reflexes, the ring border and getting up
stay in classic code. STRATEGY selects who decides: llm (default), random:<seed> (to collect training
data) or the name of one strategy (always the same one).
"""

import json
import os
import random

import numpy as np

# strategy -> first token of its word (each word starts with a different token)
WORDS = {'saldir': ' saldır', 'yavas': ' yavaş', 'bekle': ' bekle', 'dolan': ' dolan'}
NAMES = list(WORDS)
DECISION_PERIOD = 2.0  # s


def describe(s):
    """Turkish description of the sensor state (dict made by Wrestler.situation())."""
    d, b = s['distance'], s['bearing']
    if not s['visible']:
        opp = 'Rakip görünmüyor, ' + ('solda' if b >= 0 else 'sağda')
    else:
        opp = 'Rakip ' + ('yerde' if s['lying'] else 'ayakta')
        opp += ', çok yakın' if d < 0.45 else ', yakın' if d < 0.8 else ', uzak'
        opp += ', önde' if abs(b) < 0.25 else ', solda' if b > 0 else ', sağda'
    border = 'Kenar yakın' if s['border'] is not None and s['border'] < 0.6 else 'Kenar uzak'
    n = s['recent_falls']
    falls = 'Hiç düşmedim' if n == 0 else 'Bir kez düştüm' if n == 1 else 'Çok düştüm'
    own = 'Yeni kalktım' if s['since_up'] < 3.0 else 'Dengedeyim'
    seen = 'Rakip düşmedi' if s['opp_downs'] == 0 else 'Rakip düştü'
    return f'{opp}. {border}. {falls}. {seen}. {own}. Karar:'


class Strategist:
    def __init__(self, tok, model, log_path=None):
        self.mode = os.environ.get('STRATEGY', 'llm')
        self.tok, self.model = tok, model
        if self.mode == 'llm' and model is None:
            self.mode = 'saldir'  # no model: the classic behaviour
        self.rng = random.Random(self.mode)
        self.current = 'saldir'
        self.probs = None
        self.next_time = 0.0
        self.log_file = open(log_path, 'w', encoding='utf-8') if log_path else None
        if model is not None:
            self.word_ids = [tok.encode(WORDS[n])[0] for n in NAMES]

    def restart(self):
        """Decide again at the next step (the situation changed completely)."""
        self.next_time = 0.0

    def decide(self, t, situation):
        """Current strategy; returns (name, True when it was decided just now)."""
        if t < self.next_time:
            return self.current, False
        self.next_time = t + DECISION_PERIOD
        text = describe(situation)
        if self.mode == 'llm':
            try:
                logits, _ = self.model.forward(np.array(self.tok.encode(text)), None)
                z = logits[self.word_ids]
                p = np.exp(z - z.max())
                self.probs = p / p.sum()
                self.current = NAMES[int(self.probs.argmax())]
            except Exception:  # never let the model stop the robot
                self.mode = self.current = 'saldir'
        elif self.mode.startswith('random'):
            self.current = self.rng.choice(NAMES)
        else:
            self.current = self.mode
        if self.log_file:
            self.log_file.write(json.dumps({'t': round(t, 2), 'text': text, 'strategy': self.current}, ensure_ascii=False) + '\n')
            self.log_file.flush()
        return self.current, True
