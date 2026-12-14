"""Turkish match commentator built on a very small language model.

Model: BabyLM-community/tur-baseline-small (GPT-2, 4 layers, 17M parameters, BabyBabelLM Turkish data),
stored as float16 in llm/weights.npz and run with numpy only (no extra library in the Docker image).
It only completes sentences: the robot gives it the start of a sentence about a match event and prints
the completion. It runs in a background thread and never influences the fight; any error disables it.
"""

import json
import os
import queue
import re
import threading

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'llm')
PROMPTS = {
    'start': 'Maç başladı ve {me} robot hemen',
    'push': '{me} robot rakibini var gücüyle itti ve',
    'fall': '{me} robot yere düştü ama',
    'getup': '{me} robot ayağa kalktı ve',
    'opp_down': '{other} robot yere düştü ve {me} robot',
}


def _bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Tokenizer:
    """GPT-2 style byte-level BPE (vocab.json + merges.txt)."""
    PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")

    def __init__(self, folder):
        with open(os.path.join(folder, 'vocab.json'), encoding='utf-8') as f:
            self.encoder = json.load(f)
        self.decoder = {v: k for k, v in self.encoder.items()}
        with open(os.path.join(folder, 'merges.txt'), encoding='utf-8') as f:
            merges = [tuple(line.split()) for line in f.read().split('\n')[1:] if line and not line.startswith('#')]
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.cache = {}

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = list(token)
        while len(word) > 1:
            pairs = [(self.ranks.get((a, b), 1e9), i) for i, (a, b) in enumerate(zip(word, word[1:]))]
            rank, i = min(pairs)
            if rank == 1e9:
                break
            word = word[:i] + [word[i] + word[i + 1]] + word[i + 2:]
        self.cache[token] = word
        return word

    def encode(self, text):
        ids = []
        for piece in self.PAT.findall(text):
            mapped = ''.join(self.byte_encoder[b] for b in piece.encode('utf-8'))
            ids += [self.encoder[t] for t in self._bpe(mapped) if t in self.encoder]
        return ids

    def decode(self, ids):
        text = ''.join(self.decoder.get(i, '') for i in ids)
        return bytes(self.byte_decoder[c] for c in text if c in self.byte_decoder).decode('utf-8', errors='replace')


class TinyGPT2:
    def __init__(self, folder):
        with open(os.path.join(folder, 'config.json')) as f:
            cfg = json.load(f)
        self.n_layer, self.n_head = cfg['n_layer'], cfg['n_head']
        self.eps = cfg.get('layer_norm_epsilon', 1e-5)
        w = np.load(os.path.join(folder, 'weights.npz'))
        self.w = {k: w[k].astype(np.float32) for k in w.files}
        self.wte = self.w['transformer.wte.weight']
        self.wpe = self.w['transformer.wpe.weight']

    def _ln(self, x, p):
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + self.eps) * self.w[p + '.weight'] + self.w[p + '.bias']

    def forward(self, ids, cache):
        """Logits of the last position; cache holds the keys/values of the previous positions."""
        start = cache[0][0].shape[1] if cache else 0
        x = self.wte[ids] + self.wpe[start:start + len(ids)]
        new_cache = []
        n, d = len(ids), x.shape[-1]
        hd = d // self.n_head
        for i in range(self.n_layer):
            p = f'transformer.h.{i}'
            h = self._ln(x, p + '.ln_1')
            qkv = h @ self.w[p + '.attn.c_attn.weight'] + self.w[p + '.attn.c_attn.bias']
            q, k, v = [t.reshape(n, self.n_head, hd).transpose(1, 0, 2) for t in np.split(qkv, 3, axis=-1)]
            if cache:
                k = np.concatenate([cache[i][0], k], axis=1)
                v = np.concatenate([cache[i][1], v], axis=1)
            new_cache.append((k, v))
            att = q @ k.transpose(0, 2, 1) / np.sqrt(hd)
            total = k.shape[1]
            mask = np.triu(np.ones((n, total), dtype=bool), k=total - n + 1)
            att = np.where(mask, -1e9, att)
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            a = (att @ v).transpose(1, 0, 2).reshape(n, d)
            x = x + a @ self.w[p + '.attn.c_proj.weight'] + self.w[p + '.attn.c_proj.bias']
            h = self._ln(x, p + '.ln_2')
            h = h @ self.w[p + '.mlp.c_fc.weight'] + self.w[p + '.mlp.c_fc.bias']
            h = 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))
            x = x + h @ self.w[p + '.mlp.c_proj.weight'] + self.w[p + '.mlp.c_proj.bias']
        x = self._ln(x[-1:], 'transformer.ln_f')
        return (x @ self.wte.T)[0], new_cache

    def generate(self, ids, max_new=20, top_k=8, rng=None, stop=None, banned=None):
        rng = rng or np.random.default_rng(0)
        logits, cache = self.forward(np.array(ids), None)
        out = []
        for _ in range(max_new):
            if banned is not None:
                logits = np.where(banned, -1e9, logits)
            top = np.argpartition(logits, -top_k)[-top_k:]
            p = np.exp(logits[top] - logits[top].max())
            tok = int(rng.choice(top, p=p / p.sum()))
            out.append(tok)
            if stop and stop(out):
                break
            logits, cache = self.forward(np.array([tok]), cache)
        return out


class Commentator:
    """Comments on match events in a background thread; say() never blocks the control loop."""
    MIN_GAP = 3.0  # s of simulated time between two comments

    def __init__(self, my_color, write):
        names = {'red': 'Kırmızı', 'blue': 'Mavi'}
        self.me = names[my_color]
        self.other = names['blue' if my_color == 'red' else 'red']
        self.write = write
        self.jobs = queue.Queue(maxsize=1)
        self.last = -10.0
        self.ready = False
        self.enabled = os.environ.get('COMMENTARY', '1') != '0' and os.path.exists(os.path.join(HERE, 'weights.npz'))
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
            tok = Tokenizer(HERE)
            model = TinyGPT2(HERE)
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
