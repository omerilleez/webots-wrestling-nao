"""Fine-tune the Turkish BabyLM on our own data, for two jobs at once:

1. decisions: "<situation> Karar:" -> strategy word, learned from the labelled matches of collect.py;
2. commentary: short sentences about match events, written by hand as templates below.

    python tools/llm/finetune.py --base DIR_WITH_THE_HUGGING_FACE_MODEL

Decision target: matches are noisy, so the value of each strategy in a situation is estimated first (mean
reward, pulled towards coarser averages when there are few examples). The model then learns the soft
distribution softmax(value / temperature) instead of single lucky or unlucky outcomes. The matches of
--val-fraction are kept out of the training to measure how good the choices are on unseen matches.
"""

import argparse
import collections
import itertools
import json
import os
import random
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'controllers', 'participant'))
from commentator import PROMPTS  # noqa: E402
from strategist import NAMES, WORDS  # noqa: E402
from tiny_gpt2 import Tokenizer  # noqa: E402

COMMENTS = {  # completions of the commentator's prompts
    'start': ['rakibine doğru yürüdü.', 'ringin ortasına ilerledi.', 'rakibini aramaya başladı.', 'hızlı adımlarla öne çıktı.',
              'gözünü rakibine dikti.', 'ilk hamle için yaklaştı.'],
    'push': ['onu geriye doğru sürükledi.', 'dengesini bozmaya çalıştı.', 'bir adım daha attı.', 'onu ringin kenarına yaklaştırdı.',
             'geri çekilmedi.', 'baskıyı artırdı.', 'rakibi zor durumda kaldı.'],
    'fall': ['hemen kalkmaya çalışıyor.', 'maçı bırakmıyor.', 'kısa sürede toparlanacak.', 'ayağa kalkmak için uğraşıyor.',
             'hâlâ kazanabilir.', 'pes etmiyor.'],
    'getup': ['yeniden rakibine döndü.', 'maça devam ediyor.', 'dengesini buldu.', 'tekrar saldırıya hazırlanıyor.',
              'kaldığı yerden devam etti.', 'rakibini aramaya başladı.'],
    'opp_down': ['onun kalkmasını bekliyor.', 'kazanmaya çok yakın.', 'ayakta kaldı.', 'üstünlüğü ele geçirdi.',
                 'hakemin saymasını izliyor.', 'sakince bekledi.'],
}


def comment_texts():
    for event, ends in COMMENTS.items():
        for (me, other), end in itertools.product([('Kırmızı', 'Mavi'), ('Mavi', 'Kırmızı')], ends):
            prompt = PROMPTS[event].format(me=me, other=other)
            yield prompt, ' ' + end


def parts(text):
    return [p.strip() for p in text.replace('Karar:', '').split('.') if p.strip()]


class Values:
    """Reward estimate per situation and strategy: full text -> opponent + falls -> opponent -> overall."""

    def __init__(self, rows, strength=30.0):  # strength chosen with crossval.py
        self.strength = strength
        self.sums = collections.defaultdict(lambda: [0.0, 0.0])
        base = collections.defaultdict(list)
        for r in rows:  # remove the difficulty of the opponent, which the strategy does not influence
            base[r['opp'], r['side']].append(r['reward'])
        for r in rows:
            adv = r['reward'] - np.mean(base[r['opp'], r['side']])
            for key in self.keys(r['text']):
                s = self.sums[key, r['strategy']]
                s[0] += adv
                s[1] += 1

    @staticmethod
    def keys(text):
        p = parts(text)
        return [(), (p[0],), (p[0], p[2]), tuple(p)]

    def get(self, text):
        out = []
        for n in NAMES:
            v = 0.0
            for key in self.keys(text):
                s = self.sums.get((key, n), (0.0, 0.0))
                v = (s[0] + self.strength * v) / (s[1] + self.strength)
            out.append(v)
        return np.array(out)


def choice_value(rows, choose):
    """Mean advantage of the logged decisions that agree with choose(text), weighted per strategy share."""
    base = collections.defaultdict(list)
    for r in rows:
        base[r['opp'], r['side']].append(r['reward'])
    sel = [r['reward'] - np.mean(base[r['opp'], r['side']]) for r in rows if choose(r['text']) == r['strategy']]
    return (float(np.mean(sel)) if sel else float('nan')), len(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--data', default=os.path.join(ROOT, 'tools', 'llm', 'data', 'decisions.jsonl'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'controllers', 'participant', 'llm'))
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--temperature', type=float, default=0.08)
    ap.add_argument('--val-fraction', type=float, default=0.2)
    ap.add_argument('--final', action='store_true', help='train on all matches and write the weights of the robot')
    a = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(a.data, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    matches = sorted({r['match'] for r in rows})
    random.shuffle(matches)
    val_set = set() if a.final else set(matches[:int(len(matches) * a.val_fraction)])
    train = [r for r in rows if r['match'] not in val_set]
    val = [r for r in rows if r['match'] in val_set]
    print(f'{len(matches)} matches, {len(rows)} decisions, {len({r["text"] for r in rows})} different situations')

    tok = Tokenizer(a.base)
    # gelu_new is the formula of controllers/participant/tiny_gpt2.py (the base model used the exact gelu)
    model = GPT2LMHeadModel.from_pretrained(a.base, activation_function='gelu_new').to(device)
    word_ids = torch.tensor([tok.encode(WORDS[n])[0] for n in NAMES], device=device)
    values = Values(train)
    targets = {}
    for text in {r['text'] for r in train}:
        v = values.get(text) / a.temperature
        p = np.exp(v - v.max())
        targets[text] = p / p.sum()
    comments = [(tok.encode(p), tok.encode(c)) for p, c in comment_texts()]

    def llm_choice(texts):
        model.eval()
        out = {}
        with torch.no_grad():
            for text in texts:
                z = model(torch.tensor([tok.encode(text)], device=device)).logits[0, -1]
                out[text] = NAMES[int(z[word_ids].argmax())]
        return out

    def report(name):
        rows_eval = val or train
        ch = llm_choice({r['text'] for r in rows_eval})
        v, n = choice_value(rows_eval, ch.get)
        agree = np.mean([ch[t] == NAMES[int(p.argmax())] for t, p in targets.items() if t in ch])
        print(f'{name:12s} advantage of its choices {v:+.3f} (n={n}), agreement with the table {agree:.2f}, '
              f'choices {dict(collections.Counter(ch.values()))}')

    for n in NAMES:
        v, k = choice_value(val or train, lambda t, n=n: n)
        print(f'always {n:7s} advantage {v:+.3f} (n={k})')
    report('base model')

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * (len(train) // 32 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    order = list(train)
    for epoch in range(a.epochs):
        model.train()
        random.shuffle(order)
        losses = [0.0, 0.0]
        count = 0
        for i in range(0, len(order), 32):
            if sched.last_epoch >= steps:
                break
            texts = [r['text'] for r in order[i:i + 32]]
            ids = [tok.encode(t) for t in texts]
            n = max(map(len, ids))
            x = torch.tensor([q + [0] * (n - len(q)) for q in ids], device=device)
            last = torch.tensor([len(q) - 1 for q in ids], device=device)
            z = model(x).logits[torch.arange(len(ids), device=device), last]
            # cross entropy over the whole vocabulary: the model really continues the text with the word
            y = torch.tensor(np.stack([targets[t] for t in texts]), dtype=torch.float32, device=device)
            loss_d = -(y * F.log_softmax(z, -1)[:, word_ids]).sum(-1).mean()
            batch = random.sample(comments, 8)
            n = max(len(p) + len(c) for p, c in batch)
            x = torch.tensor([p + c + [0] * (n - len(p) - len(c)) for p, c in batch], device=device)
            lab = torch.tensor([[-100] * len(p) + c + [-100] * (n - len(p) - len(c)) for p, c in batch], device=device)
            loss_c = model(x, labels=lab).loss
            opt.zero_grad()
            (loss_d + 0.5 * loss_c).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses[0] += loss_d.item()
            losses[1] += loss_c.item()
            count += 1
        print(f'epoch {epoch + 1:2d}: decision loss {losses[0] / count:.3f}, commentary loss {losses[1] / count:.3f}')
    report('fine-tuned')

    if a.final:
        state = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in model.state_dict().items()
                 if not k.startswith('lm_head') and not k.endswith(('.attn.bias', '.attn.masked_bias'))}
        os.makedirs(a.out, exist_ok=True)
        np.savez(os.path.join(a.out, 'weights.npz'), **state)
        for fn in ('vocab.json', 'merges.txt'):
            shutil.copy(os.path.join(a.base, fn), os.path.join(a.out, fn))
        with open(os.path.join(a.base, 'config.json')) as f:
            cfg = dict(json.load(f), activation_function='gelu_new')
        with open(os.path.join(a.out, 'config.json'), 'w') as f:
            json.dump(cfg, f, indent=2)
        print('written', a.out)


if __name__ == '__main__':
    main()
