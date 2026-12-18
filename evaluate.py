"""Freeze a deterministic replay and quantify uncertainty on paired examples."""
import json
from pathlib import Path
import numpy as np
from engine import Recognizer, scan


def caught(errors, scores, budget):
    order = np.argsort(-scores, kind="stable")
    return int(errors[order[:budget]].sum())


def benchmark(errors, confidence, risk, budget, repeats=1000):
    def delta(i):
        return (caught(errors[i], risk[i], budget) -
                caught(errors[i], -confidence[i], budget))

    n = len(errors)
    rng = np.random.default_rng(19)
    samples = [delta(rng.integers(n, size=n)) for _ in range(repeats)]
    return dict(errors=int(errors.sum()), reviewed=budget,
                baseline=caught(errors, -confidence, budget),
                hybrid=caught(errors, risk, budget),
                extra_interval=np.percentile(samples, [2.5, 97.5]).tolist())


def build(seed=42):
    m = Recognizer(seed)
    ids = m.test
    truth = m.y[ids]
    report = dict(seed=seed, split=list(map(len, m.parts)), temperature=m.temperature,
                  calibration_nll=m.nll, scenarios={})
    batches = {}
    for name, offset in [('Clean', 0), ('Mild', .5), ('Severe', 1)]:
        images = scan(m.x[ids], offset)
        label, conf, neighbor, risk, support = m.predict(images)
        report['scenarios'][name] = benchmark(label != truth, conf, risk, len(ids)//5)
        report["scenarios"][name]["support_only"] = caught(label != truth, -support, len(ids)//5)
        batches[name] = [dict(id=int(i), actual=int(y), pred=int(p), vote=int(v),
                              conf=float(c), risk=float(r), support=float(s),
                              pixels=np.rint(x.flatten()*255).astype(int).tolist())
                         for i, y, p, v, c, r, s, x in zip(ids, truth, label, neighbor,
                                                        conf, risk, support, images)]
    return report, batches


if __name__ == '__main__':
    report, batches = build()
    print(json.dumps(report, indent=2))
    Path('metrics.json').write_text(json.dumps(report, indent=2))
    page = Path('dashboard.html').read_text(encoding='utf8')
    Path('ReviewLab.html').write_text(page.replace('/*DATA*/null', json.dumps(batches)),
                                      encoding='utf8')
