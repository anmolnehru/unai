"""Deterministic synthetic prefix corpus, independent of baseline cases."""
import hashlib
import json
import random

SYSTEM = 'Read and retain the following material.'


def corpus(split, count, seed=20261206):
    if split not in {'train', 'validation'}:
        raise ValueError('Unknown split')
    rng = random.Random(f'{seed}:{split}')
    examples = []
    for i in range(count):
        blocks = []
        for j in range(rng.randint(5, 12)):
            name = f'{split}_{i}_{j}_{rng.getrandbits(32):08x}'
            number, other = rng.randint(10, 9999), rng.randint(10, 9999)
            # Split-specific sentence/layout families; values never shared.
            if split == 'train':
                choices = [
                    f'The identifier for project {name} is {number}. Its owner is team_{other}.',
                    f'[{name}]\nport = {number}\nretries = {other % 12}\nenabled = true',
                    f'def compute_{name}(value):\n    limit = {number}\n    return min(value + {other}, limit)',
                    f'At event {number}, worker {name} entered RUNNING. Queue depth was {other}.',
                    f'For {name}, replace the previous limit {number} with {other}. The latter is current.',
                    f'Item {name} has quantity {number}, category group_{other % 17}, and status pending.',
                ]
            else:
                choices = [
                    f'Record {name}: assigned group team_{other}; reference number {number}; approved.',
                    json.dumps({'service': name, 'listen': number, 'capacity': other, 'active': True}),
                    f'class Service_{name}:\n    threshold = {number}\n    def adjust(self, x):\n        return x * {other}',
                    f'Previously {name} used {number} units. A revision sets its allocation to {other} units.',
                ]
            blocks.append(rng.choice(choices))
        messages = [{'role': 'system', 'content': SYSTEM},
                    {'role': 'user', 'content': '\n\n'.join(blocks)}]
        examples.append({'id': f'{split}-{i:04d}', 'split': split, 'messages': messages})
    return examples


def digest(examples):
    return hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()


def main():
    """Regenerate the exact prefix corpus without models or MLX."""
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--train-count', type=int, default=1000)
    p.add_argument('--validation-count', type=int, default=100)
    p.add_argument('--seed', type=int, default=20261206)
    a = p.parse_args()
    if min(a.train_count, a.validation_count) < 1:
        p.error('Counts must be positive')
    if any((a.out_dir / (split + '.jsonl')).exists() for split in ('train', 'validation')):
        p.error('Corpus files already exist; choose another output directory')
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for split, count in [('train', a.train_count), ('validation', a.validation_count)]:
        examples = corpus(split, count, a.seed)
        path = a.out_dir / (split + '.jsonl')
        path.write_text(''.join(json.dumps(row) + '\n' for row in examples))
        print(json.dumps({'split': split, 'count': count, 'corpus_sha256': digest(examples), 'path': str(path)}))


if __name__ == '__main__':
    main()
