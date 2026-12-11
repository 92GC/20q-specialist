# 20Q Specialist

Multi-turn 20 Questions benchmark over 100 specialist Wikipedia-level concepts ([words.csv](words.csv)). Up to 50 turns per target against a stateless oracle (`yes`, `no`, `?`), with no tools or web search.

## Requirements

Python 3.10+ (standard library only for the core harness). All live runs default to `gpt-6.2-astra` (`low` reasoning effort) as the oracle.

## Usage

```bash
# Offline 1-target smoke test (no API key required)
python3 src/bench.py --demo

# Run all 100 targets against an OpenAI-compatible model
export OPENAI_API_KEY="your-key"
python3 src/bench.py \
  --model gpt-6.2-astra \
  --reasoning-effort xhigh \
  --output results/my-run

# Run an OpenRouter model with gpt-6.2-astra (low) answering via OpenAI
export OPENROUTER_API_KEY="your-openrouter-key"
export OPENAI_API_KEY="your-openai-key"
python3 src/bench.py \
  --api chat \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --model moonshotai/kimi-k3.1-pro \
  --answerer-api responses \
  --answerer-base-url https://api.openai.com/v1 \
  --answerer-api-key-env OPENAI_API_KEY \
  --output results/my-openrouter-run

# Rescore an existing run against words.csv
python3 src/rescore.py results/gpt-6-2-astra-xhigh --csv words.csv

# Audit uncredited explicit guesses (also runs automatically at the end of src/bench.py)
python3 src/audit_guesses.py results/amazon-ergo-1-0 --csv words.csv

# Run unit tests
python3 -m unittest discover -s tests -t . -q
```

## Layout

```text
.
├── words.csv              # 100 specialist targets across 50 domains
├── src/
│   ├── bench.py           # Benchmark runner & oracle harness
│   ├── audit_guesses.py   # Post-run strict-matching false-negative checker
│   ├── rescore.py         # Offline rescoring against words.csv
│   ├── guesser_timing.py  # Per-target timing aggregator
│   └── providers/         # CLI & subscription adapters
├── audits/                # Answer-key audit notes
├── charts/                # Benchmark charts
├── results/               # Saved transcripts (games.jsonl) & summaries
└── tests/                 # Unit tests
```

## License

MIT — see [LICENSE](LICENSE).
