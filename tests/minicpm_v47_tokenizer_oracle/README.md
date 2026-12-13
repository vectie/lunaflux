# MiniCPM-V 4.7 tokenizer reference replay

Run these checks on the project's designated Linux validation host from
the LunaFlux repository. The first command checks the reviewed observations,
prompt construction and failure cases using the bundled model configuration.
The second compares every encoded ID and decoded string using actual tokenizer
assets. Both tools are MoonBit. Neither needs weights, a GPU or network access
once the standard project dependencies are installed.

```sh
moon test --target native --deny-warn tests/minicpm_v47_tokenizer_oracle
moon run scripts/verify-minicpm-v47-tokenizer.mbtx "$PWD" "$PINNED_ASSETS" "$NEW_OUTPUT"
```

The asset directory must contain `config.json`, `tokenizer.json` and
`revision.txt`. Its revision file has the model identifier on line one and
the pinned revision on line two. The replay refuses an existing destination.
It writes the newly constructed corpus, a byte-for-byte copy of the upstream
capture and a new report labeled `pinned-upstream-replay-v1` only after all
1,797 input strings, 28,043 IDs and decoded outputs agree.

The corpus includes multilingual text, NFC ordering/composition, Hangul,
emoji and joiners, numeric runs, whitespace and controls, contractions, skill
JSON, special markers, separator pairs, optional system prompts and image
placeholders. LunaFlux renders the prompts before tokenization. These checks
cover tokenizer behavior on those strings. Jinja rendering, unsupported chat
profiles, all Unicode inputs, logits and GPU performance remain separate.

## Independent evidence

The original files under `target/minicpm-v47-tokenizer-upstream-v2` were
copied unchanged to [fixtures](fixtures). The input corpus came from MoonBit.
The independent expected IDs and decoded text came from
[Hugging Face tokenizers 0.23.2](https://github.com/huggingface/tokenizers/tree/v0.23.2/tokenizers)
using its Oniguruma feature. The previous offline producer is recorded by
LunaFlux commit `88e64e325c594dba21666d2d0a2b4709cb9d3f61`.
Its dependency lock SHA-256 was
`38fcb536f01c133e7ac441d76a139710c1bce65f9524788b812af0803b8968c1`.

| File | SHA-256 |
| --- | --- |
| [corpus.json](fixtures/corpus.json) | `f27db09a6b6e0bfa3ed49605a583c1fe0ddb4886149863bbd78b382d06567249` |
| [upstream.jsonl](fixtures/upstream.jsonl) | `2fd76cc24b7c31e2d90f4f448c4c6a1f44ce5453eeb6bd657053a741cb7635f0` |
| [report.json](fixtures/report.json) | `db36cc22b1f6f859d20b6f064b74eba050bffb5d73d597be8533000f995f676b` |

The selected model is `openbmb/MiniCPM-V-4.7-35B-A3B`, revision
[`98e79ba972b586ac6146d3505771ce1467e199ba`](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B/tree/98e79ba972b586ac6146d3505771ce1467e199ba).
The offline replay used a tokenizer document with SHA-256
`e4608c5d7b3f4f30ba83be16a82cdac856b2e7191d40f0a08cbacc76c2a926ee`.
This value is an association label for the parser. The loader checks declared
revision and behavior without a separate model-payload authentication pass.

## Refreshing the reference

For a new corpus, collect a separate upstream observation set before changing
the approved fixture. Use the pinned upstream library with default features
disabled and `onig` enabled. Load the original tokenizer document. Keep the
first JSONL line's implementation, version and flags. Iterate over the corpus
in order, call upstream encode with `add_special_tokens=false`, then decode
those IDs with `skip_special_tokens=false`. Write one UTF-8 JSON object per
line containing `decoded`, `ids` and `text`. Preserve NFC output even when it
differs from the input. Use LF separators and a final LF. The historical
producer used compact serde_json output with lexicographically ordered keys.

Review changed strings, upstream results, provenance, case counts and the
reference digest together. Never generate expected results from LunaFlux
or use a fresh LunaFlux report to replace the upstream observation set.
