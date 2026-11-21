# Retrieval tokenizer decisions

These implementation decisions apply to the retrieval fixture and are subject to review before preregistration.

- Measure chunk sizes with the MedCPT Article Encoder fast tokenizer at revision `d05a736da4bb84ee4057b7f7999485be6ed85465`. Count tokens without added special tokens. Fixed windows use offset mappings into the original source field and preserve the exact characters.
- Count delivered context with the Mistral-7B-Instruct-v0.3 tokenizer at revision `c170c708c41dac9275d15a8fff4eca08d52bab71`. Recount the entire proposed context after adding each candidate, including title headers and separators. Use a maximum of 1,024 context tokens without added special tokens.
- Examine the first 50 ranked candidates in order. Skip a candidate if the rendered context would exceed the limit and continue to the next candidate.
- Supply identical delivered context text to Mistral and Llama. Log each generator's actual token counts separately when generation is implemented. Cache context recall only for identical complete scoring inputs.
- Keep source provenance by PMID, field, and zero-based half-open character offsets. Title headers have source spans and count once in evidence coverage even if repeated. Rendering uses a newline within a candidate and a blank line between candidates. Separators count toward the budget and carry no source offsets.
- The fixture uses synthetic text and fixed ranks to verify chunk offsets, packing and coverage. The production run still needs encoder ranking, sentence and semantic chunking, reference arms, and dataset-specific rendering checks.

## Run the fixture

The fixture uses Python with `tokenizers==0.22.2`. The tokenizer files are under the project's ignored `models/tokenizers/` directory. Obtain them from the pinned [MedCPT revision](https://huggingface.co/ncbi/MedCPT-Article-Encoder/resolve/d05a736da4bb84ee4057b7f7999485be6ed85465/tokenizer.json) and [Mistral revision](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/resolve/c170c708c41dac9275d15a8fff4eca08d52bab71/tokenizer.json) if needed. The script checks the file hashes before running.

```bash
python scripts/retrieval_fixture.py \
  models/tokenizers/medcpt.json \
  models/tokenizers/mistral.json \
  outputs/retrieval/fixture.json
```
