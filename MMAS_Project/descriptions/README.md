# LLM class descriptions (versioned inputs)

`scripts/make_descriptions.py` writes one JSON per dataset, writer and generation here:
`<dataset>__<writer>__g<generation>.json`, e.g. `esc50__Llama-3.3-70B-Instruct__g0.json`.
The report's description anchors use Llama-3.3 70B, three generations (g0-g2), temperature 0.7, about 20
sentences per class from two role prompts (sensor, scene); the writer comparison in Sec. 5 of the report adds Gemma-2 27B, Qwen2.5 72B and
DeepSeek-V3. `<dataset>_random.json` is the random-word control of failure test F3.

The embedded descriptions used by the CPU profile are `cache/<dataset>_<encoder>_desc.npz` (listed with
their hashes in `cache/MANIFEST.json` once released; `scripts/publish_cache.sh` copies these JSON files here); these JSON files are the text they were embedded from, so that the anchors can be
re-embedded without calling an LLM again.
