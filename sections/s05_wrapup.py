# %% id=a9bc5287 [markdown]
# ## Recommended Metrics Summary (Include in Brief Analysis)
#
# 1. **Domain Perplexity (required)**: Base vs CPT on held-out 10% domain split.
# 2. **PPL Reduction % (required)**: `((PPL_base - PPL_cpt) / PPL_base) * 100`.
# 3. **Instruction Quality (recommended)**: ROUGE-L / BERTScore (if reference responses are available).
# 4. **Faithfulness Audit (recommended)**: manual support check on random sample.
# 5. **Forgetting Check (required qualitative)**: side-by-side general prompts with verdict.
# 6. **Efficiency Metrics (recommended)**: training time, memory peak, tokens/sec.

# %% id=99ac5643 [markdown]
# ## Team Assignment Template (4 Members)
#
# - **Member 1**: Data collection, extraction, cleaning stats and impact analysis
# - **Member 2**: Tokenization, packing, architecture audit, baseline outputs
# - **Member 3**: CPT training, loss curve, perplexity and forgetting evaluation
# - **Member 4**: Instruction dataset generation, QLoRA SFT, routing chat demo
#
# All members jointly review final notebook, charts, and brief conclusions.

# %% id=f5dd6ef4 [markdown]
# ## Final Checklist
#
# - [ ] Cleaning counts before/after each step
# - [ ] Largest-impact cleaning step identified
# - [ ] BOS/EOS tokenization + fixed-length packing done
# - [ ] Token stats table generated
# - [ ] Architecture audit table generated
# - [ ] Baseline domain prompts saved
# - [ ] CPT loss callback + curve plotted
# - [ ] CPT checkpoint + tokenizer saved
# - [ ] Base vs CPT perplexity table generated
# - [ ] Catastrophic forgetting table generated
# - [ ] Instruction train/eval JSONL produced
# - [ ] QLoRA adapter trained and saved
# - [ ] Final model comparison table generated
# - [ ] Routing chat demo shown
# - [ ] Brief analysis included
