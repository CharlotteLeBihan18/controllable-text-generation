"""Controlled generation methods: FUDGE (week 2) and PPLM (later).

Nothing is implemented yet. Summary of the two methods, to guide the work:

* **FUDGE** (Yang & Klein, 2021): at every decoding step, take GPT-2's top-k
  candidate next tokens, ask a small classifier "if I add this token, how
  likely is the finished text to be positive?", and multiply GPT-2's
  probability by that score. GPT-2 itself is never changed.

* **PPLM** (Dathathri et al., 2020): at every step, use the gradient of an
  attribute classifier to nudge GPT-2's hidden states (its key/value cache)
  towards the target attribute, then generate from the nudged states.
"""
