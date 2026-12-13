# Bounded prompt lookup draft

`PromptLookup` proposes one token from an earlier occurrence of the current
committed suffix. It searches longest matches first, then most recent matches.
It allocates no steady-state storage and owns no device, KV, model, sampler or
completion effects. Only already-visible admitted history may be passed in.

A proposal must be verified by the target model. No match requires ordinary
decoding. `engine/greedy_verification` owns exact greedy acceptance; stochastic
speculative rejection sampling is not implemented by this helper. This package
does not by itself enable FPGA speculation or establish any acceptance rate.
