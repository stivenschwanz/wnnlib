"""Online next-word prediction with Dirichlet states and Beta–Bernoulli observations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wnnlib.codecs.SBWE import SBWE
from wnnlib.utils.BitUtils import BitUtils
from wnnlib.vgram.VGRAMArray import VGRAMArray
from wnnlib.vgram.VGRAMCountMemory import VGRAMCountMemory


@dataclass(frozen=True)
class TokenResult:
    """One online step. predicted_state precedes observation, assigned_state uses it."""

    predicted_word: str
    predicted_id: int
    observed_id: int
    predicted_state: int
    log_probability: float
    anomaly: bool
    assigned_state: int

    @property
    def score(self):
        """Surprise of the observed word, in nats."""
        return -self.log_probability


class L3MNTP:
    """Learn from a stream of tokens and predict over the full SBWE vocabulary.

    Layer 1 retrieves Dirichlet state pseudo-counts using a sparse symbol
    of recent embeddings and the previous belief. Layer 2 associates the
    resulting binary belief with bit counts and a total weight. Independent
    Beta priors give the next embedding's predictive bit probabilities.
    SBWE normalizes the resulting likelihoods over all vocabulary rows.
    After a forecast, recalled_state_weights holds the transition counts
    above the prior for each layer 1 node. Nodes may match different keys.
    Their counts sum to recalled_state_weight. The observation weight
    retrieved from layer 2 is recalled_context_weight. These values are
    measured before learning and are zero on a miss.

    After scoring a word, distribute its weight across the top_k states
    by posterior probability. The default top_k=1 gives maximum a
    posteriori (MAP) assignment. The transition prior comes from the same
    layer 1 recall used for prediction. Each state has its own Beta–Bernoulli
    statistics, separate from layer 2's belief keys. After learn() or
    handle(), responsibilities holds the last assignment in state order.

    For the next forecast, context_frequencies holds the exponentially
    weighted bit frequencies and context_symbol holds the selected bits.
    The latest raw embedding remains available as z_n.
    Each word has a stable row ID for history and scoring. Words sharing a
    code have equal embedding likelihoods, but retain separate identities.
    Only the associative context memories have capacity limits.

    Example:
        model = L3MNTP(cs=32, ps=4, alpha_s=1, az=51, dz=1024)
        model.initialize()
        model.learn("the")
        result = model.handle("world")
        print(result.predicted_word, result.log_probability)
        word, probability = model.predict()

    For the original categorical model use SlotL3MNTP in the module of
    the same name.
    """

    def __init__(self, cs=128, ps=4, alpha_s=1.0, az=51, dz=1024, *,
                 kappa_z=100.0, state_distance=4, observation_distance=2,
                 max_contexts=4096, learning_rate=1.0, sub_seq_len=4,
                 forgetting_factor=1.0, temperature=1.0,
                 prior_weight=0.0, surprise_threshold=np.inf, likelihood_weight=1.0,
                 kappa_state=None, top_k=1, state_temperature=1.0,
                 context_decay=0.0, symbol_bits=None, learn_initial_transition=True):
        """Configure the model. Call initialize() before processing words.

        Args:
            cs: Number of state categories, greater than ps.
            ps: Number of categorical draws and active bits in the cs + ps bit state belief.
            alpha_s: Positive initial Dirichlet count per state.
            az: Required number of active bits in every vocabulary row.
            dz: Embedding width, greater than az.
            kappa_z: Prior evidence per bit. The prior mean is az / dz.
            state_distance: Hamming threshold for layer 1.
            learn_initial_transition: Store a layer 1 transition from the
                initial empty word context. If False, the first token still
                updates the state evidence, belief, layer 2 and word history.
            observation_distance: Hamming threshold for layer 2.
            max_contexts: Maximum number of layer 2 belief patterns.
            learning_rate: Positive observation weight for both layers.
            sub_seq_len: Maximum number of recent tokens in the layer 1
                context, newest first. Repeated tokens count separately.
            context_decay: Weight multiplier per token of age in [0, 1].
                Zero keeps only the latest embedding (default). One weights
                every token in the window equally.
            symbol_bits: Maximum active bits in the layer 1 context symbol.
                Defaults to az. Independent of the state assignment top_k.
            forgetting_factor: Fraction of evidence retained per context
                update, in (0, 1]. A state with responsibility r retains
                forgetting_factor ** r of its previous bit evidence.
            temperature: Positive divisor applied to vocabulary scores.
            prior_weight: Weight of the optional smoothed training unigram
                log prior. Zero gives pure embedding likelihoods.
            surprise_threshold: Flag words above this surprise in nats.
                The default disables anomaly flags.
            likelihood_weight: Nonnegative multiplier on the embedding log
                likelihood for state assignment. One uses the full likelihood.
                Zero uses the transition prior alone.
            kappa_state: Beta prior concentration for state assignment.
                Defaults to kappa_z. Does not change layer 2 predictions
                given a fixed belief and observation memory.
            top_k: Number of highest-scoring states to retain, from 1
                (hard MAP) to cs (full posterior).
            state_temperature: Positive divisor for retained state scores
                before softmax. One preserves posterior ratios. Higher
                values spread learning more evenly across retained states.
        """
        if not cs > ps > 0:
            raise ValueError("Require cs > ps > 0.")
        if not isinstance(learn_initial_transition, (bool, np.bool_)):
            raise ValueError("learn_initial_transition must be a boolean.")
        if (isinstance(sub_seq_len, bool) or not isinstance(sub_seq_len, (int, np.integer))
                or sub_seq_len < 1):
            raise ValueError("sub_seq_len must be a positive integer.")
        if not 0 <= context_decay <= 1:
            raise ValueError("context_decay must be in [0, 1].")
        if symbol_bits is None:
            symbol_bits = az
        if (isinstance(symbol_bits, bool) or not isinstance(symbol_bits, (int, np.integer))
                or not 1 <= symbol_bits <= dz):
            raise ValueError("symbol_bits must be an integer between 1 and dz.")
        if (isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer))
                or not 1 <= top_k <= cs):
            raise ValueError("top_k must be an integer between 1 and cs.")
        if not 0 < az < dz:
            raise ValueError("Require 0 < az < dz for a proper Beta prior.")
        if not 0 <= state_distance <= dz + cs + ps:
            raise ValueError("Invalid state distance.")
        if not 0 <= observation_distance <= cs + ps or max_contexts < 1:
            raise ValueError("Invalid observation distance or context capacity.")
        if not 0 < forgetting_factor <= 1:
            raise ValueError("Forgetting factor must be in (0, 1].")
        if kappa_state is None:
            kappa_state = kappa_z
        for name, value in (("alpha_s", alpha_s), ("kappa_z", kappa_z), ("kappa_state", kappa_state),
                            ("learning_rate", learning_rate), ("temperature", temperature),
                            ("state_temperature", state_temperature)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(prior_weight) or prior_weight < 0 or not surprise_threshold >= 0:
            raise ValueError("Prior weight and surprise threshold must be nonnegative.")

        if not np.isfinite(likelihood_weight) or likelihood_weight < 0:
            raise ValueError("likelihood_weight must be finite and nonnegative.")

        self.kappa_state = kappa_state
        self.likelihood_weight = likelihood_weight
        self.top_k = top_k
        self.state_temperature = state_temperature
        self.cs = cs
        self.ps = ps
        self.alpha_s_0 = np.full(cs, alpha_s, dtype=float)
        self.az = az
        self.dz = dz
        self.kappa_z = kappa_z
        self.alpha_z_0 = kappa_z * (az / dz)
        self.beta_z_0 = kappa_z * (1 - az / dz)
        self.state_distance = state_distance
        self.learn_initial_transition = learn_initial_transition
        self.observation_distance = observation_distance
        self.max_contexts = max_contexts
        self.learning_rate = learning_rate
        self.sub_seq_len = sub_seq_len
        self.context_decay = context_decay
        self.symbol_bits = symbol_bits
        self.forgetting_factor = forgetting_factor
        self.temperature = temperature
        self.prior_weight = prior_weight
        self.surprise_threshold = surprise_threshold
        self.codec = None

    def initialize(self, embeddings=None, *, word_counts=None):
        """Start a fresh stream with a loaded SBWE instance or binary text file.

        Defaults to the repository's GloVe file. Validation and CSR indexing
        cover every word, including those absent from the training stream.
        Reuse the loaded codec across runs. Optional training-only word_counts
        set the prior bit frequencies for state assignment. Without counts each
        bit starts at az / dz. Positive prior_weight also uses the counts for
        lexical scoring and requires them. Never include evaluation counts.
        """
        if isinstance(embeddings, SBWE):
            codec = embeddings
        else:
            if embeddings is None:
                embeddings = Path(__file__).resolve().parents[3] / "data" / "glove_sparse_6B_1024d.txt"
            codec = SBWE()
            codec.load(embeddings, binary=True)
        if not codec.vectors or codec.hdim != self.dz:
            raise ValueError(f"Expected a loaded SBWE vocabulary of width {self.dz}.")
        if np.any(np.diff(codec.embedding_matrix.indptr) != self.az):
            raise ValueError(f"Every word must have {self.az} active bits.")

        if self.prior_weight and word_counts is None:
            raise ValueError("Supply training word_counts when prior_weight is positive.")
        log_prior = None
        rates = np.full(self.dz, self.az / self.dz)
        if word_counts is not None:
            frequencies = np.fromiter((word_counts.get(w, 0) for w in codec.words), dtype=float)
            if not np.isfinite(frequencies).all() or np.any(frequencies < 0):
                raise ValueError("Word counts must be finite and nonnegative.")
            # One uniform pseudo-observation keeps all bit rates strictly
            # between zero and one, including bits absent from training.
            rates = (codec.embedding_matrix.T @ frequencies + rates) / (frequencies.sum() + 1)
            if self.prior_weight:
                # The denominator of the add-one prior cancels in log-softmax.
                log_prior = self.prior_weight * np.log1p(frequencies)

        self.codec = codec
        self.words = codec.words
        self.word_to_id = codec.word_to_id
        self.log_prior = log_prior
        self.wnn_layer1 = VGRAMArray(
            output_dims=(1, self.cs), pattern_length=self.dz + self.cs + self.ps,
            min_mem_size=4095, max_mem_size=4096,
            min_learn_dist=self.state_distance, max_recall_dist=self.state_distance,
            default_outputs=self.alpha_s_0, type_outputs=np.float64,
        )
        self.wnn_layer2 = VGRAMCountMemory(
            self.cs + self.ps, self.dz, self.max_contexts,
            self.observation_distance, self.forgetting_factor,
        )
        self.n_1 = 0
        self.z_n = np.zeros(self.dz, dtype=bool)
        self.curr_sub_seq = (None,) * self.sub_seq_len
        self.context_frequencies = np.zeros(self.dz)
        self.context_symbol = np.zeros(self.dz, dtype=bool)
        self.state_counts = np.zeros((self.cs, self.dz))
        self.state_totals = np.zeros(self.cs)
        self.state_alpha_0 = self.kappa_state * rates
        self.state_beta_0 = self.kappa_state * (1 - rates)
        self.j_n_1 = None
        self.responsibilities = None
        # Randomize only the order of exact ties at the soft cutoff.
        # Keep repeated queries deterministic and the MAP RNG stream intact.
        self._tie_priority = np.random.permutation(self.cs) if 1 < self.top_k < self.cs else None
        prior = self.alpha_s_0.copy()
        prior[0] += self.learning_rate
        self.bs_n_n_1, _, _ = BitUtils.belief(self.cs, self.ps, prior)
        self.pis_n_1_n = None
        self.recalled_state_weights = None
        self.recalled_state_weight = None
        self.recalled_context_weight = None
        self.bit_probabilities = None
        self.log_word_probabilities = None

    def _check_vocabulary(self):
        if self.codec is None or self.codec.words is not self.words:
            raise RuntimeError("Call initialize() before use and after reloading the vocabulary.")

    def encode(self, word):
        """Return a Boolean embedding and stable row ID without learning.

        Exact spelling takes precedence over lowercase. Unknown words raise
        ValueError before the model advances. Map them to <unk> externally
        if the vocabulary supports it.
        """
        self._check_vocabulary()
        if not isinstance(word, str):
            raise TypeError("Expected a single string token.")
        key = word if word in self.word_to_id else word.lower()
        if key not in self.word_to_id:
            raise ValueError(f"Token absent from the SBWE vocabulary: {word!r}")
        return self.codec.vectors[key].astype(bool), self.word_to_id[key]

    def decode(self, pattern):
        """Return the first exact SBWE match, or None for an absent code."""
        self._check_vocabulary()
        return self.codec.decode(pattern)

    def _advance_context(self, vector, word_id):
        """Weight recent SBWE rows by context_decay ** age, newest at age zero.

        Update the symbol only after learning the current transition, so
        layer 1 recalls and learns with the same pre-observation key.
        """
        self.z_n = vector
        self.curr_sub_seq = (word_id,) + self.curr_sub_seq[:-1]
        if self.context_decay == 0 and self.symbol_bits == self.az:
            self.context_frequencies[:] = vector
            self.context_symbol[:] = vector
            return

        # Recompute from the bounded sparse window so expired bits leave no
        # residual weight. Normalize only over observations seen so far.
        ids = [i for i in self.curr_sub_seq if i is not None]
        history = self.codec.embedding_matrix[ids, :]
        weights = self.context_decay ** np.arange(len(ids))
        counts = history.T @ weights
        self.context_frequencies[:] = counts / weights.sum()

        # CSR rows are newest first, with active bits in increasing index order.
        # First occurrence therefore breaks ties by recency, then bit index.
        bits, first = np.unique(history.indices, return_index=True)
        order = np.lexsort((first, -counts[bits]))
        selected = bits[order[:self.symbol_bits]]
        self.context_symbol.fill(False)
        self.context_symbol[selected] = counts[selected] > 0

    def _state_input(self):
        return np.concatenate((self.context_symbol, self.bs_n_n_1))

    def _forecast(self, *, score_words):
        """Return the recalled state counts used for this forecast and update."""
        alpha_s = self.wnn_layer1.recall(self._state_input())[0]
        self.recalled_state_weights = alpha_s - self.alpha_s_0
        self.recalled_state_weight = float(self.recalled_state_weights.sum())
        belief, _, self.pis_n_1_n = BitUtils.belief(self.cs, self.ps, alpha_s)
        counts, total = self.wnn_layer2.recall(belief)
        self.recalled_context_weight = total
        alpha_z = self.alpha_z_0 + counts
        beta_z = self.beta_z_0 + (total - counts)
        self.bit_probabilities = alpha_z / (self.kappa_z + total)
        self.log_word_probabilities = None
        if score_words:
            self.log_word_probabilities = self.codec.score_vocabulary(
                np.log(alpha_z) - np.log(beta_z),
                temperature=self.temperature, log_prior=self.log_prior,
            )
        return alpha_s

    def predict(self):
        """Return (word, probability) for the highest-scoring vocabulary row.

        Each call samples a fresh hidden belief without advancing the stream.
        log_word_probabilities holds normalized log probabilities in words
        order. Use handle() alone when evaluating the next observation.
        """
        self._check_vocabulary()
        self._forecast(score_words=True)
        best = int(self.log_word_probabilities.argmax())
        return self.words[best], float(np.exp(self.log_word_probabilities[best]))

    def select_hidden_state(self, vector, alpha_s):
        """Return the highest-responsibility state, breaking retained ties by index."""
        return int(self.state_responsibilities(vector, alpha_s).argmax())

    def state_responsibilities(self, vector, alpha_s):
        """Return a normalized vector of length cs without learning.

        vector is the observed embedding. alpha_s contains the positive
        layer 1 Dirichlet counts recalled before observing the word. For
        each state, combine the log prior with the weighted sum of log
        predictive probabilities for both active and inactive bits.
        Only the top_k states receive weight. MAP ties select the lowest
        index. For a soft cutoff, initialize() randomizes tie priority once.
        """
        self._check_vocabulary()
        vector = np.asarray(vector)
        alpha_s = np.asarray(alpha_s, dtype=float)
        if vector.shape != (self.dz,) or not np.all((vector == 0) | (vector == 1)):
            raise ValueError("Expected a binary vector of width dz.")
        if alpha_s.shape != (self.cs,) or not np.all(np.isfinite(alpha_s) & (alpha_s > 0)):
            raise ValueError("Expected one finite positive prior count per state.")

        # The normalizer of the transition prior is constant across states.
        scores = np.log(alpha_s)
        if self.likelihood_weight:
            evidence = np.where(
                vector,
                self.state_alpha_0 + self.state_counts,
                self.state_beta_0 + (self.state_totals[:, None] - self.state_counts),
            )
            log_likelihood = np.log(evidence).sum(axis=1) - self.dz * np.log(self.kappa_state + self.state_totals)
            scores += self.likelihood_weight * log_likelihood

        if self.top_k == 1:
            weights = np.zeros(self.cs)
            weights[scores.argmax()] = 1.0
            return weights
        if self.top_k < self.cs:
            order = np.lexsort((self._tie_priority, -scores))
            scores[order[self.top_k:]] = -np.inf
        # Center before scaling so even very small temperatures remain stable.
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp((scores - scores.max()) / self.state_temperature)
        return weights / weights.sum()

    def _update(self, vector, word_id, alpha_s):
        """Share one observation across states, then update one belief context."""
        self.responsibilities = self.state_responsibilities(vector, alpha_s)
        self.j_n_1 = int(self.responsibilities.argmax())
        active = np.flatnonzero(vector)
        states = np.flatnonzero(self.responsibilities)
        weights = self.learning_rate * self.responsibilities
        if self.forgetting_factor != 1:
            decay = self.forgetting_factor ** self.responsibilities[states]
            self.state_counts[states] *= decay[:, None]
            self.state_totals[states] *= decay
        self.state_counts[np.ix_(states, active)] += weights[states, None]
        self.state_totals += weights

        alpha_s += weights
        if self.learn_initial_transition or self.n_1 > 0:
            self.wnn_layer1.learn(self._state_input(), alpha_s)
        self.bs_n_n_1, _, _ = BitUtils.belief(self.cs, self.ps, alpha_s)
        self.wnn_layer2.update(self.bs_n_n_1, active, self.learning_rate)
        self._advance_context(vector, word_id)
        self.n_1 += 1

    def learn(self, word):
        """Warm up on one word without the cost of vocabulary scoring.

        Preserve the same belief sampling and recall frequencies as handle().
        No word distribution is available for this step.
        """
        vector, word_id = self.encode(word)
        alpha_s = self._forecast(score_words=False)
        self._update(vector, word_id, alpha_s)

    def handle(self, word):
        """Score one incoming token before learning it and return a TokenResult.

        The observed log probability is in natural units. Its negative is
        the surprise used for both anomaly detection and perplexity.
        """
        vector, observed = self.encode(word)
        alpha_s = self._forecast(score_words=True)
        predicted = int(self.log_word_probabilities.argmax())
        predicted_state = int(self.pis_n_1_n.argmax())
        log_probability = float(self.log_word_probabilities[observed])
        self._update(vector, observed, alpha_s)
        return TokenResult(
            predicted_word=self.words[predicted], predicted_id=predicted,
            observed_id=observed, predicted_state=predicted_state, assigned_state=self.j_n_1,
            log_probability=log_probability, anomaly=-log_probability > self.surprise_threshold,
        )

    def memory_size(self):
        """Return used state and observation memory in MiB, excluding the vocabulary."""
        state_bytes = (self.state_counts.nbytes + self.state_totals.nbytes
                       + self.context_frequencies.nbytes + self.context_symbol.nbytes)
        return (self.wnn_layer1.memory_stats()[0] / 1024 + state_bytes / 1024**2,
                self.wnn_layer2.memory_stats()[0] / 1024)
