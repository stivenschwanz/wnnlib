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
    """Forecast and observed word log probability captured before learning."""

    predicted_word: str
    predicted_id: int
    observed_id: int
    predicted_state: int
    log_probability: float
    anomaly: bool

    @property
    def score(self):
        """Surprise of the observed word, in nats."""
        return -self.log_probability


class L3MNTP:
    """Learn from a stream of tokens and predict over the full SBWE vocabulary.

    Layer 1 retrieves Dirichlet state pseudo-counts using the previous
    embedding and belief. Layer 2 associates the resulting binary belief
    with a vector of bit counts and a total observation weight. Independent
    Beta priors give the next embedding's predictive bit probabilities.
    SBWE normalizes the resulting likelihoods over all vocabulary rows.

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
                 prior_weight=0.0, surprise_threshold=np.inf):
        """Configure the model. Call initialize() before processing words.

        Args:
            cs: Number of state categories, greater than ps.
            ps: Number of categorical draws and active bits in the cs + ps bit state belief.
            alpha_s: Positive initial Dirichlet count per state.
            az: Required number of active bits in every vocabulary row.
            dz: Embedding width, greater than az.
            kappa_z: Prior evidence per bit. The prior mean is az / dz.
            state_distance: Hamming threshold for layer 1.
            observation_distance: Hamming threshold for layer 2.
            max_contexts: Maximum number of layer 2 belief patterns.
            learning_rate: Positive observation weight for both layers.
            sub_seq_len: Number of recent word IDs defining the state.
            forgetting_factor: Retained fraction of a context's evidence
                per update, in (0, 1]. One preserves all evidence.
            temperature: Positive divisor applied to vocabulary scores.
            prior_weight: Weight of the optional smoothed training unigram
                log prior. Zero gives pure embedding likelihoods.
            surprise_threshold: Flag words above this surprise in nats.
                The default disables anomaly flags.
        """
        if not cs > ps > 0 or sub_seq_len < 2:
            raise ValueError("Require cs > ps > 0 and sub_seq_len >= 2.")
        if not 0 < az < dz:
            raise ValueError("Require 0 < az < dz for a proper Beta prior.")
        if not 0 <= state_distance <= dz + cs + ps:
            raise ValueError("Invalid state distance.")
        if not 0 <= observation_distance <= cs + ps or max_contexts < 1:
            raise ValueError("Invalid observation distance or context capacity.")
        if not 0 < forgetting_factor <= 1:
            raise ValueError("Forgetting factor must be in (0, 1].")
        for name, value in (("alpha_s", alpha_s), ("kappa_z", kappa_z),
                            ("learning_rate", learning_rate), ("temperature", temperature)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(prior_weight) or prior_weight < 0 or not surprise_threshold >= 0:
            raise ValueError("Prior weight and surprise threshold must be nonnegative.")

        self.cs = cs
        self.ps = ps
        self.alpha_s_0 = np.full(cs, alpha_s, dtype=float)
        self.az = az
        self.dz = dz
        self.kappa_z = kappa_z
        self.alpha_z_0 = kappa_z * (az / dz)
        self.beta_z_0 = kappa_z * (1 - az / dz)
        self.state_distance = state_distance
        self.observation_distance = observation_distance
        self.max_contexts = max_contexts
        self.learning_rate = learning_rate
        self.sub_seq_len = sub_seq_len
        self.forgetting_factor = forgetting_factor
        self.temperature = temperature
        self.prior_weight = prior_weight
        self.surprise_threshold = surprise_threshold
        self.codec = None

    def initialize(self, embeddings=None, *, word_counts=None):
        """Start a fresh stream with a loaded SBWE instance or binary text file.

        Defaults to the repository's GloVe file. Validation and CSR indexing
        cover every word, including those absent from the training stream.
        Reuse the loaded codec across runs. If prior_weight is positive,
        provide training-only word_counts keyed by vocabulary spelling.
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

        log_prior = None
        if self.prior_weight:
            if word_counts is None:
                raise ValueError("Supply training word_counts when prior_weight is positive.")
            frequencies = np.fromiter((word_counts.get(w, 0) for w in codec.words), dtype=float)
            if not np.isfinite(frequencies).all() or np.any(frequencies < 0):
                raise ValueError("Word counts must be finite and nonnegative.")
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
        self.sub_seqs = {self.curr_sub_seq: 0}
        self.sub_seq_counter = 0
        self.j_n_1 = 0
        prior = self.alpha_s_0.copy()
        prior[0] += self.learning_rate
        self.bs_n_n_1, _, _ = BitUtils.belief(self.cs, self.ps, prior)
        self.pis_n_1_n = None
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

    def _state_input(self):
        return np.concatenate((self.z_n, self.bs_n_n_1))

    def _forecast_bits(self):
        """Sample the state belief and integrate out the Bernoulli parameters."""
        alpha_s = self.wnn_layer1.recall(self._state_input())[0]
        belief, _, self.pis_n_1_n = BitUtils.belief(self.cs, self.ps, alpha_s)
        counts, total = self.wnn_layer2.recall(belief)
        alpha_z = self.alpha_z_0 + counts
        beta_z = self.beta_z_0 + (total - counts)
        self.bit_probabilities = alpha_z / (self.kappa_z + total)
        return np.log(alpha_z) - np.log(beta_z)

    def predict(self):
        """Return (word, probability) for the highest-scoring vocabulary row.

        Each call samples a fresh hidden belief without advancing the stream.
        log_word_probabilities holds normalized log probabilities in words
        order. Use handle() alone when evaluating the next observation.
        """
        self._check_vocabulary()
        self.log_word_probabilities = self.codec.score_vocabulary(
            self._forecast_bits(), temperature=self.temperature, log_prior=self.log_prior,
        )
        best = int(self.log_word_probabilities.argmax())
        return self.words[best], float(np.exp(self.log_word_probabilities[best]))

    def _update(self, vector, word_id):
        """Update the Dirichlet state, then learn under its reconstructed belief."""
        self.curr_sub_seq = (word_id,) + self.curr_sub_seq[:-1]
        if self.curr_sub_seq not in self.sub_seqs:
            self.sub_seq_counter += self.ps
            if self.sub_seq_counter >= self.cs:
                self.sub_seq_counter = (self.sub_seq_counter + 1) % self.cs
            self.sub_seqs[self.curr_sub_seq] = self.sub_seq_counter
        self.j_n_1 = self.sub_seqs[self.curr_sub_seq]

        state_input = self._state_input()
        alpha_s = self.wnn_layer1.recall(state_input)[0]
        alpha_s[self.j_n_1] += self.learning_rate
        self.wnn_layer1.learn(state_input, alpha_s)
        self.bs_n_n_1, _, _ = BitUtils.belief(self.cs, self.ps, alpha_s)
        self.wnn_layer2.update(self.bs_n_n_1, np.flatnonzero(vector), self.learning_rate)
        self.z_n = vector
        self.n_1 += 1

    def learn(self, word):
        """Warm up on one word without the cost of vocabulary scoring.

        Preserve the same belief sampling and recall frequencies as handle().
        No word distribution is available for this step.
        """
        vector, word_id = self.encode(word)
        self._forecast_bits()
        self.log_word_probabilities = None
        self._update(vector, word_id)

    def handle(self, word):
        """Score one incoming token before learning it and return a TokenResult.

        The observed log probability is in natural units. Its negative is
        the surprise used for both anomaly detection and perplexity.
        """
        vector, observed = self.encode(word)
        predicted, _ = self.predict()
        log_probability = float(self.log_word_probabilities[observed])
        result = TokenResult(
            predicted_word=predicted, predicted_id=self.word_to_id[predicted],
            observed_id=observed, predicted_state=int(self.pis_n_1_n.argmax()),
            log_probability=log_probability, anomaly=-log_probability > self.surprise_threshold,
        )
        self._update(vector, observed)
        return result

    def memory_size(self):
        """Return used state and observation memory in MiB, excluding the vocabulary."""
        return tuple(layer.memory_stats()[0] / 1024 for layer in (self.wnn_layer1, self.wnn_layer2))
