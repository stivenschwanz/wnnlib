import gc
from pathlib import Path

import numpy as np
from wnnlib.vgram import VGRAMArray, VGRAMNode
from wnnlib.codecs.SBWE import SBWE
from wnnlib.utils.BitUtils import BitUtils


class SlotL3MNTP:
    """Fixed-slot baseline for comparisons with the full-vocabulary predictor.

    Call initialize() once, then call handle() with one token at a time in
    reading order. Each call predicts the incoming token from prior context,
    scores it, and updates the model. Call predict() after the last token
    when you want a forecast for the next, still unseen token.

    The three VGRAM layers have distinct roles. Layer 0 maps sparse binary
    word embeddings (SBWE) to memory slots. Layer 1 uses the previous word
    vector and state belief to predict a hidden state. Layer 2 maps that
    state belief to a distribution over word slots. Both distributions are
    sampled from Dirichlet priors updated with learned counts.

    The vocabulary can exceed the number of slots. Similar vectors can share
    a slot, and a full layer 0 can reuse a slot for a new word. For stable
    word probabilities, register distinct codes with encode() before scoring
    and restrict the stream to those representatives.

    Attributes:
        codec (SBWE): Vocabulary used for token lookup after initialization.
        n_1 (int): Number of tokens processed by handle() since initialization.
        z_n (numpy.ndarray): Most recent Boolean word vector, initially zeros.
        k_n (int or None): Most recent observed slot, initially None.
        pis_n_1_n (numpy.ndarray): Latest sampled state probabilities, length cs.
        piz_n_1_n (numpy.ndarray): Latest sampled slot probabilities, length cz.
            Read these immediately after predict() or handle().

    Example:
        Use the bundled GloVe vectors from a repository checkout::

            model = SlotL3MNTP(cs=32, ps=4, alphas=1.0, az=51, bz=4,
                           cz=128, dz=1024, pz=4, alphaz=1.0)
            model.initialize()
            for token in ["the", "world", "is"]:
                flag, score, guess, predicted, observed, state = model.handle(token)
                print(token, guess, model.piz_n_1_n[observed])

            pattern, slot, probability, _, _ = model.predict()
            print(model.decode(pattern), probability)
    """

    def __init__(self, cs, ps, alphas,
                 az, bz, cz, dz, pz, alphaz,
                 test=1, delta=0, tau=0.75,
                 learning_rate=1, sub_seq_len=4):
        """Configure the predictor. Call initialize() to allocate its layers.

        Args:
            cs (int): Number of hidden state categories. Must exceed ps.
            ps (int): Positive scale for rounding sampled state probabilities
                into counts. The resulting belief vector has cs + ps bits.
            alphas (float): Positive initial pseudo-count for each state.
            az (int): Required active bits per word vector, at most dz.
                Layer 0 recalls patterns within az // 4 Hamming distance.
            bz (int): Layer 0 learning distance threshold, from 1 to az // 4.
                Also contributes to the layer 1 distance threshold.
            cz (int): Number of word slots and layer 2 outputs. Must exceed pz.
            dz (int): Width of each binary embedding in bits.
            pz (int): Positive rounding scale for the slot belief. Prediction
                uses the sampled probabilities directly, before rounding.
            alphaz (float): Positive initial pseudo-count for each word slot.
            test (int): Legacy selector accepting 1 or 2. Both use tau.
            delta (int): Nonnegative legacy value retained for compatibility.
                It has no effect on scoring.
            tau (float): Anomaly threshold in [0, 1]. Defaults to 0.75.
            learning_rate (int): Positive increment for learned pseudo-counts.
            sub_seq_len (int): Number of recent slot indices used to identify
                a hidden state. Must exceed one.

        Raises:
            AssertionError: A parameter violates the constraints above.
        """

        # ----------------------------------------------------------------------
        # Check parameters
        # ----------------------------------------------------------------------

        # Check maximum number of distinct hidden state vectors against the maximum
        # number of equiprobable hypothesis in the state belief
        assert cs > ps > 0

        # Check pseudo-count parameter for the prior Dirichlet distribution
        assert alphas > 0

        # Check number of activated bits against the minimum distance between sparsely encoded observations
        assert az <= dz and az // 4 >= bz > 0

        # Check maximum number of distinct encoded observations against the maximum
        # number of equiprobable hypothesis in the observation belief
        assert cz > pz > 0

        # Check pseudo-count parameter for the prior Dirichlet distribution
        assert alphaz > 0

        # Check the test type
        assert test == 1 or test == 2

        # Validate the legacy distance parameter
        assert delta >= 0

        # Check the score threshold
        assert 1 >= tau >= 0

        # Check the learning rate
        assert learning_rate > 0

        # Check the sub_seq_len
        assert sub_seq_len > 1

        # ----------------------------------------------------------------------
        # Save the parameters
        # ----------------------------------------------------------------------
        self.cs = cs
        self.ps = ps
        self.alphas_0 = alphas * np.ones(cs, order='C', dtype=float)
        self.az = az
        self.bz = bz
        self.cz = cz
        self.dz = dz
        self.pz = pz
        self.alphaz_0 = alphaz * np.ones(cz, order='C', dtype=float)
        self.test = test
        self.delta = delta
        self.tau = tau
        self.learning_rate = learning_rate
        self.sub_seq_len = sub_seq_len

        # ----------------------------------------------------------------------
        # Initialize members
        # ----------------------------------------------------------------------
        self.wnn_layer0 = None
        self.wnn_layer1 = None
        self.wnn_layer2 = None
        self.bs_n_n_1 = None
        self.bs_n_1_n = None
        self.piz_n_1_n = None
        self.pis_n_1_n = None
        self.z_n = None
        self.k_n = None
        self.codec = None
        self._tokens = {}
        self.z_counter = 0
        self.attention = None
        self.sliding_window = None
        self.sub_seq_counter = None
        self.sub_seqs = None
        self.curr_sub_seq = None
        self.j_n_1 = None
        self.n_1 = None

    def __del__(self):
        """Release references to the vocabulary, network layers and stream state."""

        # Clean up parameters
        self.cs = None
        self.ps = None
        self.alphas_0 = None
        self.az = None
        self.bz = None
        self.cz = None
        self.dz = None
        self.pz = None
        self.alphaz_0 = None
        self.test = None
        self.delta = None
        self.tau = None
        self.learning_rate = None
        self.sub_seq_len = None

        # Clean up members
        self.wnn_layer0 = None
        self.wnn_layer1 = None
        self.wnn_layer2 = None
        self.bs_n_n_1 = None
        self.bs_n_1_n = None
        self.piz_n_1_n = None
        self.pis_n_1_n = None
        self.z_n = None
        self.k_n = None
        self.codec = None
        self._tokens = {}
        self.z_counter = 0
        self.attention = None
        self.sliding_window = None
        self.sub_seq_counter = None
        self.sub_seqs = None
        self.curr_sub_seq = None
        self.j_n_1 = None
        self.n_1 = None

        gc.collect()
        # print(gc.get_stats())

    def encode(self, y_n_1):
        """Look up one token and register its pattern in layer 0.

        Args:
            y_n_1 (str): A vocabulary token. Lookup tries the original spelling
                first and then the lowercase spelling.

        Returns:
            tuple: The Boolean vector of shape (dz,) and its integer slot.
                A nearby pattern can reuse an existing slot. A new pattern can
                evict a stored pattern when all slots are occupied.

        This updates layer 0 without advancing the stream or training the
        other layers. Lookup errors are the same as for handle().
        """
        pattern = self._lookup(y_n_1)
        return pattern, self._remember(y_n_1, pattern)

    def _lookup(self, y_n_1):
        """Validate one token and return its sparse binary code without changing memory."""
        if self.codec is None:
            raise RuntimeError("Call initialize() before encoding tokens.")
        if not isinstance(y_n_1, str):
            raise TypeError("Expected a single string token.")
        vector, = self.codec.encode_words([y_n_1])
        if vector is None:
            raise ValueError(f"Token absent from the SBWE vocabulary: {y_n_1!r}")
        if not np.all((vector == 0) | (vector == 1)) or np.count_nonzero(vector) != self.az:
            raise ValueError(f"Expected a binary vector with {self.az} active bits for {y_n_1!r}.")

        return vector.astype(bool)

    def _remember(self, y_n_1, pattern):
        """Recall or allocate a slot, recording its representative on insertion."""
        _, _, index = self.wnn_layer0.recall(pattern)
        if index is None:
            index = self.wnn_layer0.learn(pattern, self.z_counter)
            self._tokens[index] = y_n_1 if y_n_1 in self.codec.vectors else y_n_1.lower()
            self.z_counter += 1
        return index

    def decode(self, z_n_1_n):
        """Find the closest learned word within the layer 0 recall radius.

        Args:
            z_n_1_n (array-like or None): A binary vector of length dz or
                the missing pattern returned for an unused prediction slot.

        Returns:
            str or None: The representative word of the nearest stored pattern
                within az // 4 differing bits, or None if no pattern qualifies.
                Ties can resolve randomly. For exact lookup across the full
                vocabulary, use codec.decode() with a binary vector.
        """
        if z_n_1_n is None:
            return None
        distance, index = self.wnn_layer0.find_closest_pattern(z_n_1_n)
        if distance <= self.wnn_layer0.max_recall_dist:
            return self._tokens.get(index)
        return None

    def initialize(self, embeddings=None):
        """Start a new stream with empty VGRAM layers and a zero word vector.

        Calling this again discards learned patterns, slot assignments and
        sequence history. Loading the vocabulary leaves all word slots empty.

        Args:
            embeddings (SBWE or str or Path, optional): A loaded codec to
                reuse by reference, or a UTF-8 file containing one token and
                dz whitespace-separated bits per row. Defaults to the repository
                file data/glove_sparse_6B_1024d.txt (dz=1024, az=51).

        Raises:
            OSError: The embedding file cannot be read.
            ValueError: The file is malformed, the vocabulary is empty, or its
                width differs from dz. Active bits are checked at token lookup.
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
        self.codec = codec
        self.n_1 = 0
        self.z_counter = 0
        self._tokens.clear()

        # ----------------------------------------------------------------------
        # Initialize layer 0: a single-node layer to store up to $ c_{z} $ distinct
        # symbols (encoded observations with $ d_{z} $ bits) at least $ b_{z} $ bits
        # apart from each other. A recall miss returns None.
        # ----------------------------------------------------------------------
        self.wnn_layer0 = VGRAMNode.VGRAMNode(pattern_length=self.dz,
                                              min_mem_size=self.cz - 1, max_mem_size=self.cz,
                                              min_learn_dist=self.bz, max_recall_dist=self.az // 4,
                                              default_output=None, type_output=int)

        # ----------------------------------------------------------------------
        # Initialize the previous observation.
        # ----------------------------------------------------------------------
        self.z_n = np.zeros(self.dz, dtype=bool)
        self.k_n = None

        # ----------------------------------------------------------------------
        # Initialize the previous hidden state.
        # ----------------------------------------------------------------------
        self.sub_seqs = {}
        self.curr_sub_seq = (self.k_n,) * self.sub_seq_len
        self.sub_seq_counter = 0
        self.j_n_1 = self.sub_seq_counter
        self.sub_seqs[self.curr_sub_seq] = self.j_n_1

        # ----------------------------------------------------------------------
        # Initialize layer 1: learn the transition from the prior to the predicted state belief.
        # ----------------------------------------------------------------------
        self.wnn_layer1 = VGRAMArray.VGRAMArray(output_dims=(1, self.cs), pattern_length=self.dz + self.cs + self.ps,
                                                min_mem_size=2 ** 12 - 1, max_mem_size=2 ** 12,
                                                min_learn_dist=(self.bz + self.ps) // 2,
                                                max_recall_dist=(self.bz + self.ps) // 2,
                                                default_outputs=self.alphas_0, type_outputs=np.float64)

        # ----------------------------------------------------------------------
        # Initialize layer 2: learn the observation belief given the predicted state belief.
        # ----------------------------------------------------------------------
        self.wnn_layer2 = VGRAMArray.VGRAMArray(output_dims=(1, self.cz), pattern_length=self.cs + self.ps,
                                                min_mem_size=2 ** 12 - 1, max_mem_size=2 ** 12,
                                                min_learn_dist=self.ps // 2, max_recall_dist=self.ps // 2,
                                                default_outputs=self.alphaz_0, type_outputs=np.float64)

        # ----------------------------------------------------------------------
        # Initialize previous state belief as the initial prior.
        # ----------------------------------------------------------------------
        as_0_0_1 = np.copy(self.alphas_0)
        as_0_0_1[self.j_n_1] += self.learning_rate
        bs_0_0_1, _, _ = BitUtils.belief(self.cs, self.ps, as_0_0_1)
        self.bs_n_n_1 = np.copy(bs_0_0_1)

    def predict(self):
        """Sample the next state and word slot from the current context.

        Returns:
            tuple: (pattern, slot, slot_probability, state, state_probability).
                The two indices maximize their respective sampled distributions.
                The pattern is the stored Boolean vector or None for an unused
                slot. Each probability is the mass assigned to its returned index.

        This updates pis_n_1_n and piz_n_1_n without advancing the stream.
        Repeated calls can yield different predictions. To score an incoming
        token, use the prediction returned by handle(), which draws its own
        sample. Decode the pattern before a later insertion can reuse its slot.
        """

        # ----------------------------------------------------------------------
        # Algorithm 1: nP-GbF
        # ----------------------------------------------------------------------

        # ----------------------------------------------------------------------
        # Retrieve hyper-parameters $ \\boldsymbol{\\alpha}_{n|n-1} $
        # indexed by $ \\check{\\bf z}_{n} $ and $ {\\bf b}_{n|n-1} $.
        # ----------------------------------------------------------------------
        alphas_n_n_1 = self.wnn_layer1.recall(np.concatenate((self.z_n, self.bs_n_n_1)))[0]

        # ----------------------------------------------------------------------
        # Build the predicted belief $ {\\bf b}_{n+1|n} $ from the retrieved
        # hyper-parameters $ \\boldsymbol{\\alpha}_{n|n-1} $.
        # ----------------------------------------------------------------------
        self.bs_n_1_n, _, self.pis_n_1_n = BitUtils.belief(self.cs, self.ps, alphas_n_n_1)

        # ----------------------------------------------------------------------
        # Predict the next state $ \\hat{\\bf s}_{n+1|n} $ for debug purposes.
        # ----------------------------------------------------------------------
        j_n_1_n = np.argmax(self.pis_n_1_n)
        ps_n_1_n = self.pis_n_1_n[j_n_1_n]

        # ----------------------------------------------------------------------
        # Retrieve the hyper-parameters $ \\tilde{\\boldsymbol{\\alpha}}_{n|n-1} $
        # indexed by $ {\\bf b}_{n+1|n} $.
        # ----------------------------------------------------------------------
        alphaz_n_n_1 = self.wnn_layer2.recall(self.bs_n_1_n)[0]

        # ----------------------------------------------------------------------
        # Draw the predicted posterior $ \\tilde{\\bf p}_{n+1|n} $ from the retrieved
        # hyper-parameters $ \\tilde{\\boldsymbol{\\alpha}}_{n|n-1} $.
        # ----------------------------------------------------------------------
        _, _, self.piz_n_1_n = BitUtils.belief(self.cz, self.pz, alphaz_n_n_1)

        # ----------------------------------------------------------------------
        # Predict the next observation $ \\hat{\\bf z}_{n+1|n} $.
        # ----------------------------------------------------------------------
        k_n_1_n = np.argmax(self.piz_n_1_n)
        z_n_1_n = self.wnn_layer0.get_pattern_by_index(k_n_1_n)
        pz_n_1_n = self.piz_n_1_n[k_n_1_n]

        return z_n_1_n, k_n_1_n, pz_n_1_n, j_n_1_n, ps_n_1_n

    def learn(self, z_n_1, k_n_1, j_n_1):
        """Update the state and word pseudo-counts and retain the new context.

        Args:
            z_n_1 (numpy.ndarray): Boolean word vector of shape (dz,).
            k_n_1 (int): Observed layer 0 slot in [0, cz).
            j_n_1 (int): State index assigned to the current subsequence
                in [0, cs).

        The updated word pseudo-count is capped at 16. This low-level method
        leaves stream counting and subsequence tracking to handle().
        """

        # ----------------------------------------------------------------------
        # Algorithm 2: nP-MbL
        # ----------------------------------------------------------------------

        # ----------------------------------------------------------------------
        # Retrieve the hyper-parameters $ \\boldsymbol{\\alpha}_{n|n-1} $
        # indexed by $ \\check{\\bf z}_{n} $ and $ {\\bf b}_{n|n-1} $.
        # ----------------------------------------------------------------------
        alphas_n_n_1 = self.wnn_layer1.recall(np.concatenate((self.z_n, self.bs_n_n_1)))[0]

        # ----------------------------------------------------------------------
        # Update the hyper-parameters $ \\boldsymbol{\\alpha}_{n+1|n} $.
        # ----------------------------------------------------------------------
        alphas_n_1_n = np.copy(alphas_n_n_1)
        alphas_n_1_n[j_n_1] += self.learning_rate

        # ----------------------------------------------------------------------
        # Store the updated hyper-parameters.
        # ----------------------------------------------------------------------
        self.wnn_layer1.learn(np.concatenate((self.z_n, self.bs_n_n_1)), alphas_n_1_n)

        # ----------------------------------------------------------------------
        # Rebuild the predicted belief $ {\\bf b}_{n+1|n} $ from the updated
        # hyper-parameters $ \\boldsymbol{\\alpha}_{n+1|n} $.
        # ----------------------------------------------------------------------
        self.bs_n_1_n, _, _ = BitUtils.belief(self.cs, self.ps, alphas_n_1_n)

        # ----------------------------------------------------------------------
        # Retrieve the hyper-parameters $ \\tilde{\\boldsymbol{\\alpha}}_{n|n-1} $
        # indexed by $ {\\bf b}_{n+1|n} $.
        # ----------------------------------------------------------------------
        alphaz_n_n_1 = self.wnn_layer2.recall(self.bs_n_1_n)[0]

        # ----------------------------------------------------------------------
        # Update the hyper-parameters $ \\tilde{\\boldsymbol{\\alpha}}_{n+1|n} $.
        # ----------------------------------------------------------------------
        alphaz_n_1_n = np.copy(alphaz_n_n_1)
        alphaz_n_1_n[k_n_1] += self.learning_rate
        alphaz_n_1_n[k_n_1] = min(alphaz_n_1_n[k_n_1], 16)

        # ----------------------------------------------------------------------
        # Store the updated hyper-parameters.
        # ----------------------------------------------------------------------
        self.wnn_layer2.learn(self.bs_n_1_n, alphaz_n_1_n)

        # ----------------------------------------------------------------------
        # Update the previous observations
        # ----------------------------------------------------------------------
        self.z_n = np.copy(z_n_1)
        self.k_n = k_n_1

        # ----------------------------------------------------------------------
        # Update the previous belief
        # ----------------------------------------------------------------------
        self.bs_n_n_1 = np.copy(self.bs_n_1_n)

    def handle(self, y_n_1):
        """Predict the supplied token from earlier tokens, then learn it.

        Args:
            y_n_1 (str): One pretokenized word. Map missing words to a known
                placeholder such as "<unk>" beforehand if desired.

        Returns:
            tuple: (anomaly, score, predicted_word, predicted_slot,
                observed_slot, predicted_state). For an occupied prediction
                slot, score is 1 - piz_n_1_n[observed_slot] and anomaly is
                true when score exceeds tau. For an unused prediction slot,
                predicted_word is None, score is zero and anomaly is false.

        Raises:
            RuntimeError: initialize() has not been called.
            TypeError: The token is not a string.
            ValueError: The word is absent or its code is nonbinary or has
                the wrong active bit count. Validation precedes stream updates.

        The prediction is captured before registering the incoming word.
        For likelihood calculations, read piz_n_1_n[observed_slot] directly.
        A newly allocated slot may have represented a different word when
        the distribution was sampled.
        """
        z_n_1 = self._lookup(y_n_1)
        self.n_1 += 1

        # ----------------------------------------------------------------------
        # Predict before the incoming token can replace a memory slot.
        # ----------------------------------------------------------------------
        z_n_1_n, k_n_1_n, _, j_n_1_n, _ = self.predict()
        y_n_1_n = self._tokens.get(k_n_1_n)
        k_n_1 = self._remember(y_n_1, z_n_1)

        # ----------------------------------------------------------------------
        # Step 3: Compute the anomaly score.
        # ----------------------------------------------------------------------
        if z_n_1_n is not None:
            score_n_1 = 1.0 - self.piz_n_1_n[k_n_1]
        else:
            score_n_1 = 0.0

        # ----------------------------------------------------------------------
        # Step 4: Detect the anomaly and compute the corresponding score.
        # ----------------------------------------------------------------------
        if z_n_1_n is not None:
            # Check if the encoded observation (index) mismatches all predicted hypothesis
            anomaly_n_1 = score_n_1 > self.tau
        else:
            anomaly_n_1 = False

        # ----------------------------------------------------------------------
        # Update the current sub-sequence (shift it to the left and add the new index)
        # ----------------------------------------------------------------------
        self.curr_sub_seq = (k_n_1,) + self.curr_sub_seq[:-1]
        if self.curr_sub_seq in self.sub_seqs:
            self.j_n_1 = self.sub_seqs[self.curr_sub_seq]
        else:
            self.sub_seq_counter += self.ps
            if self.sub_seq_counter >= self.cs:
                self.sub_seq_counter += 1
                self.sub_seq_counter %= self.cs
            self.j_n_1 = self.sub_seq_counter
            self.sub_seqs[self.curr_sub_seq] = self.j_n_1

        # ----------------------------------------------------------------------
        # Step 5: Learn the non-parametric model.
        # ----------------------------------------------------------------------
        self.learn(z_n_1, k_n_1, self.j_n_1)

        return anomaly_n_1, score_n_1, y_n_1_n, k_n_1_n, k_n_1, j_n_1_n

    def memory_size(self):
        """Estimate storage used by learned VGRAM pairs after initialization.

        Returns:
            tuple: Three sizes in MiB, ordered by layer (0, 1, 2). Estimates
                exclude unused capacity, the embedding table and Python overhead.
        """
        layer0_mem_size_kilobytes, _, _ = self.wnn_layer0.memory_stats()
        layer0_mem_size_megabytes = layer0_mem_size_kilobytes / 1024
        layer1_mem_size_megabytes, _, _ = self.wnn_layer1.memory_stats()
        layer2_mem_size_megabytes, _, _ = self.wnn_layer2.memory_stats()
        return layer0_mem_size_megabytes, layer1_mem_size_megabytes, layer2_mem_size_megabytes

    def debug(self):
        """Provide a debugging hook. The current implementation does nothing."""
        # self.wnn_layer0.debug()
        # self.wnn_layer1.debug()
        # self.wnn_layer2.debug()
        # gc.collect()
        # print(gc.get_stats())
